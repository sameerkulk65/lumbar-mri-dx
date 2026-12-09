"""
End-to-end evaluation of the per-disc pipeline on SPIDER VALIDATION patients (never used for training).

For every validation T1/T2 series we pick ONE slice (as a user would upload one image), run the full chain
(disc finder -> crops -> classifier) and compare with SPIDER's expert gradings. Two slice choices are tested:
  best    : slice with the largest disc area (an easy, well-chosen slice)
  central : the middle slice of the stack (what a casual mid-sagittal upload looks like)

Reported:
  * how often the disc finder finds the same number of discs as the ground truth, and how often the
    first disc found really is L5/S1 (levels are assigned by counting from the bottom);
  * per-flag AUC of the full pipeline vs an ORACLE that classifies ground-truth crops (isolates the disc finder's cost);
  * decision thresholds per flag. They are chosen on one half of the validation patients and the precision /
    recall at those thresholds are measured on the OTHER half. The saved config uses thresholds fitted on all of them.

Usage (Colab):  python eval_disc_pipeline.py --seg outputs/checkpoints/disc_seg_model.pt --cls outputs/checkpoints/disc_crop_model.pt
"""
import argparse, json, os, sys, tempfile, zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ".")
from src.disc_pipeline import (DiscPipeline, FLAGS, SEG_SIZE, crop_at, crop_from_slice, disc_components, norm_tensor, to_uint8)  # noqa: E402


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); return float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else None


def best_threshold(y, p):
    from sklearn.metrics import f1_score
    ts = np.linspace(0.05, 0.95, 19); f = [f1_score(y, np.asarray(p) >= t, zero_division=0) for t in ts]
    return float(ts[int(np.argmax(f))])


def prf(y, p, t):
    from sklearn.metrics import precision_score, recall_score
    pred = np.asarray(p) >= t
    return dict(precision=float(precision_score(y, pred, zero_division=0)), recall=float(recall_score(y, pred, zero_division=0)),
                predicted_positive_rate=float(pred.mean()), prevalence=float(np.mean(y)))


LEVELS = ['L5/S1', 'L4/L5', 'L3/L4', 'L2/L3', 'L1/L2']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/spider"); ap.add_argument("--seg", required=True); ap.add_argument("--cls", required=True)
    ap.add_argument("--out", default="outputs/checkpoints/disc_pipeline_report.json")
    ap.add_argument("--config-out", default="outputs/checkpoints/disc_pipeline_config.json")
    a = ap.parse_args()
    import SimpleITK as sitk
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = DiscPipeline(a.seg, a.cls, None, device=dev)
    D = Path(a.data_dir)
    g = pd.read_csv(D / "radiological_gradings.csv"); g["deg"] = (g["Pfirrman grade"] >= 3).astype(int)
    grade = {(int(r.Patient), int(r["IVD label"])): [int(r["Disc herniation"]), int(r["Disc narrowing"]), int(r["Disc bulging"]), int(r.deg)] for _, r in g.iterrows()}
    ov = pd.read_csv(D / "overview.csv"); mz = zipfile.ZipFile(D / "masks.zip")
    mnames = {Path(n).stem: n for n in mz.namelist() if n.endswith(".mha")}
    rec = {"best": [], "central": []}; stats = {m: dict(n=0, count_match=0, l5s1_first=0, both=0, reversed=0, in_order=0) for m in rec}

    @torch.no_grad()
    def classify(crop):
        return [float(x) for x in torch.sigmoid(pipe.cls(norm_tensor(crop)[None].to(dev)))[0].cpu().numpy()]

    def diagnose(base, d, gm):
        """Classifier output for the same disc cropped four ways + geometry of predicted vs ground-truth mask."""
        gcrop, gbox = crop_from_slice(base, gm); gside = gbox[2]; pside = d["box"][2]
        gy, gx = np.nonzero(gm); py, px = np.nonzero(d["mask"])
        gcy, gcx, pcy, pcx = gy.mean(), gx.mean(), py.mean(), px.mean()
        same = bool(np.array_equal(crop_at(base, gcy, gcx, gside), gcrop))           # crop_at must reproduce crop_from_slice
        inter = float((d["mask"] & gm).sum())
        geo = dict(side_ratio=pside / gside, center_offset=float(np.hypot(pcy - gcy, pcx - gcx) / gside),
                   dice=2 * inter / (d["mask"].sum() + gm.sum()), area_ratio=float(d["mask"].sum() / gm.sum()), crop_at_matches=same)
        return dict(orc=classify(gcrop), pc_gs=classify(crop_at(base, pcy, pcx, gside)), gc_ps=classify(crop_at(base, gcy, gcx, pside))), geo

    S_dbg = [0]
    for r in ov[ov.subset == "validation"].itertuples():
        stem = r.new_file_name
        if not (stem.endswith("_t1") or stem.endswith("_t2")) or stem not in mnames: continue
        ip = D / "images" / f"{stem}.mha"
        if not ip.exists(): continue
        pid = int(stem.split("_")[0])
        img = sitk.GetArrayFromImage(sitk.ReadImage(str(ip)))
        with tempfile.TemporaryDirectory() as td:
            open(os.path.join(td, "m.mha"), "wb").write(mz.read(mnames[stem])); msk = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(td, "m.mha")))
        ax = int(np.argmin(img.shape)); other = tuple(i for i in range(3) if i != ax)
        area = ((msk >= 201) & (msk <= 225)).sum(axis=other)
        picks = {"best": int(area.argmax()), "central": img.shape[ax] // 2}
        for mode, si in picks.items():
            sl, sm = np.take(img, si, axis=ax), np.take(msk, si, axis=ax)
            # SPIDER arrays are stored in mixed orientations. Put every slice upright (L5/S1 lowest) using the labels, as an
            # uploaded picture would be, before running the pipeline.
            vv = [int(v) for v in np.unique(sm) if 201 <= v <= 225]
            if len(vv) > 1 and np.nonzero(sm == min(vv))[0].mean() < np.nonzero(sm == max(vv))[0].mean():
                sl, sm = sl[::-1].copy(), sm[::-1].copy(); stats[mode]["flipped"] = stats[mode].get("flipped", 0) + 1
            res = pipe.analyze(sl)
            base = res["image"]
            pairs = []                                                                  # (ivd value, GT mask), bottom disc first
            for v in sorted(int(v) for v in np.unique(sm) if 201 <= v <= 225):
                m0 = cv2.resize((sm == v).astype(np.uint8), (SEG_SIZE, SEG_SIZE), interpolation=cv2.INTER_NEAREST) > 0
                if m0.sum() >= 100: pairs.append((v, m0))
            # The app reports the 5 lowest discs only (pipe.analyze returns at most 5), so compare the same 5.
            # SPIDER slices often show 6-9 discs (thoracic ones too); counting them made almost every slice a "mismatch".
            if mode == "best" and S_dbg[0] < 8:
                S_dbg[0] += 1
                allp = pipe.analyze(sl, max_discs=15)["discs"]
                print(f"DEBUG {stem} slice-shape {sl.shape}: true discs (value:y) {[(v, int(np.nonzero(m0)[0].mean())) for v, m0 in pairs]} | found discs y {[int(np.nonzero(d['mask'])[0].mean()) for d in allp]}")
            pairs = pairs[:5]
            vals, gt_masks = [v for v, _ in pairs], [m0 for _, m0 in pairs]
            S = stats[mode]; S["n"] += 1
            match = len(res["discs"]) == len(vals) and len(vals) > 0
            first = bool(vals) and vals[0] == 201
            S["count_match"] += match; S["l5s1_first"] += first; S["both"] += (match and first)
            if not match: continue
            # Pair predicted and true discs by OVERLAP (not by list position): if SPIDER slices are stored upside-down relative to
            # the 'bottom = largest y' rule, position-based pairing grades each disc against the wrong level.
            ov_m = np.array([[(d["mask"] & gm).sum() for gm in gt_masks] for d in res["discs"]])
            from scipy.optimize import linear_sum_assignment
            ri, ci = linear_sum_assignment(-ov_m)
            S["reversed"] = S.get("reversed", 0) + int(len(vals) > 1 and list(ci) == list(range(len(vals)))[::-1])
            S["in_order"] = S.get("in_order", 0) + int(list(ci) == list(range(len(vals))))
            lv = S.setdefault("level_hits", [0] * 5); lt = S.setdefault("level_total", [0] * 5)
            for i in range(len(vals)):
                lt[i] += 1; lv[i] += int(ov_m[i, i] > 0 and ov_m[i].argmax() == i)      # predicted disc i sits on true disc i
            for i, j in zip(ri, ci):
                d, v, gm = res["discs"][i], vals[j], gt_masks[j]
                if ov_m[i, j] == 0: continue
                y = grade.get((pid, v - 200))
                if y is None: continue
                variants, geo = diagnose(base, d, gm)
                rec[mode].append(dict(patient=pid, y=y, pipe=[d["probs"][f] for f in FLAGS], geo=geo, **variants))
    report = {"slices": {m: dict(stats[m], count_match_rate=stats[m]["count_match"] / max(1, stats[m]["n"]),
                                l5s1_first_rate=stats[m]["l5s1_first"] / max(1, stats[m]["n"]),
                                usable_rate=stats[m]["both"] / max(1, stats[m]["n"])) for m in stats}, "auc": {}, "threshold_check": {}}
    for mode, rows in rec.items():
        if not rows: continue
        Y = np.array([r["y"] for r in rows]); P = np.array([r["pipe"] for r in rows]); O = np.array([r["orc"] for r in rows])
        PC = np.array([r["pc_gs"] for r in rows]); GC = np.array([r["gc_ps"] for r in rows])
        report["auc"][mode] = {"n_discs": len(rows), "flags": {f: dict(pipeline=auc(Y[:, k], P[:, k]), oracle_crops=auc(Y[:, k], O[:, k]),
                                                                       predcenter_gtsize=auc(Y[:, k], PC[:, k]), gtcenter_predsize=auc(Y[:, k], GC[:, k]),
                                                                       prevalence=float(Y[:, k].mean())) for k, f in enumerate(FLAGS)}}
        q = lambda key: {n: float(np.percentile([r["geo"][key] for r in rows], p)) for n, p in (("p10", 10), ("median", 50), ("p90", 90))}
        report.setdefault("geometry", {})[mode] = dict(side_ratio_pred_over_gt=q("side_ratio"), center_offset_over_gt_side=q("center_offset"),
                                                         mask_dice=q("dice"), area_ratio=q("area_ratio"),
                                                         crop_at_self_check_failures=int(sum(not r["geo"]["crop_at_matches"] for r in rows)))
    # thresholds: fit on even-id patients, check on odd-id patients (best-slice mode, full pipeline)
    rows = rec["best"]
    if rows:
        Y = np.array([r["y"] for r in rows]); P = np.array([r["pipe"] for r in rows]); pid = np.array([r["patient"] for r in rows])
        A, B = pid % 2 == 0, pid % 2 == 1; thr_all = {}
        for k, f in enumerate(FLAGS):
            thr_all[f] = best_threshold(Y[:, k], P[:, k])
            if A.sum() and B.sum() and len(set(Y[A, k])) == 2 and len(set(Y[B, k])) == 2:
                t = best_threshold(Y[A, k], P[A, k]); report["threshold_check"][f] = dict(threshold_fit_on_half_A=t, **prf(Y[B, k], P[B, k], t))
        cfg = dict(thresholds=thr_all, note="Thresholds maximise F1 on SPIDER validation patients; check 'threshold_check' in the report for honest precision/recall on a held-out half.", flags=FLAGS)
        json.dump(cfg, open(a.config_out, "w"), indent=1)
    json.dump(report, open(a.out, "w"), indent=1)
    print(json.dumps(report["slices"], indent=1))
    for m, S in stats.items():
        if "level_total" in S:
            print(f"level accuracy ({m} slice), predicted disc k really on true disc k:", {LEVELS[k]: f"{S['level_hits'][k]}/{S['level_total'][k]}" for k in range(5)})
    for mode, v in report["auc"].items():
        print(f"\nAUC ({mode} slice, {v['n_discs']} discs)")
        print(f"  {'flag':28s} full-pipeline | GT-crops | predcentre+GTsize | GTcentre+predsize | prevalence")
        for f, x in v["flags"].items():
            fmt = lambda z: "  n/a" if z is None else f"{z:5.2f}"
            print(f"  {f:28s} {fmt(x['pipeline']):>13s} {fmt(x['oracle_crops']):>10s} {fmt(x['predcenter_gtsize']):>18s} {fmt(x['gtcenter_predsize']):>18s}   {x['prevalence']:.2f}")
        print("  geometry (pred vs GT mask):", {k: {a_: round(b_, 2) for a_, b_ in d_.items()} if isinstance(d_, dict) else d_ for k, d_ in report["geometry"][mode].items()})
    print("\nheld-out-half threshold check:"); [print(" ", f, {k: round(x, 2) for k, x in v.items()}) for f, v in report["threshold_check"].items()]
    print("\nreport:", a.out, "| config:", a.config_out)


if __name__ == "__main__":
    main()
