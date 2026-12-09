"""
Disc-crop classifier test on SPIDER.

Question being tested: can a classifier that sees ONE disc at a time (cropped with SPIDER's disc masks)
learn Herniation / Narrowing (thinning) / Bulging / Degeneration, where the whole-slice morphology head
failed (it collapsed to "Thinning")?

Why multi-label: SPIDER stores independent yes/no flags per disc, and they co-occur. Predicting the flags
separately is easier to learn and to evaluate (AUC per flag) than one priority-ordered class.
  flags = [Disc herniation, Disc narrowing, Disc bulging, Pfirrmann >= 3 ("degenerated")]

Masks: SPIDER discs are numbered from the bottom: 201 = L5/S1, 202 = L4/L5, 203 = L3/L4, ...
Split: SPIDER's own training / validation assignment, by PATIENT (T1 and T2 of one patient never straddle).

Usage (Colab GPU):   python spider_disc_crops.py --download all --epochs 25
CPU-only (slow but possible): python spider_disc_crops.py --download all --epochs 12 --center-only --series t2
Quick local check:   python spider_disc_crops.py --synthetic-test        (no downloads)
Resume after a Colab disconnect: add  --resume <out>_last.pt
"""
import argparse, json, os, pickle, random, sys, time, zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.disc_pipeline import crop_from_slice  # noqa: E402
from train_spider_morphology import Saver, fetch, ZENODO, download as download_images  # noqa: E402

FLAGS = ["Herniation", "Narrowing (thinning)", "Bulging", "Degenerated (Pfirrmann>=3)"]
SIZE = 128


# ------------------------------------------------------------------------- crops -------------
def disc_crops(img, msk, side_mult=2.2, size=SIZE, wide=()):
    """Return [(ivd_label, slice_offset, uint8 crop)] for every disc 201..225 present in the mask.
    For each disc we take the slice with the largest disc area (offset 0) plus its two neighbours (four for discs in `wide`,
    used for rare positives). SPIDER arrays are stored in mixed orientations, so each volume is flipped upright
    (L5/S1 lowest) first, exactly as the pipeline assumes for an uploaded picture."""
    assert img.shape == msk.shape, f"image {img.shape} vs mask {msk.shape}"
    ax = int(np.argmin(img.shape))                       # slice axis = shortest axis
    other = tuple(i for i in range(3) if i != ax)
    out = []
    vals = [int(v) for v in np.unique(msk) if 201 <= v <= 225]
    flip = len(vals) > 1 and np.nonzero(msk == min(vals))[other[0]].mean() < np.nonzero(msk == max(vals))[other[0]].mean()
    for v in vals:
        m = msk == v
        area = m.sum(axis=other)
        if area.max() < 20: continue
        s = int(area.argmax())
        for off in ((0, -1, 1, -2, 2) if (v - 200) in wide else (0, -1, 1)):
            si = s + off
            if not (0 <= si < img.shape[ax]) or area[si] < 10: continue
            sl, sm = np.take(img, si, axis=ax).astype(np.float32), np.take(m, si, axis=ax)
            if flip: sl, sm = sl[::-1].copy(), sm[::-1].copy()
            res = crop_from_slice(sl, sm, side_mult, size)
            if res is not None: out.append((v - 200, off, res[0]))
    return out


def build_crop_table(data_dir):
    import SimpleITK as sitk, tempfile
    data_dir = Path(data_dir)
    g = pd.read_csv(data_dir / "radiological_gradings.csv")
    g["deg"] = (g["Pfirrman grade"] >= 3).astype(int)
    grade = {(int(r.Patient), int(r["IVD label"])): [int(r["Disc herniation"]), int(r["Disc narrowing"]),
                                                    int(r["Disc bulging"]), int(r.deg)]
             for _, r in g.iterrows()}
    ov = pd.read_csv(data_dir / "overview.csv")
    mz = zipfile.ZipFile(data_dir / "masks.zip")
    mnames = {Path(n).stem: n for n in mz.namelist() if n.endswith(".mha")}
    rows, skipped = [], 0
    for r in ov.itertuples():
        stem = r.new_file_name
        if not (stem.endswith("_t1") or stem.endswith("_t2")): continue
        ip = data_dir / "images" / f"{stem}.mha"
        if not ip.exists() or stem not in mnames: continue
        pid = int(stem.split("_")[0])
        try:
            img = sitk.GetArrayFromImage(sitk.ReadImage(str(ip)))
            with tempfile.TemporaryDirectory() as td:
                open(os.path.join(td, "m.mha"), "wb").write(mz.read(mnames[stem]))
                msk = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(td, "m.mha")))
            herni = {k[1] for k, v in grade.items() if k[0] == pid and v[0] == 1}
            for ivd, off, crop in disc_crops(img, msk, wide=herni):
                if (pid, ivd) not in grade: continue
                rows.append(dict(crop=crop, patient=pid, series=stem[-2:], ivd=ivd, off=off, y=grade[(pid, ivd)], subset=r.subset))
        except Exception as e:
            skipped += 1; print("skip", stem, type(e).__name__, e)
    print(f"crops: {len(rows)} from {len({r['patient'] for r in rows})} patients (skipped series: {skipped})")
    return rows


# ------------------------------------------------------------------------- training -----------
class Crops(torch.utils.data.Dataset):
    def __init__(self, rows, train):
        self.rows = [r for r in rows if train or r["off"] == 0]; self.train = train

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]; im = r["crop"]
        if self.train:
            h, w = im.shape; M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-10, 10), random.uniform(0.9, 1.1))
            M[:, 2] += (random.uniform(-4, 4), random.uniform(-4, 4))
            im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            im = np.clip(im.astype(np.float32) * random.uniform(0.85, 1.15) + random.uniform(-12, 12), 0, 255)
        x = np.stack([im] * 3, 0).astype(np.float32) / 255.0
        return torch.tensor((x - 0.5) / 0.5), torch.tensor(r["y"], dtype=torch.float32)


def make_model(pretrained):
    import timm
    return timm.create_model("mobilevitv2_100", pretrained=pretrained, num_classes=len(FLAGS))


def evaluate(model, loader, dev):
    from sklearn.metrics import roc_auc_score, average_precision_score
    model.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in loader:
            P.append(torch.sigmoid(model(x.to(dev))).cpu()); Y.append(y)
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    res = {"flags": {}}
    for k, name in enumerate(FLAGS):
        y, p = Y[:, k], P[:, k]
        if y.min() == y.max(): res["flags"][name] = dict(prevalence=float(y.mean()), auc=None, ap=None); continue
        res["flags"][name] = dict(prevalence=float(y.mean()), auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)))
    aucs = [v["auc"] for v in res["flags"].values() if v["auc"] is not None]
    res["mean_auc"] = float(np.mean(aucs)) if aucs else 0.0
    res["n_val_discs"] = int(len(Y))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/spider")
    ap.add_argument("--download", default=None, help="'all' or N (small subset)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="outputs/checkpoints/disc_crop_model.pt")
    ap.add_argument("--copy-to", default=None); ap.add_argument("--push-branch", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--center-only", action="store_true", help="train on the best slice of each disc only (3x less data per epoch; for CPU)")
    ap.add_argument("--series", default="both", choices=["both", "t1", "t2"], help="use only T1 or only T2 scans (t2 halves the data; disc degeneration is T2-defined)")
    ap.add_argument("--focus", default=None, choices=[None, "herniation"], help="herniation: oversample herniated discs, weight them more, and pick the best epoch on herniation AUC + mean AUC")
    ap.add_argument("--synthetic-test", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; print("device:", dev)
    data_dir = Path(a.data_dir)

    if a.synthetic_test:
        rows = synthetic_rows(); pretrained = False; epochs = 3
    else:
        if a.download:
            download_images(a.data_dir, a.download)
            fetch(ZENODO.format("masks.zip"), data_dir / "masks.zip")
        cache = data_dir / "disc_crops_v2.pkl"
        if cache.exists(): rows = pickle.load(open(cache, "rb")); print("loaded crop cache", len(rows))
        else:
            rows = build_crop_table(data_dir); pickle.dump(rows, open(cache, "wb"))
        pretrained = True; epochs = a.epochs
    if a.series != "both": rows = [r for r in rows if r["series"] == a.series]
    tr = [r for r in rows if r["subset"] == "training" and (r["off"] == 0 or not a.center_only)]
    va = [r for r in rows if r["subset"] == "validation"]
    assert tr and va and not ({r["patient"] for r in tr} & {r["patient"] for r in va}), "bad split"
    dtr, dva = Crops(tr, True), Crops(va, False)
    print(f"train crops {len(dtr)} (patients {len({r['patient'] for r in tr})}) | val discs {len(dva)} (patients {len({r['patient'] for r in va})})")
    Ytr = np.array([r["y"] for r in dtr.rows]); pos = Ytr.sum(0); neg = len(Ytr) - pos
    print("train prevalence:", {n: round(float(p / len(Ytr)), 3) for n, p in zip(FLAGS, pos)})
    if a.focus == "herniation":
        wts = 1.0 + 7.0 * Ytr[:, 0]
        sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(wts, dtype=torch.double), num_samples=len(dtr), replacement=True)
        ltr = torch.utils.data.DataLoader(dtr, batch_size=a.batch_size, sampler=sampler, drop_last=len(dtr) > a.batch_size)
    else:
        ltr = torch.utils.data.DataLoader(dtr, batch_size=a.batch_size, shuffle=True, drop_last=len(dtr) > a.batch_size)
    lva = torch.utils.data.DataLoader(dva, batch_size=a.batch_size)
    model = make_model(pretrained).to(dev)
    pw = torch.tensor(np.clip(np.sqrt(neg / np.maximum(pos, 1)), 1.0, 10.0), dtype=torch.float32, device=dev)
    if a.focus == "herniation": pw[0] = 3.0                  # on top of the 8x oversampling
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-6)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    stem = str(Path(a.out).with_suffix("")); last_path, rep_path = stem + "_last.pt", stem + "_val_report.json"
    saver = Saver(a.copy_to, a.push_branch)
    best, history, start = -1.0, [], 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu"); model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        print(f"resumed: continuing at epoch {start}, best mean AUC so far {best:.3f}")
    for ep in range(start, epochs):
        t0 = time.time(); model.train(); tot = n = 0
        for x, y in ltr:
            x, y = x.to(dev), y.to(dev)
            loss = crit(model(x), y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * x.size(0); n += x.size(0)
        sched.step(); res = evaluate(model, lva, dev)
        history.append(dict(epoch=ep, train_loss=tot / max(1, n), mean_auc=res["mean_auc"]))
        print(f"epoch {ep:02d} | loss {tot / max(1, n):.3f} | val mean AUC {res['mean_auc']:.3f} | "
              + " ".join(f"{k.split()[0][:5]} {v['auc']:.2f}" if v["auc"] is not None else f"{k.split()[0][:5]} n/a" for k, v in res["flags"].items())
              + f" | {time.time() - t0:.0f}s")
        score = res["mean_auc"]
        if a.focus == "herniation" and res["flags"][FLAGS[0]]["auc"] is not None: score = 0.5 * res["mean_auc"] + 0.5 * res["flags"][FLAGS[0]]["auc"]
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": ep, "val_mean_auc": best, "flags": FLAGS}, a.out)
            json.dump(res, open(rep_path, "w"), indent=1)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
                    "best": best, "history": history}, last_path)
        json.dump(history, open(stem + "_history.json", "w"), indent=1)
        saver.save([a.out, rep_path, last_path, stem + "_history.json"], f"disc-crop: epoch {ep}, best mean AUC {best:.3f}")
    print("\nbest val mean AUC:", round(best, 3), "| report:", rep_path)
    print("Reading it: AUC 0.5 = chance; ~0.7+ per flag would be a real signal worth building on.")
    if a.synthetic_test: print("synthetic data has a planted signal, so AUC >> 0.5 here only proves the pipeline learns.")


def synthetic_rows():
    """Fake crops with a planted label-dependent pattern, to test the pipeline without any download."""
    rng = np.random.default_rng(0); rows = []
    for pid in range(1, 41):
        for ivd in (1, 2, 3):
            y = (rng.random(4) < 0.4).astype(int).tolist()
            for off in (0, -1, 1):
                im = rng.normal(90, 25, (SIZE, SIZE)).clip(0, 255)
                if y[0]: im[40:60, 40:90] += 80                  # "herniation" = bright blob
                if y[1]: im[:, 60:68] *= 0.4                     # "narrowing" = dark band
                rows.append(dict(crop=im.astype(np.uint8), patient=pid, series="t1", ivd=ivd, off=off, y=y,
                                 subset="validation" if pid > 32 else "training"))
    # also exercise the real cropping code on a fake volume + mask
    vol = rng.normal(100, 20, (12, 160, 160)).astype(np.float32); msk = np.zeros(vol.shape, np.int32)
    msk[5:8, 50:70, 60:100] = 201; msk[5:8, 90:110, 60:100] = 202
    c = disc_crops(vol, msk); assert {v for v, _, _ in c} == {1, 2} and all(x.shape == (SIZE, SIZE) for _, _, x in c), "disc_crops failed"
    print("disc_crops on synthetic volume OK:", len(c), "crops for discs", sorted({v for v, _, _ in c}))
    return rows


if __name__ == "__main__":
    main()
