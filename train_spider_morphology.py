"""
Fine-tune the disc-MORPHOLOGY head on SPIDER's per-disc radiological gradings so the model
can predict Herniated / Thinning / Degenerated / Bulging as well as Normal.

Label source (SPIDER, Zenodo 10159290, CC BY 4.0; van der Graaf et al., Sci Data 2024):
  radiological_gradings.csv has, per disc: Disc herniation, Disc narrowing, Disc bulging,
  Pfirrman grade.  Discs are numbered from the bottom (IVD 1 = L5/S1, 2 = L4/L5, 3 = L3/L4),
  matching the project's morphology levels [L3/L4, L4/L5, L5/S1].

Each disc gets ONE class (the head is single-label), by priority:
  Herniated > Thinning (Disc narrowing) > Bulging > Degenerated (Pfirrmann >= 3) > Normal
"Osteophyte" has no labelled data in SPIDER, so it is never a training target.

Default = head-only training: encoder, neck and every other head stay frozen, so the
severity-classification / segmentation behaviour of the deployed model does not change.

Usage (Colab GPU):
    python train_spider_morphology.py --download all --epochs 40
Smoke test on CPU (downloads ~12 patients only):
    python train_spider_morphology.py --download 12 --smoke
Then export for the app:
    python export_trained_model.py outputs/checkpoints/spider_morph_state_dict.pt
"""
import argparse, io, json, os, random, sys, time, urllib.request, zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, ".")
from src.model import build_model  # noqa: E402

ZENODO = "https://zenodo.org/api/records/10159290/files/{}/content"
CLASSES = ["Normal", "Degenerated", "Bulging", "Herniated", "Thinning", "Disc Degeneration with Osteophyte formation"]
CIDX = {c: i for i, c in enumerate(CLASSES)}
IVD_FOR_LEVEL = [3, 2, 1]            # model levels [L3/L4, L4/L5, L5/S1] -> SPIDER IVD labels
LEVEL_NAMES = ["L3/L4", "L4/L5", "L5/S1"]


# ------------------------------------------------------------------ data download ----------
def fetch(url, dest, retries=3):
    """Download url -> dest. Re-downloads if an existing .zip is damaged; writes to a .part file first so an
    interrupted download is never mistaken for a finished one; retries on errors (e.g. server error pages)."""
    dest = Path(dest)
    is_zip = dest.suffix == ".zip"
    if dest.exists() and dest.stat().st_size > 0:
        if not is_zip or zipfile.is_zipfile(dest):
            return
        print("existing file is not a valid zip, re-downloading:", dest); dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            print(f"downloading {url} -> {dest} (attempt {attempt})")
            urllib.request.urlretrieve(url, tmp)
            if is_zip and not zipfile.is_zipfile(tmp):
                raise IOError("downloaded file is not a valid zip (the server may have sent an error page)")
            tmp.replace(dest); return
        except Exception as e:
            print("  failed:", type(e).__name__, e)
            if tmp.exists(): tmp.unlink()
            if attempt < retries: time.sleep(10 * attempt)
    raise RuntimeError(f"could not download {url} after {retries} attempts; try again later")


def download(data_dir, which):
    data_dir = Path(data_dir)
    fetch(ZENODO.format("radiological_gradings.csv"), data_dir / "radiological_gradings.csv")
    fetch(ZENODO.format("overview.csv"), data_dir / "overview.csv")
    img_dir = data_dir / "images"
    if which == "all":
        if img_dir.exists() and len(list(img_dir.glob("*.mha"))) >= 440:
            print("images already extracted, skipping download"); return
        zpath = data_dir / "images.zip"
        fetch(ZENODO.format("images.zip"), zpath)          # ~3.7 GB
        with zipfile.ZipFile(zpath) as z:
            z.extractall(data_dir)
        return
    n = int(which)                                          # small subset via HTTP range requests
    from remotezip import RemoteZip                         # pip install remotezip
    ov = pd.read_csv(data_dir / "overview.csv")
    names = []
    for subset, k in (("training", max(1, n * 2 // 3)), ("validation", max(1, n - n * 2 // 3))):
        names += [f for f in ov[ov.subset == subset].new_file_name if f.endswith("_t1")][:k]
    img_dir.mkdir(parents=True, exist_ok=True)
    with RemoteZip(ZENODO.format("images.zip")) as z:
        for nm in names:
            out = img_dir / f"{nm}.mha"
            if not out.exists():
                out.write_bytes(z.read(f"images/{nm}.mha"))
    print("downloaded", len(names), "series")


# ------------------------------------------------------------------------ labels ----------
def disc_class(r):
    if r["Disc herniation"] == 1: return "Herniated"
    if r["Disc narrowing"] == 1: return "Thinning"
    if r["Disc bulging"] == 1: return "Bulging"
    if r["Pfirrman grade"] >= 3: return "Degenerated"
    return "Normal"


def build_table(data_dir):
    data_dir = Path(data_dir)
    g = pd.read_csv(data_dir / "radiological_gradings.csv")
    ov = pd.read_csv(data_dir / "overview.csv")
    g["cls"] = g.apply(disc_class, axis=1)
    lab = {}
    for pid, grp in g.groupby("Patient"):
        by = {int(r["IVD label"]): CIDX[r.cls] for _, r in grp.iterrows()}
        lab[int(pid)] = [by.get(i, -1) for i in IVD_FOR_LEVEL]
    rows = []
    for r in ov.itertuples():
        stem = r.new_file_name
        if not (stem.endswith("_t1") or stem.endswith("_t2")):
            continue                                        # skip t2_SPACE etc.
        pid = int(stem.split("_")[0]); p = data_dir / "images" / f"{stem}.mha"
        if p.exists() and pid in lab:
            rows.append(dict(path=str(p), patient=pid, subset=r.subset, labels=lab[pid]))
    return rows


# ---------------------------------------------------------------------- dataset ----------
def read_slices(path, k=3):
    import SimpleITK as sitk
    arr = sitk.GetArrayFromImage(sitk.ReadImage(path)).astype(np.float32)
    ax = int(np.argmin(arr.shape))                          # slice axis = shortest axis
    n = arr.shape[ax]; mid = n // 2
    idx = [i for i in range(mid - k // 2, mid + k // 2 + 1) if 0 <= i < n]
    out = []
    for i in idx:
        sl = np.take(arr, i, axis=ax); lo, hi = np.percentile(sl, 1), np.percentile(sl, 99.5)
        im = (np.clip((sl - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
        out.append(cv2.resize(im, (512, 512)))
    return out


class SpiderMorph(torch.utils.data.Dataset):
    def __init__(self, rows, train):
        self.train = train; self.items = []
        for r in rows:
            try:
                self.items.append((read_slices(r["path"]), r["labels"]))
            except Exception as e:
                print("skip", r["path"], type(e).__name__, e)
        print(("train" if train else "val"), "samples:", len(self.items))

    def __len__(self): return len(self.items)

    def augment(self, im):
        # No horizontal flip: in a sagittal slice it swaps anterior/posterior.
        h, w = im.shape
        ang = random.uniform(-7, 7); sc = random.uniform(0.92, 1.08)
        tx, ty = random.uniform(-0.04, 0.04) * w, random.uniform(-0.04, 0.04) * h
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc); M[:, 2] += (tx, ty)
        im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        im = np.clip(im.astype(np.float32) * random.uniform(0.85, 1.15) + random.uniform(-12, 12), 0, 255)
        return im.astype(np.uint8)

    def __getitem__(self, i):
        sl, lab = self.items[i]
        im = random.choice(sl) if self.train else sl[len(sl) // 2]
        if self.train: im = self.augment(im)
        x = np.stack([im] * 3, 0).astype(np.float32) / 255.0
        return torch.tensor((x - 0.5) / 0.5), torch.tensor(lab, dtype=torch.long)


# ---------------------------------------------------------------------- training ----------
def load_weights(model, path):
    ck = torch.load(path, map_location="cpu")
    st = ck.get("state_dict", ck)
    st = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in st.items()}
    missing, unexpected = model.load_state_dict(st, strict=False)
    print(f"loaded {path}: {len(st) - len(unexpected)} tensors, missing {len(missing)}, unexpected {len(unexpected)}")


def evaluate(model, loader, dev, unfreeze):
    from sklearn.metrics import f1_score, confusion_matrix
    model.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in loader:
            P.append(model(x.to(dev), heads={"morphology"})["morphology"].argmax(-1).cpu()); Y.append(y)
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    res = {"levels": {}, "macro_f1": []}
    for k, ln in enumerate(LEVEL_NAMES):
        m = Y[:, k] >= 0; y, p = Y[m, k], P[m, k]; present = sorted(set(y.tolist()))
        f1 = f1_score(y, p, labels=present, average="macro", zero_division=0)
        rec = {CLASSES[c]: float(((p == c) & (y == c)).sum() / max(1, (y == c).sum())) for c in present}
        res["levels"][ln] = dict(acc=float((y == p).mean()), macro_f1=float(f1), recall=rec, support={CLASSES[c]: int((y == c).sum()) for c in present},
                                 confusion=confusion_matrix(y, p, labels=range(len(CLASSES))).tolist())
        res["macro_f1"].append(f1)
    res["mean_macro_f1"] = float(np.mean(res["macro_f1"]))
    return res


class Saver:
    """Persists checkpoints outside the (ephemeral) Colab VM after every epoch.
    --copy-to DIR       copy files there (e.g. a mounted Google Drive folder)
    --push-branch NAME  force-push files to that branch of the project's GitHub repo
                        (needs env GITHUB_TOKEN; a push failure never stops training)."""

    def __init__(self, copy_to, push_branch, repo="github.com/sameerkulk65/lumbar-mri-dx.git"):
        import shutil, subprocess, tempfile
        self.sh, self.sp = shutil, subprocess
        self.copy_to = Path(copy_to) if copy_to else None
        self.branch, self.first, self.dir, self.tok = push_branch, True, None, os.environ.get("GITHUB_TOKEN", "")
        if self.copy_to:
            self.copy_to.mkdir(parents=True, exist_ok=True); print("checkpoints will also be copied to", self.copy_to)
        if self.branch:
            if not self.tok:
                print("GITHUB_TOKEN not set -> GitHub push disabled"); self.branch = None
            else:
                self.dir = tempfile.mkdtemp(prefix="ckpt_push_")
                r = self.sp.run(["git", "clone", "-q", "--depth", "1", "-b", "main", f"https://{self.tok}@{repo}", self.dir],
                                capture_output=True, text=True)
                if r.returncode != 0:
                    print("push disabled, clone failed:", self.scrub(r.stderr)); self.branch = None
                else:
                    self.git("checkout", "-q", "--orphan", self.branch); self.git("rm", "-rf", "-q", ".")
                    print("checkpoints will also be pushed to GitHub branch", self.branch)

    def scrub(self, s): return s.replace(self.tok, "***") if self.tok else s

    def git(self, *args):
        return self.sp.run(["git", "-C", self.dir] + list(args), capture_output=True, text=True)

    def save(self, files, msg):
        files = [Path(f) for f in files if Path(f).exists()]
        if self.copy_to:
            for f in files:
                try: self.sh.copy(f, self.copy_to / f.name)
                except Exception as e: print("copy failed:", f.name, e)
        if self.branch:
            try:
                for f in files: self.sh.copy(f, Path(self.dir) / f.name)
                self.git("add", ".")
                args = ["-c", "user.email=colab@local", "-c", "user.name=Colab", "commit", "-q", "-m", msg]
                if not self.first: args.append("--amend")
                c = self.git(*args)
                if c.returncode != 0: print("push skipped, commit failed:", self.scrub(c.stderr)); return
                p = self.git("push", "-q", "--force", "origin", self.branch)
                if p.returncode != 0: print("push failed (training continues):", self.scrub(p.stderr)); return
                self.first = False; print("  pushed to GitHub:", msg)
            except Exception as e:
                print("push error (training continues):", self.scrub(str(e)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/spider")
    ap.add_argument("--download", default=None, help="'all' (3.7GB images.zip) or N (small subset via range requests)")
    ap.add_argument("--init-from", default="outputs/checkpoints/last_state_dict.pt")
    ap.add_argument("--out", default="outputs/checkpoints/spider_morph_state_dict.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--unfreeze-encoder", action="store_true", help="also fine-tune encoder at lr/10 (changes other heads' behaviour)")
    ap.add_argument("--smoke", action="store_true", help="1 epoch, tiny run to check the pipeline")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--copy-to", default=None, help="also copy checkpoints here every epoch (e.g. /content/drive/MyDrive/lumbar_ckpt)")
    ap.add_argument("--push-branch", default=None, help="also force-push checkpoints to this GitHub branch every epoch (env GITHUB_TOKEN)")
    ap.add_argument("--resume", default=None, help="path to <out>_last.pt from an interrupted run")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; print("device:", dev)

    if a.download: download(a.data_dir, a.download)
    rows = build_table(a.data_dir)
    tr = [r for r in rows if r["subset"] == "training"]; va = [r for r in rows if r["subset"] == "validation"]
    print(f"series: {len(rows)} | train {len(tr)} (patients {len({r['patient'] for r in tr})}) | val {len(va)} (patients {len({r['patient'] for r in va})})")
    assert tr and va, "need both training and validation series"
    assert not ({r["patient"] for r in tr} & {r["patient"] for r in va}), "patient leakage between splits"
    dtr, dva = SpiderMorph(tr, True), SpiderMorph(va, False)
    ltr = torch.utils.data.DataLoader(dtr, batch_size=a.batch_size, shuffle=True, drop_last=len(dtr) > a.batch_size)
    lva = torch.utils.data.DataLoader(dva, batch_size=a.batch_size)

    cfg = yaml.safe_load(open("configs/config.yaml", encoding="utf-8")); cfg["model"]["pretrained"] = False
    model = build_model(cfg); load_weights(model, a.init_from); model.to(dev)

    cnt = np.zeros(len(CLASSES))
    for _, lab in dtr.items:
        for c in lab:
            if c >= 0: cnt[c] += 1
    print("train label counts:", {CLASSES[i]: int(c) for i, c in enumerate(cnt)})
    w = np.where(cnt > 0, np.sqrt(cnt.sum() / (len(CLASSES) * np.maximum(cnt, 1))), 0.0); w = w / w[cnt > 0].mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev), ignore_index=-1, label_smoothing=0.05)

    for p in model.parameters(): p.requires_grad = False
    groups = [{"params": list(model.morph_head.parameters()), "lr": a.lr}]
    for p in model.morph_head.parameters(): p.requires_grad = True
    if a.unfreeze_encoder:
        enc = list(model.encoder.parameters())
        for p in enc: p.requires_grad = True
        groups.append({"params": enc, "lr": a.lr / 10})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    epochs = 1 if a.smoke else a.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-6)

    best, history, start_ep = -1.0, [], 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    stem = str(Path(a.out).with_suffix(""))
    last_path, report_path = stem + "_last.pt", stem + "_val_report.json"
    saver = Saver(a.copy_to, a.push_branch)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu")
        model.morph_head.load_state_dict(ck["morph_head"])
        if ck.get("full") is not None: model.load_state_dict(ck["full"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_ep, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        print(f"resumed from {a.resume}: continuing at epoch {start_ep}, best macro-F1 so far {best:.3f}")
    for ep in range(start_ep, epochs):
        t0 = time.time()
        model.eval()                                  # keeps frozen BatchNorm statistics fixed
        model.morph_head.train()                      # dropout active in the head only
        if a.unfreeze_encoder: model.encoder.train()
        tot = n = 0
        for x, y in ltr:
            x, y = x.to(dev), y.to(dev)
            if a.unfreeze_encoder:
                fpn = model.encoder(x)
            else:
                with torch.no_grad(): fpn = model.encoder(x)
            logits = model.morph_head(fpn)            # [B, 3, 6]
            loss = crit(logits.reshape(-1, len(CLASSES)), y.reshape(-1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * x.size(0); n += x.size(0)
        sched.step()
        res = evaluate(model, lva, dev, a.unfreeze_encoder)
        history.append(dict(epoch=ep, train_loss=tot / max(1, n), **{k: res[k] for k in ("mean_macro_f1",)}))
        print(f"epoch {ep:02d} | train loss {tot / max(1, n):.3f} | val macro-F1 {res['mean_macro_f1']:.3f} | "
              + " ".join(f"{ln}: acc {v['acc']:.2f}" for ln, v in res["levels"].items()) + f" | {time.time() - t0:.0f}s")
        if res["mean_macro_f1"] > best or a.smoke:
            best = res["mean_macro_f1"]
            torch.save({"state_dict": {"model." + k: v.cpu() for k, v in model.state_dict().items()}, "epoch": ep,
                        "val_mean_macro_f1": best, "note": "SPIDER morphology fine-tune (head-only=%s)" % (not a.unfreeze_encoder)}, a.out)
            json.dump(res, open(report_path, "w"), indent=1)
        # resumable checkpoint every epoch (small in head-only mode: head + optimiser state only)
        torch.save({"morph_head": {k: v.cpu() for k, v in model.morph_head.state_dict().items()},
                    "full": ({k: v.cpu() for k, v in model.state_dict().items()} if a.unfreeze_encoder else None),
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep, "best": best, "history": history}, last_path)
        json.dump(history, open(stem + "_history.json", "w"), indent=1)
        saver.save([a.out, report_path, last_path, stem + "_history.json"], f"SPIDER morphology: epoch {ep}, best macro-F1 {best:.3f}")
    json.dump(history, open(stem + "_history.json", "w"), indent=1)
    print("\nbest val mean macro-F1:", round(best, 3), "| saved:", a.out)
    print("per-class recall at best epoch is in", str(Path(a.out).with_suffix("")) + "_val_report.json")
    print("NEXT: python export_trained_model.py", a.out)


if __name__ == "__main__":
    main()
