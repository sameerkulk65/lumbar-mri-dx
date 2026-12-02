"""
Train the DISC FINDER: a binary segmentation model (background / disc) on SPIDER sagittal slices.
Its output is cut into individual discs, which the crop classifier (spider_disc_crops.py) then grades.

Data: SPIDER images + masks (Zenodo 10159290, CC BY 4.0).  Any voxel with a mask value 201..225 is a disc.
For every T1 / T2 series we keep up to 6 slices with the largest disc area. Split by patient, using SPIDER's own
training / validation assignment.

Usage (Colab GPU):   python train_disc_segmenter.py --download all --epochs 30 --copy-to <Drive folder>
Local plumbing test: python train_disc_segmenter.py --synthetic-test
Resume:              add --resume <out>_last.pt
"""
import argparse, json, os, pickle, random, sys, tempfile, time, zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, ".")
from src.disc_pipeline import DiscSegNet, SEG_SIZE, norm_tensor, to_uint8  # noqa: E402
from train_spider_morphology import Saver, fetch, ZENODO, download as download_images  # noqa: E402


def build_slice_table(data_dir, size, per_series=6):
    import SimpleITK as sitk
    data_dir = Path(data_dir)
    ov = pd.read_csv(data_dir / "overview.csv")
    mz = zipfile.ZipFile(data_dir / "masks.zip")
    mnames = {Path(n).stem: n for n in mz.namelist() if n.endswith(".mha")}
    rows, skipped = [], 0
    for r in ov.itertuples():
        stem = r.new_file_name
        if not (stem.endswith("_t1") or stem.endswith("_t2")): continue
        ip = data_dir / "images" / f"{stem}.mha"
        if not ip.exists() or stem not in mnames: continue
        try:
            img = sitk.GetArrayFromImage(sitk.ReadImage(str(ip)))
            with tempfile.TemporaryDirectory() as td:
                open(os.path.join(td, "m.mha"), "wb").write(mz.read(mnames[stem]))
                msk = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(td, "m.mha")))
            assert img.shape == msk.shape
            ax = int(np.argmin(img.shape)); other = tuple(i for i in range(3) if i != ax)
            disc = (msk >= 201) & (msk <= 225)
            area = disc.sum(axis=other)
            for si in np.argsort(-area)[:per_series]:
                if area[si] < 30: continue
                im = cv2.resize(to_uint8(np.take(img, int(si), axis=ax)), (size, size))
                mk = cv2.resize(np.take(disc, int(si), axis=ax).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
                rows.append(dict(img=im, mask=mk, patient=int(stem.split("_")[0]), series=stem[-2:], subset=r.subset))
        except Exception as e:
            skipped += 1; print("skip", stem, type(e).__name__, e)
    print(f"slices: {len(rows)} from {len({r['patient'] for r in rows})} patients (skipped series: {skipped})")
    return rows


class Slices(torch.utils.data.Dataset):
    def __init__(self, rows, train): self.rows, self.train = rows, train
    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]; im, mk = r["img"], r["mask"]
        if self.train:
            h, w = im.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-8, 8), random.uniform(0.9, 1.1))
            M[:, 2] += (random.uniform(-0.04, 0.04) * w, random.uniform(-0.04, 0.04) * h)
            im = cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mk = cv2.warpAffine(mk, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            im = np.clip(im.astype(np.float32) * random.uniform(0.85, 1.15) + random.uniform(-12, 12), 0, 255).astype(np.uint8)
        return norm_tensor(im), torch.tensor(mk, dtype=torch.long)


def loss_fn(logits, y):
    ce = F.cross_entropy(logits, y, weight=torch.tensor([1.0, 3.0], device=logits.device))
    p = torch.softmax(logits, 1)[:, 1]; t = (y == 1).float()
    dice = 1 - (2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)
    return ce + dice.mean()


@torch.no_grad()
def evaluate(model, loader, dev):
    from src.disc_pipeline import disc_components
    model.eval(); dices = []; cnt_ok = n = 0
    for x, y in loader:
        pred = model(x.to(dev)).argmax(1).cpu()
        for p, t in zip(pred, y):
            p, t = (p == 1), (t == 1)
            dices.append(float((2 * (p & t).sum() + 1) / (p.sum() + t.sum() + 1)))
            n += 1; cnt_ok += len(disc_components(p.numpy(), 100)) == len(disc_components(t.numpy(), 100))
    return dict(dice=float(np.mean(dices)), disc_count_match=cnt_ok / max(1, n), n=n)


def synthetic_rows(size, n=60):
    rng = np.random.default_rng(0); rows = []
    for i in range(n):
        im = rng.normal(80, 20, (size, size)).clip(0, 255); mk = np.zeros((size, size), np.uint8)
        for k in range(4):
            cy = int(size * (0.25 + 0.17 * k)); cv2.ellipse(mk, (size // 2, cy), (size // 8, size // 40), 0, 0, 360, 1, -1)
        im[mk == 1] += 90
        rows.append(dict(img=im.astype(np.uint8), mask=mk, patient=i, series="t1", subset="validation" if i >= n - 12 else "training"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/spider"); ap.add_argument("--download", default=None)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--size", type=int, default=SEG_SIZE)
    ap.add_argument("--out", default="outputs/checkpoints/disc_seg_model.pt")
    ap.add_argument("--copy-to", default=None); ap.add_argument("--push-branch", default=None)
    ap.add_argument("--resume", default=None); ap.add_argument("--synthetic-test", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; print("device:", dev)
    data_dir = Path(a.data_dir)
    if a.synthetic_test:
        a.size = 256; rows = synthetic_rows(a.size); epochs = 3; pretrained = False
    else:
        if a.size != SEG_SIZE: print(f"WARNING: the app pipeline expects size {SEG_SIZE}; got {a.size}")
        if a.download:
            download_images(a.data_dir, a.download); fetch(ZENODO.format("masks.zip"), data_dir / "masks.zip")
        cache = data_dir / f"disc_slices_{a.size}.pkl"
        if cache.exists(): rows = pickle.load(open(cache, "rb")); print("loaded slice cache", len(rows))
        else: rows = build_slice_table(data_dir, a.size); pickle.dump(rows, open(cache, "wb"))
        epochs = a.epochs; pretrained = True
    tr = [r for r in rows if r["subset"] == "training"]; va = [r for r in rows if r["subset"] == "validation"]
    assert tr and va and not ({r["patient"] for r in tr} & {r["patient"] for r in va}), "bad split"
    print(f"train slices {len(tr)} (patients {len({r['patient'] for r in tr})}) | val slices {len(va)} (patients {len({r['patient'] for r in va})})")
    ltr = torch.utils.data.DataLoader(Slices(tr, True), batch_size=a.batch_size, shuffle=True, drop_last=len(tr) > a.batch_size)
    lva = torch.utils.data.DataLoader(Slices(va, False), batch_size=a.batch_size)
    model = DiscSegNet(pretrained=pretrained).to(dev)
    opt = torch.optim.AdamW([{"params": model.encoder.backbone.parameters(), "lr": a.lr / 10},
                             {"params": list(model.encoder.neck.parameters()) + list(model.head.parameters()), "lr": a.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-6)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    stem = str(Path(a.out).with_suffix("")); last_path, rep_path = stem + "_last.pt", stem + "_val_report.json"
    saver = Saver(a.copy_to, a.push_branch)
    best, history, start = -1.0, [], 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu"); model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        print(f"resumed: continuing at epoch {start}, best val Dice so far {best:.3f}")
    for ep in range(start, epochs):
        t0 = time.time(); model.train(); tot = n = 0
        for x, y in ltr:
            x, y = x.to(dev), y.to(dev)
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * x.size(0); n += x.size(0)
        sched.step(); res = evaluate(model, lva, dev)
        history.append(dict(epoch=ep, train_loss=tot / max(1, n), **res))
        print(f"epoch {ep:02d} | loss {tot / max(1, n):.3f} | val Dice {res['dice']:.3f} | disc-count match {res['disc_count_match']:.2f} | {time.time() - t0:.0f}s")
        if res["dice"] > best:
            best = res["dice"]; torch.save({"model": model.state_dict(), "epoch": ep, "val_dice": best}, a.out); json.dump(res, open(rep_path, "w"), indent=1)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep, "best": best, "history": history}, last_path)
        json.dump(history, open(stem + "_history.json", "w"), indent=1)
        saver.save([a.out, rep_path, last_path, stem + "_history.json"], f"disc-seg: epoch {ep}, best Dice {best:.3f}")
    print("\nbest val Dice:", round(best, 3), "| report:", rep_path)
    print("Dice ~0.85+ with 'disc-count match' near 1.0 means the disc finder is good enough to chain with the classifier.")


if __name__ == "__main__":
    main()
