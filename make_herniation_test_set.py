"""
Build an honest test set for the per-disc models: upright sagittal PNGs from SPIDER VALIDATION patients only
(patients the models never trained on), plus a CSV with the expert's grade for each of the 5 lowest discs.

  herniated/  slices of patients with at least one herniated disc
  other/      slices of patients with NO herniated disc (to check false alarms)

Run (Colab, after the SPIDER download):  python make_herniation_test_set.py --out /content/herniation_test
Then upload a PNG in the app and compare its table with  labels.csv  (columns: file, level, herniation, narrowing, bulging, degenerated).
"""
import argparse, os, sys, tempfile, zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.disc_pipeline import LEVELS_FROM_BOTTOM, to_uint8  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/spider"); ap.add_argument("--out", default="herniation_test")
    ap.add_argument("--series", default="t2", choices=["t1", "t2"]); ap.add_argument("--n-other", type=int, default=10)
    a = ap.parse_args()
    import SimpleITK as sitk
    D = Path(a.data_dir); out = Path(a.out)
    g = pd.read_csv(D / "radiological_gradings.csv")
    ov = pd.read_csv(D / "overview.csv"); mz = zipfile.ZipFile(D / "masks.zip")
    mnames = {Path(n).stem: n for n in mz.namelist() if n.endswith(".mha")}
    rows, n_other = [], 0
    for r in ov[ov.subset == "validation"].itertuples():
        stem = r.new_file_name
        if not stem.endswith("_" + a.series) or stem not in mnames or not (D / "images" / f"{stem}.mha").exists(): continue
        pid = int(stem.split("_")[0]); gp = g[g.Patient == pid]
        herni = bool(gp["Disc herniation"].max() == 1)
        if not herni and n_other >= a.n_other: continue
        img = sitk.GetArrayFromImage(sitk.ReadImage(str(D / "images" / f"{stem}.mha")))
        with tempfile.TemporaryDirectory() as td:
            open(os.path.join(td, "m.mha"), "wb").write(mz.read(mnames[stem])); msk = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(td, "m.mha")))
        ax = int(np.argmin(img.shape)); other = tuple(i for i in range(3) if i != ax)
        area = ((msk >= 201) & (msk <= 225)).sum(axis=other)
        # best slice = the one showing most of the 5 lowest discs
        si = int(area.argmax()); sl, sm = np.take(img, si, axis=ax), np.take(msk, si, axis=ax)
        vals = sorted(int(v) for v in np.unique(sm) if 201 <= v <= 225)
        if len(vals) > 1 and np.nonzero(sm == vals[0])[0].mean() < np.nonzero(sm == vals[-1])[0].mean():
            sl = sl[::-1].copy()                                             # upright: L5/S1 at the bottom
        sub = out / ("herniated" if herni else "other"); sub.mkdir(parents=True, exist_ok=True)
        fn = f"{'herniated' if herni else 'other'}__patient_{pid}_{a.series}.png"
        cv2.imwrite(str(sub / fn), to_uint8(sl))
        n_other += (not herni)
        for v in vals[:5]:
            q = gp[gp["IVD label"] == v - 200]
            if len(q):
                q = q.iloc[0]
                rows.append(dict(file=f"{sub.name}/{fn}", level=LEVELS_FROM_BOTTOM[v - 201], herniation=int(q["Disc herniation"]), narrowing=int(q["Disc narrowing"]),
                                 bulging=int(q["Disc bulging"]), degenerated=int(q["Pfirrman grade"] >= 3)))
    pd.DataFrame(rows).to_csv(out / "labels.csv", index=False)
    df = pd.DataFrame(rows)
    print(f"images: {df.file.nunique()} | herniated discs: {int(df.herniation.sum())} of {len(df)} graded discs")
    print(df.groupby('file').herniation.sum().sort_values(ascending=False).head(12))


if __name__ == "__main__":
    main()
