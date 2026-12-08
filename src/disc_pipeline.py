"""
Per-disc analysis pipeline: find each intervertebral disc on a sagittal slice, crop it, and classify the crop.

  slice  ->  DiscSegNet (binary disc mask)  ->  connected components, ordered from the bottom
         ->  crop_from_slice (same code used to build the classifier's training crops)
         ->  crop classifier (timm MobileViT-v2, 4 independent flags)  ->  per-level findings

Levels are assigned by position, counting from the BOTTOM of the image: 1st disc = L5/S1, 2nd = L4/L5, ...
(this matches SPIDER's numbering, 201 = L5/S1). It assumes an upright sagittal slice that includes L5/S1.

Flags (SPIDER radiological gradings): Herniation, Narrowing (thinning), Bulging, Degenerated (Pfirrmann >= 3).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

FLAGS = ["Herniation", "Narrowing (thinning)", "Bulging", "Degenerated (Pfirrmann>=3)"]
LEVELS_FROM_BOTTOM = ["L5/S1", "L4/L5", "L3/L4", "L2/L3", "L1/L2", "T12/L1", "T11/T12", "T10/T11", "T9/T10"]
CROP_SIZE = 128
SEG_SIZE = 512


# ------------------------------------------------------------------ shared image helpers ----------
def to_uint8(sl):
    """Percentile-scale a 2-D slice (any dtype) to uint8, exactly as used for all training data."""
    sl = np.asarray(sl, dtype=np.float32)
    lo, hi = np.percentile(sl, 1), np.percentile(sl, 99.5)
    return (np.clip((sl - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)


def crop_from_slice(sl, sm, side_mult=2.2, size=CROP_SIZE, min_side=40):
    """Square crop around one disc (mask `sm`, same shape as slice `sl`), percentile-scaled and resized.
    Returns (uint8 crop[size, size], (y0, x0, side)) or None if the mask is empty."""
    ys, xs = np.nonzero(sm)
    if len(ys) == 0:
        return None
    sl = np.asarray(sl, dtype=np.float32)
    cy, cx = ys.mean(), xs.mean()
    side = max(int(max(np.ptp(ys) + 1, np.ptp(xs) + 1) * side_mult), min_side)
    pad = side
    slp = np.pad(sl, pad, mode="constant", constant_values=float(sl.min()))
    y0, x0 = int(cy - side / 2) + pad, int(cx - side / 2) + pad
    crop = slp[y0:y0 + side, x0:x0 + side]
    lo, hi = np.percentile(crop, 1), np.percentile(crop, 99.5)
    crop = (np.clip((crop - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
    return cv2.resize(crop, (size, size)), (y0 - pad, x0 - pad, side)


def crop_at(sl, cy, cx, side, size=CROP_SIZE):
    """Same cropping as crop_from_slice but with an explicit centre and side length (used to diagnose which part
    of a predicted mask - its position or its size - changes the classifier's answer)."""
    sl = np.asarray(sl, dtype=np.float32)
    side = int(side); pad = side
    slp = np.pad(sl, pad, mode="constant", constant_values=float(sl.min()))
    y0, x0 = int(cy - side / 2) + pad, int(cx - side / 2) + pad
    crop = slp[y0:y0 + side, x0:x0 + side]
    lo, hi = np.percentile(crop, 1), np.percentile(crop, 99.5)
    crop = (np.clip((crop - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
    return cv2.resize(crop, (size, size))


def norm_tensor(im_u8):
    """uint8 HxW -> float tensor [3,H,W] in [-1, 1] (same normalisation as the rest of the project)."""
    x = np.stack([im_u8] * 3, 0).astype(np.float32) / 255.0
    return torch.tensor((x - 0.5) / 0.5)


def disc_components(mask_bin, min_area=100):
    """Connected components of a binary mask, largest-first filtered, ordered from the bottom (largest y first).
    Returns a list of boolean masks."""
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask_bin.astype(np.uint8), connectivity=8)
    comps = [(cent[i][1], lab == i) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    comps.sort(key=lambda t: -t[0])
    return [m for _, m in comps]


# ------------------------------------------------------------------------- models ---------------
class DiscSegNet(nn.Module):
    """MobileViT-v2 encoder + FPN/PAN neck + the project's segmentation head, 2 classes (background, disc)."""

    def __init__(self, pretrained=True):
        super().__init__()
        from src.backbone import SpineEncoder
        from src.heads import SegmentationHead
        self.encoder = SpineEncoder("mobilevitv2_100", 256, pretrained)
        self.head = SegmentationHead(256, 2)

    def forward(self, x):
        return self.head(self.encoder(x))


def make_classifier(pretrained=False):
    import timm
    return timm.create_model("mobilevitv2_100", pretrained=pretrained, num_classes=len(FLAGS))


def _state(path):
    ck = torch.load(path, map_location="cpu")
    for k in ("model", "state_dict"):
        if isinstance(ck, dict) and k in ck:
            return ck[k]
    return ck


# ------------------------------------------------------------------------ pipeline --------------
class DiscPipeline:
    def __init__(self, seg_path, cls_path, config_path=None, device="cpu"):
        self.dev = device
        self.seg = DiscSegNet(pretrained=False); self.seg.load_state_dict(_state(seg_path)); self.seg.eval().to(device)
        self.cls = make_classifier(False); self.cls.load_state_dict(_state(cls_path)); self.cls.eval().to(device)
        cfg = json.load(open(config_path)) if config_path and Path(config_path).exists() else {}
        self.thr = cfg.get("thresholds", {f: 0.5 for f in FLAGS})
        self.config = cfg

    @torch.no_grad()
    def analyze(self, gray, max_discs=5):
        """gray: 2-D uint8/float array (an upright sagittal slice). Returns dict with per-disc findings."""
        base = cv2.resize(to_uint8(gray), (SEG_SIZE, SEG_SIZE))
        logits = self.seg(norm_tensor(base)[None].to(self.dev))
        prob = torch.softmax(logits, 1)[0, 1].cpu().numpy()
        comps = disc_components(prob > 0.5)[:max_discs]
        discs = []
        for i, m in enumerate(comps):
            crop, box = crop_from_slice(base, m)
            p = torch.sigmoid(self.cls(norm_tensor(crop)[None].to(self.dev)))[0].cpu().numpy()
            probs = {f: float(p[k]) for k, f in enumerate(FLAGS)}
            flags = {f: probs[f] >= self.thr.get(f, 0.5) for f in FLAGS}
            discs.append(dict(level=LEVELS_FROM_BOTTOM[i] if i < len(LEVELS_FROM_BOTTOM) else f"disc {i + 1}",
                              box=box, probs=probs, flags=flags, label=derive_label(flags), mask=m))
        return dict(image=base, disc_prob=prob, discs=discs)


def derive_label(flags):
    """One summary label per disc, by clinical priority (same order used for the whole-slice experiments)."""
    if flags[FLAGS[0]]: return "Herniated"
    if flags[FLAGS[1]]: return "Thinning"
    if flags[FLAGS[2]]: return "Bulging"
    if flags[FLAGS[3]]: return "Degenerated"
    return "Normal"


# ------------------------------------------------------------------- display helpers (used by the app) ---
_LABEL_COLORS = {"Herniated": (220, 40, 40), "Thinning": (240, 140, 20), "Bulging": (230, 190, 20),
                 "Degenerated": (150, 80, 200), "Normal": (40, 170, 70)}


def overlay_image(res):
    """RGB image with a labelled box around every disc found."""
    img = cv2.cvtColor(res["image"], cv2.COLOR_GRAY2RGB)
    for d in res["discs"]:
        y0, x0, side = d["box"]; col = _LABEL_COLORS.get(d["label"], (200, 200, 200))
        cv2.rectangle(img, (x0, y0), (x0 + side, y0 + side), col, 2)
        cv2.putText(img, f'{d["level"]} {d["label"]}', (max(2, x0), max(14, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return img


def findings_table(res):
    """pandas DataFrame: one row per disc; a probability is marked with an arrow when it passes its threshold."""
    import pandas as pd
    rows = []
    for d in res["discs"]:
        row = {"Level": d["level"], "Summary": d["label"]}
        for f in FLAGS:
            row[f] = f'{d["probs"][f] * 100:.0f}%' + (" <" if d["flags"][f] else "")
        rows.append(row)
    return pd.DataFrame(rows).set_index("Level") if rows else pd.DataFrame()
