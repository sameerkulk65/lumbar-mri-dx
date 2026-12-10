"""
Osteophyte detection on spine X-rays (YOLOv8, trained with train_xray_osteophyte.py).

X-RAY ONLY. No open MRI data labels osteophytes, so this model must never be used on MRI.
Weights: outputs/exports/osteophyte_xray_best.pt
"""
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path("outputs/exports/osteophyte_xray_best.pt")
TARGET = "osteo"                                   # class names containing this are reported ("Osteophytes")


def load(path=WEIGHTS):
    """Returns a YOLO model, or None if the weights are missing. Raises ImportError if ultralytics is not installed."""
    if not Path(path).exists():
        return None
    from ultralytics import YOLO
    return YOLO(str(path))


def detect(model, gray_or_bgr, conf=0.25):
    """gray_or_bgr: uint8 image (H,W) or (H,W,3). Returns (annotated RGB image, list of dict(conf, box=(x0,y0,x1,y1)))."""
    img = gray_or_bgr
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    res = model.predict(img, conf=conf, imgsz=640, verbose=False)[0]
    names = res.names
    out = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    found = []
    for b in res.boxes:
        name = str(names[int(b.cls)])
        if TARGET not in name.lower():
            continue
        x0, y0, x1, y1 = [int(v) for v in b.xyxy[0].tolist()]; c = float(b.conf)
        found.append(dict(conf=c, box=(x0, y0, x1, y1)))
        cv2.rectangle(out, (x0, y0), (x1, y1), (230, 60, 60), 2)
        cv2.putText(out, f"osteophyte {c:.2f}", (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 60, 60), 1, cv2.LINE_AA)
    return out, sorted(found, key=lambda d: -d["conf"])
