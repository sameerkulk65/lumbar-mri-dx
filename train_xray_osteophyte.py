"""
Train an osteophyte DETECTOR on spine X-rays (YOLO format, e.g. a Roboflow export of VinDr-SpineXR-style data).

Why X-ray: no open MRI dataset labels osteophytes. This model works on radiographs ONLY; it must not be run on MRI.

Usage (Colab GPU), after downloading a Roboflow dataset in "yolov8" format:
    python train_xray_osteophyte.py --data <dataset folder>/data.yaml --epochs 60 --copy-to <Drive folder>

It trains YOLOv8, then validates on the dataset's valid split and prints precision / recall / AP50 for every class,
highlighting the class whose name contains "osteo". Check that number before trusting the model.
"""
import argparse, json, shutil, sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--model", default="yolov8s.pt"); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--project", default="outputs/xray_osteophyte"); ap.add_argument("--copy-to", default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    from ultralytics import YOLO
    import yaml
    names = yaml.safe_load(open(a.data))["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    print("classes:", names)
    target = [i for i, n in enumerate(names) if "osteo" in str(n).lower()]
    assert target, f"no class with 'osteo' in its name among {names}; this dataset cannot train an osteophyte model"
    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project=a.project, name="run", seed=a.seed,
                exist_ok=True, patience=20, fliplr=0.5, flipud=0.0, plots=False)
    save_dir = Path(model.trainer.save_dir)                      # ultralytics may nest the project under runs/detect/
    best = save_dir / "weights" / "best.pt"
    m = YOLO(str(best)).val(data=a.data, imgsz=a.imgsz, split="val", plots=False)
    rep = {"classes": {}}
    for k, ci in enumerate(m.box.ap_class_index):
        rep["classes"][str(names[int(ci)])] = dict(precision=float(m.box.p[k]), recall=float(m.box.r[k]), ap50=float(m.box.ap50[k]))
    rep["osteophyte"] = {names[i]: rep["classes"].get(str(names[i])) for i in target}
    json.dump(rep, open(save_dir / "osteophyte_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))
    print("\nOsteophyte AP50 is the number to look at: below ~0.3 means the detector is not usable.")
    if a.copy_to:
        d = Path(a.copy_to); d.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, d / "osteophyte_xray_best.pt"); shutil.copy(save_dir / "osteophyte_report.json", d / "osteophyte_report.json")
        print("copied to", d)


if __name__ == "__main__":
    main()
