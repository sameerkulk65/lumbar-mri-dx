"""
Install the trained per-disc models into the app.

    python export_disc_pipeline.py --seg <disc_seg_model.pt> --cls <disc_crop_model.pt> --config <disc_pipeline_config.json>

Writes outputs/exports/disc_seg.pt, disc_cls.pt and disc_pipeline_config.json (the files frontend/app.py looks for),
after checking that they load and run. Restart Streamlit afterwards.
"""
import argparse, json, shutil, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from src.disc_pipeline import DiscPipeline, DiscSegNet, make_classifier, _state  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True); ap.add_argument("--cls", required=True)
    ap.add_argument("--config", default=None, help="disc_pipeline_config.json from eval_disc_pipeline.py (thresholds)")
    ap.add_argument("--dest", default="outputs/exports")
    a = ap.parse_args()
    dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
    seg = DiscSegNet(pretrained=False); seg.load_state_dict(_state(a.seg))            # strict: fails loudly on a mismatch
    cls = make_classifier(False); cls.load_state_dict(_state(a.cls))
    torch.save({"model": seg.state_dict()}, dest / "disc_seg.pt")
    torch.save({"model": cls.state_dict()}, dest / "disc_cls.pt")
    if a.config: shutil.copy(a.config, dest / "disc_pipeline_config.json")
    else: print("NOTE: no --config given; every flag will use the default threshold 0.5")
    pipe = DiscPipeline(str(dest / "disc_seg.pt"), str(dest / "disc_cls.pt"), str(dest / "disc_pipeline_config.json"))
    out = pipe.analyze(np.zeros((300, 300), np.uint8))
    print("loaded and ran on a blank image: discs found =", len(out["discs"]), "(0 is expected for a blank image)")
    print("thresholds in use:", {k: round(v, 2) for k, v in pipe.thr.items()})
    print("installed in", dest, "-> restart Streamlit to use it")


if __name__ == "__main__":
    main()
