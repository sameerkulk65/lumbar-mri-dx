"""
Plain-language display helpers for the per-disc results (no percentages, no jargon up front).

  region(level)        'Lumbar' or 'Sacral junction'
  plain_lines(disc)    list of (emoji, sentence) for everything flagged on a disc, or one 'looks healthy' line
  headline(disc)       one short sentence + colour for the disc card / diagram
  disc_crop_image(res, disc)   close-up picture of one disc
  spine_diagram_html(res)      simple column: vertebrae in grey, each disc coloured like a traffic light, sacrum at the bottom
  summary_sentence(res)        e.g. '5 discs checked: 1 looks healthy, 4 have something worth a doctor's attention.'
"""
import html

import cv2
import numpy as np

from src.disc_pipeline import FLAGS, crop_from_slice

COLORS = {"Herniated": "#d93025", "Thinning": "#f29900", "Degenerated": "#b07cc6", "Bulging": "#e6c619", "Normal": "#34a853"}
HEADLINE = {
    "Herniated": "May be herniated (disc pushing out)",
    "Thinning": "Disc space is thinner than normal",
    "Degenerated": "Disc looks worn or dried out",
    "Bulging": "Disc bulges slightly outward",
    "Normal": "Looks healthy",
}
LINES = {
    FLAGS[0]: ("🔴", "May be herniated: disc material could be pushing out. This is a screening hint only, a doctor must check."),
    FLAGS[1]: ("🟠", "Disc space is thinner than normal."),
    FLAGS[2]: ("🟡", "Disc bulges slightly outward."),
    FLAGS[3]: ("🟣", "Disc looks worn or dried out (age-related wear)."),
}


def region(level):
    return "Sacral junction (lowest disc, meets the sacrum)" if level == "L5/S1" else "Lumbar spine"


def plain_lines(d):
    out = [LINES[f] for f in FLAGS if d["flags"].get(f)]
    return out or [("🟢", "Looks healthy. Nothing was flagged on this disc.")]


def headline(d):
    return HEADLINE.get(d["label"], d["label"]), COLORS.get(d["label"], "#888888")


def disc_crop_image(res, d, size=180):
    r = crop_from_slice(res["image"], d["mask"])
    return cv2.cvtColor(cv2.resize(r[0], (size, size)), cv2.COLOR_GRAY2RGB) if r is not None else None


def summary_sentence(res):
    n = len(res["discs"]); ok = sum(d["label"] == "Normal" for d in res["discs"])
    return f"{n} discs checked: {ok} look healthy, {n - ok} have something worth a doctor's attention." if n else ""


def spine_diagram_html(res):
    """Top of the spine at the top of the picture. Discs are in res['discs'] from the bottom (L5/S1 first)."""
    discs = list(reversed(res["discs"]))
    rows = []
    vert = lambda name: (f'<div style="background:#e7e7ea;border:1px solid #c8c8cf;border-radius:8px;height:34px;'
                         f'display:flex;align-items:center;justify-content:center;color:#444;font-weight:600">{html.escape(name)}</div>')
    for i, d in enumerate(discs):
        top_v = d["level"].split("/")[0] if "/" in d["level"] else "vertebra"
        if i == 0:
            rows.append(vert(top_v))
        text, col = headline(d)
        dark = "#222" if d["label"] in ("Bulging", "Normal", "Thinning") else "#fff"
        rows.append(f'<div style="background:{col};color:{dark};border-radius:6px;height:26px;margin:3px 18px;display:flex;'
                    f'align-items:center;justify-content:center;font-size:13px;font-weight:600">{html.escape(d["level"])}</div>')
        bottom_v = d["level"].split("/")[1] if "/" in d["level"] else "vertebra"
        rows.append(vert("Sacrum" if bottom_v.startswith("S") else bottom_v))
    legend = "".join(f'<span style="display:inline-block;width:12px;height:12px;background:{c};border-radius:3px;margin:0 4px 0 10px"></span>{html.escape(t)}'
                     for t, c in (("healthy", COLORS["Normal"]), ("bulge", COLORS["Bulging"]), ("worn", COLORS["Degenerated"]),
                                  ("thin", COLORS["Thinning"]), ("herniation?", COLORS["Herniated"])))
    return (f'<div style="max-width:240px">{"".join(rows)}</div>'
            f'<div style="font-size:12px;color:#555;margin-top:8px">{legend}</div>')
