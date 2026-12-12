import sys, json, time
import numpy as np
import torch
import torch.nn as nn
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
import streamlit as st

sys.path.insert(0, ".")
from src.model import build_model
from src.xai import GradCAMPlusPlus, overlay_heatmap, mc_dropout_uncertainty
from src.deploy import ClinicalInferenceEngine, to_fhir_report, export_torchscript

# ── PAGE CONFIG
st.set_page_config(
    page_title="Lumbar MRI Diagnostic AI",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS
st.markdown("""
<style>
.main-header {
    font-size: 2.4rem; font-weight: 800; text-align: center;
    padding: 1.25rem 0 0.5rem 0;
    background: linear-gradient(90deg, #6366f1, #8b5cf6 45%, #ec4899);
    -webkit-background-clip: text; background-clip: text;
    color: transparent;
}
.sub-header {
    font-size: 1.05rem; color: #6b7280;
    text-align: center; margin-bottom: 1.25rem;
}
.disclaimer {
    background: linear-gradient(135deg, #fff7ed, #fef3c7);
    border: 1px solid #fbbf24; border-left: 5px solid #f59e0b;
    border-radius: 10px; padding: 0.75rem 1.1rem;
    font-size: 0.85rem; color: #92400e; margin-top: 1rem;
}

/* Colored section headers */
.section-header {
    display: flex; align-items: center; gap: 0.6rem;
    font-size: 1.3rem; font-weight: 700; color: #ffffff;
    padding: 0.55rem 1rem; border-radius: 10px;
    margin: 1.1rem 0 0.9rem 0;
}

/* Stat cards */
.stat-card {
    border-radius: 12px; padding: 0.9rem 0.6rem; text-align: center;
    color: #ffffff; box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}
.stat-card .stat-value { font-size: 1.6rem; font-weight: 800; line-height: 1.2; }
.stat-card .stat-label { font-size: 0.78rem; font-weight: 600; opacity: 0.92; margin-top: 0.15rem; }

/* Step badges in Quick Guide */
.step-badge {
    display: flex; align-items: center; gap: 0.6rem;
    margin: 0.35rem 0; font-size: 0.92rem; color: #374151;
}
.step-num {
    flex: 0 0 auto; width: 1.5rem; height: 1.5rem; border-radius: 50%;
    background: linear-gradient(135deg, #6366f1, #ec4899);
    color: #fff; font-size: 0.78rem; font-weight: 700;
    display: flex; align-items: center; justify-content: center;
}

/* Upload dropzone accent */
[data-testid="stFileUploaderDropzone"] {
    border: 2px dashed #a5b4fc !important;
    background: #f5f6ff !important; border-radius: 12px !important;
}

/* Sidebar accent */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f5f3ff 0%, #eef2ff 100%);
}
</style>
""", unsafe_allow_html=True)


# ── COLOR HELPERS
SECTION_COLORS = {
    "indigo": "linear-gradient(90deg,#6366f1,#818cf8)",
    "violet": "linear-gradient(90deg,#8b5cf6,#a78bfa)",
    "pink":   "linear-gradient(90deg,#ec4899,#f472b6)",
    "red":    "linear-gradient(90deg,#dc2626,#f87171)",
    "amber":  "linear-gradient(90deg,#f59e0b,#fbbf24)",
    "teal":   "linear-gradient(90deg,#0d9488,#2dd4bf)",
    "green":  "linear-gradient(90deg,#16a34a,#4ade80)",
    "blue":   "linear-gradient(90deg,#2563eb,#60a5fa)",
}


def section_header(icon, title, color="indigo"):
    st.markdown(
        '<div class="section-header" style="background:{bg}">{icon} {title}</div>'.format(
            bg=SECTION_COLORS.get(color, SECTION_COLORS["indigo"]), icon=icon, title=title),
        unsafe_allow_html=True)


def stat_card(col, label, value, color="blue"):
    col.markdown(
        '<div class="stat-card" style="background:{bg}">'
        '<div class="stat-value">{value}</div>'
        '<div class="stat-label">{label}</div></div>'.format(
            bg=SECTION_COLORS.get(color, SECTION_COLORS["blue"]), value=value, label=label),
        unsafe_allow_html=True)


# ── MODEL LOADING
@st.cache_resource(show_spinner="Loading diagnostic model...")
def load_engine():
    with open("configs/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model_pt = Path("outputs/exports/lumbar_model.pt")
    if not model_pt.exists():
        model = build_model(cfg)
        state_dict_path = Path("outputs/exports/lumbar_state_dict.pt")
        if state_dict_path.exists():
            state = torch.load(state_dict_path, map_location="cpu")
            model.load_state_dict(state, strict=False)
        else:
            st.warning(
                "No trained weights found for inference "
                "(outputs/exports/lumbar_state_dict.pt) -- using untrained model.")
        model.eval()
        export_torchscript(model, str(model_pt), cfg["data"]["image_size"])
    engine = ClinicalInferenceEngine(str(model_pt))
    return engine, cfg


@st.cache_resource(show_spinner="Loading XAI model...")
def load_xai_model():
    with open("configs/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model = build_model(cfg)
    state_dict_path = Path("outputs/exports/lumbar_state_dict.pt")
    if state_dict_path.exists():
        state = torch.load(state_dict_path, map_location="cpu")
        model.load_state_dict(state, strict=False)
    else:
        st.warning(
            "No trained weights found for GradCAM/uncertainty "
            "(outputs/exports/lumbar_state_dict.pt) -- using untrained model.")
    model.eval()
    return model


@st.cache_resource(show_spinner="Loading per-disc models...")
def load_disc_pipeline():
    """Experimental per-disc analysis. Returns None when the three exported files are missing."""
    seg, cls = Path("outputs/exports/disc_seg.pt"), Path("outputs/exports/disc_cls.pt")
    cfg = Path("outputs/exports/disc_pipeline_config.json")
    if not (seg.exists() and cls.exists()):
        return None
    from src.disc_pipeline import DiscPipeline
    return DiscPipeline(str(seg), str(cls), str(cfg))


# ── IMAGE HELPERS
def load_uploaded_image(uploaded_file):
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (512, 512))
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def img_to_tensor(img_rgb):
    img = img_rgb.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5
    return torch.tensor(img.transpose(2, 0, 1)[None], dtype=torch.float32)


# ── PLOT HELPERS
def plot_gradcam(img_tensor, model, task="classification", class_idx=1, title=""):
    target_layer = list(model.encoder.backbone.encoder.children())[-1]
    gcam = GradCAMPlusPlus(model, target_layer)
    cam = gcam.generate(img_tensor, task=task, class_idx=class_idx)
    overlay = overlay_heatmap(img_tensor, cam)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    img_np = (img_tensor[0, 0].detach().cpu().numpy() * 0.5 + 0.5).clip(0, 1)
    axes[0].imshow(img_np, cmap="gray")
    axes[0].set_title("Input MRI", fontsize=11)
    axes[0].axis("off")
    axes[1].imshow(overlay)
    axes[1].set_title("GradCAM++ - {}".format(title), fontsize=11)
    axes[1].axis("off")
    sm = cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
    plt.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04, label="Activation")
    plt.tight_layout()
    return fig


def plot_uncertainty(unc_result):
    conditions = ["SCS", "LFN", "RFN", "LSS", "RSS"]
    levels = ["L1/L2", "L2/L3", "L3/L4", "L4/L5", "L5/S1"]
    unc_map = unc_result["std"][0].mean(-1).cpu().numpy().reshape(5, 5)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(unc_map, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=0.3)
    ax.set_xticks(range(5))
    ax.set_xticklabels(levels, fontsize=9)
    ax.set_yticks(range(5))
    ax.set_yticklabels(conditions, fontsize=9)
    ax.set_title("Epistemic Uncertainty (MC-Dropout)", fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Std deviation")
    for i in range(5):
        for j in range(5):
            color = "white" if unc_map[i, j] > 0.15 else "black"
            ax.text(j, i, "{:.2f}".format(unc_map[i, j]),
                    ha="center", va="center", fontsize=8, color=color)
    plt.tight_layout()
    return fig


def color_grade(val):
    s = str(val)
    if "Severe" in s:
        return "background-color: #ffebee; color: #c62828; font-weight: bold"
    if "Moderate" in s:
        return "background-color: #fff8e1; color: #e65100; font-weight: bold"
    if "Normal" in s:
        return "background-color: #e8f5e9; color: #2e7d32"
    return ""


def color_morph(val):
    s = str(val)
    if "Normal" in s:
        return "background-color: #e8f5e9; color: #2e7d32"
    if "Herniated" in s or "Osteophyte" in s:
        return "background-color: #ffebee; color: #c62828; font-weight: bold"
    return "background-color: #fff8e1; color: #e65100; font-weight: bold"


# ── SIDEBAR
with st.sidebar:
    st.title("Settings")
    image_type = st.radio("Image type", ["MRI", "X-ray (osteophyte only)"], index=0,
                          help="Osteophyte detection works on spine X-rays only (no open MRI data labels it). "
                               "Choose X-ray to run that detector instead of the MRI models.")
    st.subheader("Analysis Options")
    show_advanced = st.checkbox("Show advanced technical results (percentages)", value=False,
                                help="The original whole-image model tables with grades and confidence percentages. Off keeps the page simple.")
    run_morphology = st.checkbox("Disc morphology", value=True,
                                  help="Normal/Degenerated/Bulging/Herniated/Thinning/Osteophyte "
                                       "for L3/L4, L4/L5 (lumbar) and L5/S1 (sacral).")
    run_discs = st.checkbox("Per-disc analysis (experimental)", value=True,
                            help="Finds each disc, crops it and grades Herniation / Thinning / Bulging / "
                                 "Degeneration. Needs the exported per-disc models (see README / report).")
    run_gradcam = st.checkbox("GradCAM++ heatmap", value=False)
    run_uncertainty = st.checkbox("Uncertainty analysis", value=False)
    mc_passes = st.slider("MC-Dropout passes", 5, 30, 5,
                           help="More passes = smoother uncertainty estimate but slower (roughly 1s/pass on CPU).")
    st.subheader("GradCAM Target")
    gcam_task = "classification"
    grade_names = ["Normal/Mild", "Moderate", "Severe"]
    gcam_class = st.selectbox(
        "Grade to explain", options=[0, 1, 2],
        format_func=lambda i: grade_names[i], index=1)
    st.subheader("Export")
    export_fhir = st.checkbox("Export FHIR report", value=True)
    st.divider()
    st.caption("Model: MobileViT-v2 + FPN")
    st.caption("Params: 10.59M")
    st.caption("Device: CPU")


# ── HEADER
st.markdown('<div class="main-header">Lumbar MRI Diagnostic AI</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Multi-disease detection and explainable '
    'grading for lumbosacral MRI</div>',
    unsafe_allow_html=True)
st.markdown(
    '<div class="disclaimer">Research prototype only. Not validated for '
    'clinical use. All findings must be reviewed by a qualified radiologist '
    'before any clinical decision is made.</div>',
    unsafe_allow_html=True)
st.divider()


# ── UPLOAD
col_upload, col_info = st.columns([2, 1])
with col_upload:
    section_header("📤", "Upload MRI Image", "indigo")
    uploaded = st.file_uploader(
        "Upload a lumbar MRI slice (JPG or PNG)",
        type=["jpg", "jpeg", "png"],
    )
with col_info:
    section_header("🧭", "Quick Guide", "pink")
    steps = [
        "Upload a lumbar MRI image",
        "Click **Run Analysis**",
        "View findings, heatmaps and uncertainty",
        "Download the FHIR report",
    ]
    for i, step in enumerate(steps, 1):
        st.markdown(
            '<div class="step-badge"><span class="step-num">{}</span>{}</div>'.format(i, step),
            unsafe_allow_html=True)


# ── MAIN ANALYSIS
if uploaded is not None:
    if image_type.startswith("X-ray"):
        section_header("🦴", "Osteophyte detection (X-ray)", "teal")
        try:
            from src import xray_osteophyte
            xmodel = st.cache_resource(xray_osteophyte.load)()
        except ImportError:
            st.error("The X-ray detector needs the 'ultralytics' package:  pip install ultralytics")
            st.stop()
        if xmodel is None:
            st.info("X-ray model not installed (expected outputs/exports/osteophyte_xray_best.pt).")
            st.stop()
        xconf = st.slider("Detection confidence", 0.05, 0.9, 0.25, 0.05)
        raw = cv2.imdecode(np.frombuffer(uploaded.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            st.error("Could not read image. Please upload a valid JPG or PNG.")
            st.stop()
        shown, found = xray_osteophyte.detect(xmodel, raw, xconf)
        c1, c2 = st.columns([2, 1])
        c1.image(shown, caption="Detected osteophytes", use_container_width=True)
        c2.metric("Osteophytes found", len(found))
        for i, d in enumerate(found, 1):
            c2.write(f"{i}. confidence {d['conf']:.0%}")
        st.caption("X-ray only. Trained on a small public spine X-ray set (about 360 images; osteophyte AP50 about 0.70 on "
                   "102 validation images, which were also used to choose the best epoch). Spine region is not restricted to "
                   "the lumbar spine. Research prototype, not for clinical use.")
        st.stop()
    img_rgb = load_uploaded_image(uploaded)
    if img_rgb is None:
        st.error("Could not read image. Please upload a valid JPG or PNG.")
        st.stop()

    st.image(img_rgb[:, :, 0], caption="Uploaded MRI",
             width=300, clamp=True)

    run_btn = st.button("Run Analysis", type="primary", use_container_width=True)

    if run_btn:
        engine, cfg = load_engine()
        img_tensor = img_to_tensor(img_rgb)

        with st.spinner("Running inference..."):
            result = engine.predict(img_rgb)

        st.success("Analysis complete in {} ms".format(result["latency_ms"]))
        st.divider()

        # SHARED FINDINGS SETUP
        findings = result["findings"]

        conditions = [
            "Spinal canal stenosis",
            "Left neural foraminal narrowing",
            "Right neural foraminal narrowing",
            "Left subarticular stenosis",
            "Right subarticular stenosis",
        ]
        LUMBAR_LEVELS = ["L1/L2", "L2/L3", "L3/L4", "L4/L5"]
        SACRAL_LEVELS = ["L5/S1"]
        morphology = result.get("morphology", {}) if run_morphology else {}
        LUMBAR_MORPH_LEVELS = ["L3/L4", "L4/L5"]
        SACRAL_MORPH_LEVELS = ["L5/S1 (Sacral)"]

        def build_findings_df(levels):
            rows = []
            for cond in conditions:
                row = {"Condition": cond}
                for level in levels:
                    key = "{}_{}".format(cond, level)
                    info = findings.get(key, {"grade": "N/A", "confidence": 0})
                    row[level] = "{} ({:.0f}%)".format(
                        info["grade"], info["confidence"] * 100)
                rows.append(row)
            return pd.DataFrame(rows).set_index("Condition")

        def region_counts(levels):
            keys = ["{}_{}".format(c, l) for c in conditions for l in levels]
            sev = sum(1 for k in keys if findings.get(k, {}).get("grade") == "Severe")
            mod = sum(1 for k in keys if findings.get(k, {}).get("grade") == "Moderate")
            nor = sum(1 for k in keys if findings.get(k, {}).get("grade") == "Normal/Mild")
            return sev, mod, nor, len(keys)

        if not show_advanced:
            # SIMPLE VIEW: words only, no percentages
            WORD = {"Normal/Mild": "Normal / mild", "Moderate": "Moderate", "Severe": "Severe"}

            def simple_df(levels):
                rows = []
                for cond in conditions:
                    row = {"What was checked": cond}
                    for level in levels:
                        g = findings.get("{}_{}".format(cond, level), {}).get("grade", "N/A")
                        row[level] = WORD.get(g, g)
                    rows.append(row)
                return pd.DataFrame(rows).set_index("What was checked")

            def simple_region(title, icon, levels, morph_keys):
                section_header(icon, title, "blue")
                sev, mod, _, _ = region_counts(levels)
                if sev:
                    st.error("{} severe finding(s) in this area.".format(sev))
                elif mod:
                    st.warning("{} moderate finding(s) in this area.".format(mod))
                else:
                    st.success("Nothing more than mild was found in this area.")
                st.dataframe(simple_df(levels).style.map(
                    lambda v: color_grade("Normal/Mild" if v == "Normal / mild" else v)),
                    use_container_width=True)
                if run_morphology:
                    for k in morph_keys:
                        if k in morphology:
                            st.markdown("**Disc type at {}:** {}".format(
                                k.replace(" (Sacral)", ""), morphology[k]["type"]))

            # Only used when the per-disc models are missing; otherwise the per-disc results
            # below give ONE consistent answer for the lumbar and sacral areas.
            if not (run_discs and load_disc_pipeline() is not None):
                simple_region("Lumbar (L1/L2 to L4/L5)", "🦵", LUMBAR_LEVELS, LUMBAR_MORPH_LEVELS)
                st.divider()
                simple_region("Sacral (L5/S1)", "🦴", SACRAL_LEVELS, SACRAL_MORPH_LEVELS)
                st.caption("Normal / mild, Moderate and Severe describe how much the spinal canal or nerve "
                           "openings are narrowed. Screening result only.")

        if show_advanced:
            st.caption(
                "💡 **Confidence** (in parentheses) is the model's own certainty in its "
                "predicted grade -- the probability it assigned to that answer versus "
                "the alternatives. It reflects how sure the model felt, not a "
                "verified-correct diagnosis."
            )

            # PART 1: LUMBAR
            section_header("🦵", "Lumbar (L1/L2 - L4/L5)", "blue")
            sev, mod, nor, total = region_counts(LUMBAR_LEVELS)
            m1, m2, m3, m4 = st.columns(4)
            stat_card(m1, "Total findings", total, "indigo")
            stat_card(m2, "Severe",   sev, "red")
            stat_card(m3, "Moderate", mod, "amber")
            stat_card(m4, "Normal",   nor, "green")
            st.dataframe(
                build_findings_df(LUMBAR_LEVELS).style.map(color_grade),
                use_container_width=True)

            # PART 2: SACRAL
            st.divider()
            section_header("🦴", "Sacral (L5/S1)", "blue")
            sev, mod, nor, total = region_counts(SACRAL_LEVELS)
            m1, m2, m3, m4 = st.columns(4)
            stat_card(m1, "Total findings", total, "indigo")
            stat_card(m2, "Severe",   sev, "red")
            stat_card(m3, "Moderate", mod, "amber")
            stat_card(m4, "Normal",   nor, "green")
            st.dataframe(
                build_findings_df(SACRAL_LEVELS).style.map(color_grade),
                use_container_width=True)
            st.caption("L5/S1 is the \"sacral\" level per the project brief -- "
                       "the sacrum is a single fused bone with no discs of its "
                       "own beyond the L5/S1 junction.")

            # PART 3: DISC MORPHOLOGY
            if run_morphology:
                st.divider()
                section_header("🧬", "Disc Morphology", "violet")
                all_morph_levels = LUMBAR_MORPH_LEVELS + SACRAL_MORPH_LEVELS
                region_morph = {lvl: morphology[lvl] for lvl in all_morph_levels if lvl in morphology}
                if region_morph:
                    morph_cols = st.columns(len(region_morph))
                    morph_palette = ["indigo", "violet", "pink"]
                    for i, (level, info) in enumerate(region_morph.items()):
                        stat_card(
                            morph_cols[i],
                            level,
                            "{} ({:.0f}%)".format(info["type"], info["confidence"] * 100),
                            morph_palette[i % len(morph_palette)],
                        )
                    morph_df = pd.DataFrame([
                        {"Level": level, "Type": info["type"],
                         "Confidence": "{:.0f}%".format(info["confidence"] * 100)}
                        for level, info in region_morph.items()
                    ]).set_index("Level")
                    st.dataframe(morph_df.style.map(color_morph, subset=["Type"]),
                                 use_container_width=True)
                    with st.expander("What do these mean?"):
                        st.markdown(
                            "**Disc Morphology** classifies each disc into one of six "
                            "structural categories -- a different question from Clinical "
                            "Findings' severity grade (\"how bad is it?\" vs \"what kind "
                            "of change is it?\"):\n"
                            "- **Normal** -- structurally healthy\n"
                            "- **Degenerated** -- wear/breakdown, an early sign of disc aging\n"
                            "- **Bulging** -- the disc has expanded outward beyond its normal boundary\n"
                            "- **Herniated** -- disc material has pushed through a tear in its outer wall\n"
                            "- **Thinning** -- loss of disc height/volume\n"
                            "- **Disc Degeneration with Osteophyte formation** -- degeneration "
                            "plus bone spurs forming at the disc edges\n\n"
                            "The **percentage** is the model's confidence in its chosen "
                            "category -- the share of its total probability placed on that "
                            "one answer out of the six options. It reflects how sure the "
                            "model felt, not a measured severity or a guarantee of correctness."
                        )


        # PER-DISC ANALYSIS (experimental)
        if run_discs:
            st.divider()
            section_header("🔬", "Disc-by-disc analysis", "teal")
            disc_pipe = load_disc_pipeline()
            if disc_pipe is None:
                st.info("Per-disc models are not installed (expected outputs/exports/disc_seg.pt, disc_cls.pt). "
                        "Train them with train_disc_segmenter.py and spider_disc_crops.py, then run export_disc_pipeline.py.")
            else:
                from src.disc_pipeline import overlay_image
                with st.spinner("Finding and grading discs..."):
                    disc_res = disc_pipe.analyze(img_rgb[:, :, 0])
                if not disc_res["discs"]:
                    st.warning("No discs were found. This works on upright sagittal slices that show the lower lumbar spine.")
                else:
                    from src.disc_view import (disc_crop_image, headline, plain_lines, region,
                                               spine_diagram_html, summary_sentence)
                    st.subheader(summary_sentence(disc_res))
                    c1, c2 = st.columns([1, 1])
                    c1.image(overlay_image(disc_res), caption="Your scan, with each disc found and coloured", use_container_width=True)
                    c2.markdown("**Spine map** (top of the back at the top, sacrum at the bottom)")
                    c2.markdown(spine_diagram_html(disc_res), unsafe_allow_html=True)
                    def disc_card(d):
                        title, col = headline(d)
                        k1, k2 = st.columns([1, 3])
                        crop = disc_crop_image(disc_res, d)
                        if crop is not None:
                            k1.image(crop, caption=d["level"], width=150)
                        k2.markdown(f'<span style="font-size:20px;font-weight:700">{d["level"]}</span> '
                                    f'<span style="color:#666">&nbsp;{region(d["level"])}</span><br>'
                                    f'<span style="background:{col};color:#fff;padding:2px 10px;border-radius:12px;font-weight:600">{title}</span>',
                                    unsafe_allow_html=True)
                        for emoji, line in plain_lines(d):
                            k2.write(f"{emoji} {line}")
                        st.divider()

                    lumbar_discs = [d for d in reversed(disc_res["discs"]) if d["level"] != "L5/S1"]
                    sacral_discs = [d for d in reversed(disc_res["discs"]) if d["level"] == "L5/S1"]
                    def region_line(ds):
                        return "  \n".join(f"**{d['level']}**: {headline(d)[0]}" for d in ds)

                    st.markdown("#### 🦵 Lumbar discs")
                    if lumbar_discs:
                        st.info(region_line(lumbar_discs))
                        for d in lumbar_discs:
                            disc_card(d)
                    else:
                        st.caption("No lumbar discs were found above the sacrum in this image.")
                    st.markdown("#### 🦴 Sacral disc (L5/S1)")
                    if sacral_discs:
                        st.info(region_line(sacral_discs))
                        for d in sacral_discs:
                            disc_card(d)
                    else:
                        st.caption("The sacral disc (L5/S1) was not found in this image.")
                    if len(disc_res["discs"]) < 3:
                        st.warning("Fewer than 3 discs found: levels are counted from the bottom of the image, "
                                   "so they may be wrong if L5/S1 is not visible.")
                with st.expander("What does this mean?"):
                    st.markdown(
                        "Each disc is found automatically, cropped and graded on its own for four independent "
                        "findings: **Herniation**, **Narrowing (thinning)**, **Bulging** and **Degeneration** "
                        "(Pfirrmann grade 3 or higher). The percentage is the model's score for that finding; an arrow "
                        "means it passed the decision threshold. **Summary** picks one label by priority "
                        "(Herniated, Thinning, Bulging, Degenerated, Normal).\n\n"
                        "Levels are assigned by **counting discs from the bottom of the image** (first = L5/S1), which "
                        "is only right if the slice is upright and L5/S1 is visible. Trained on SPIDER (expert-graded "
                        "gradings, 177 training patients); tested only on 39 other SPIDER patients from the same "
                        "hospitals. Measured on those 39 patients (AUC): Degeneration 0.89, Herniation 0.80, Thinning 0.84, Bulging 0.80. "
                        "Levels were correct for roughly 83-93% of discs.\n\n"
                        "**Herniation is a screening flag, not a diagnosis.** Only about 5% of discs in the data were herniated, "
                        "so the estimate is uncertain. On a held-out half it caught about 3 in 4 herniated discs, but only about "
                        "1 in 5 flagged discs was truly herniated, so expect false alarms. "
                        "**Osteophyte is not assessed on MRI** (no open MRI data labels it). "
                        "Research prototype, not for clinical use.")

        # GRADCAM
        if run_gradcam:
            st.divider()
            section_header("🔥", "GradCAM++ Explainability", "amber")
            xai_model = load_xai_model()
            with st.spinner("Computing GradCAM++..."):
                gcam_fig = plot_gradcam(
                    img_tensor, xai_model,
                    task=gcam_task, class_idx=gcam_class,
                    title="Grade: {}".format(grade_names[gcam_class]),
                )
            st.pyplot(gcam_fig)
            plt.close()

        # UNCERTAINTY
        if run_uncertainty:
            st.divider()
            section_header("📊", "Uncertainty Analysis", "teal")
            xai_model = load_xai_model()
            with st.spinner("Running MC-Dropout..."):
                unc = mc_dropout_uncertainty(
                    xai_model, img_tensor, n_passes=mc_passes)
            unc_fig = plot_uncertainty(unc)
            st.pyplot(unc_fig)
            plt.close()
            avg_unc = unc["std"].mean().item()
            n_unc   = int(unc["uncertain_mask"].sum().item())
            u1, u2  = st.columns(2)
            stat_card(u1, "Avg uncertainty", "{:.4f}".format(avg_unc), "teal")
            stat_card(u2, "Uncertain tasks", "{}/25".format(n_unc), "violet")
            if avg_unc > 0.15:
                st.warning("High uncertainty. Manual review strongly recommended.")
            else:
                st.success("Model confidence acceptable for preliminary screening.")
            with st.expander("What does this mean?"):
                st.markdown(
                    "**Uncertainty Analysis** answers a different question than the "
                    "confidence percentages elsewhere: not \"what did the model "
                    "decide?\" but \"how *stable* is that decision?\" It works by "
                    "running the classification head repeatedly with dropout "
                    "intentionally left active (normally dropout is switched off "
                    "once a model is done training) -- this is called **MC-Dropout**. "
                    "Since dropout randomly disables different neurons each run, the "
                    "model gives a slightly different answer each time.\n\n"
                    "The heatmap shows the **spread** (standard deviation) across "
                    "those runs, per condition x level -- low spread means the model "
                    "keeps landing on the same answer regardless of which neurons "
                    "were dropped (stable); high spread means it's genuinely torn. "
                    "This catches instability that a single confident-looking pass "
                    "wouldn't reveal.\n\n"
                    "**MC-Dropout passes** (the sidebar slider) controls how many of "
                    "those repeated runs happen before computing the spread -- more "
                    "passes give a smoother, more reliable estimate at the cost of "
                    "roughly one extra second of compute per pass on CPU; fewer "
                    "passes are faster but noisier."
                )

        # FHIR
        if export_fhir:
            st.divider()
            section_header("📄", "FHIR DiagnosticReport", "green")
            fhir = to_fhir_report(result, patient_id="P001", study_id="S001")
            fhir_json = json.dumps(fhir, indent=2)
            st.download_button(
                label="Download FHIR Report (JSON)",
                data=fhir_json,
                file_name="lumbar_diagnostic_report.json",
                mime="application/json",
            )
            with st.expander("Preview FHIR report"):
                st.json(fhir)

else:
    st.info("Upload a lumbar MRI image to begin analysis.")
    feature_cards = [
        ("🎯", "Detection", "8 pathology classes across 4 FPN scales.", "indigo"),
        ("🏷️", "Classification", "25 conditions graded Normal/Mild, Moderate, or Severe.", "pink"),
        ("🦴", "Sacral / Disc Morphology", "Normal/Degenerated/Bulging/Herniated/Thinning/Osteophyte for L3-L4 through L5/S1.", "violet"),
    ]
    for col, (icon, title, desc, color) in zip(st.columns(3), feature_cards):
        with col:
            st.markdown(
                '<div class="stat-card" style="background:{bg}; text-align:left; padding:1rem;">'
                '<div style="font-size:1.6rem;">{icon}</div>'
                '<div style="font-size:1.05rem; font-weight:700; margin-top:0.3rem;">{title}</div>'
                '<div style="font-size:0.85rem; font-weight:400; opacity:0.95; margin-top:0.3rem;">{desc}</div>'
                '</div>'.format(bg=SECTION_COLORS[color], icon=icon, title=title, desc=desc),
                unsafe_allow_html=True)