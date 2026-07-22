"""Build Results/RESULTS0714.pptx from TwoRoom / PushT / Reacher evals."""
from pathlib import Path

import cv2
from pptx import Presentation
from pptx.dml.color import RGBColor as RgbColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Results" / "RESULTS0714.pptx"
ASSETS = ROOT / "_ppt_assets"
ASSETS.mkdir(exist_ok=True)
OUT.parent.mkdir(exist_ok=True)

BG = RgbColor(0x0F, 0x17, 0x2A)
ACCENT = RgbColor(0x38, 0xBD, 0xF8)
TEXT = RgbColor(0xF1, 0xF5, 0xF9)
MUTED = RgbColor(0x94, 0xA3, 0xB8)
CARD = RgbColor(0x1E, 0x29, 0x3B)
GREEN = RgbColor(0x34, 0xD3, 0x99)
AMBER = RgbColor(0xFB, 0xBF, 0x24)
RED = RgbColor(0xF8, 0x71, 0x71)


def set_slide_bg(slide, color):
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5)
    )
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    bg.line.fill.background()
    sp_tree = slide.shapes._spTree
    sp = bg._element
    sp_tree.remove(sp)
    sp_tree.insert(2, sp)


def add_text(
    slide,
    left,
    top,
    width,
    height,
    text,
    size=18,
    bold=False,
    color=TEXT,
    align=PP_ALIGN.LEFT,
):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.font.name = "Calibri"
    p.alignment = align
    return box


def add_bullet_block(slide, left, top, width, height, lines, size=16, color=TEXT):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.font.name = "Calibri"
        p.space_after = Pt(6)
    return box


def add_card(slide, left, top, width, height):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shp.fill.solid()
    shp.fill.fore_color.rgb = CARD
    shp.line.fill.background()
    shp.adjustments[0] = 0.08
    return shp


def add_metric_card(slide, left, top, width, height, label, value, value_color=ACCENT):
    add_card(slide, left, top, width, height)
    add_text(
        slide,
        left + Inches(0.15),
        top + Inches(0.2),
        width - Inches(0.3),
        Inches(0.35),
        label,
        size=12,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )
    add_text(
        slide,
        left + Inches(0.15),
        top + Inches(0.55),
        width - Inches(0.3),
        Inches(0.7),
        value,
        size=28,
        bold=True,
        color=value_color,
        align=PP_ALIGN.CENTER,
    )


def rate_color(pct: float, baseline: float):
    if pct >= baseline - 1:
        return GREEN
    if pct >= baseline - 10:
        return AMBER
    return RED


def extract_frame(mp4_path: Path, out_path: Path, frame_idx=5):
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idx = min(frame_idx, max(total - 1, 0))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    h, w = frame.shape[:2]
    if w < 640:
        scale = 640 / w
        frame = cv2.resize(
            frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_NEAREST
        )
    cv2.imwrite(str(out_path), frame)
    return out_path


def hyperlink_shape(shape, path: Path):
    try:
        shape.click_action.hyperlink.address = path.resolve().as_uri()
    except Exception:
        pass


def results_table(slide, headers, data, y0=3.1, xs=None):
    xs = xs or [0.7, 3.5, 8.5, 10.3]
    y = y0
    add_card(slide, Inches(0.55), Inches(y), Inches(12.2), Inches(0.45))
    for i, h in enumerate(headers):
        add_text(
            slide,
            Inches(xs[i]),
            Inches(y + 0.05),
            Inches(2.5),
            Inches(0.35),
            h,
            size=13,
            bold=True,
            color=ACCENT,
        )
    y += 0.55
    for row in data:
        for i, cell in enumerate(row):
            if i == 2:
                if cell.endswith("%"):
                    try:
                        v = float(cell.rstrip("%"))
                    except ValueError:
                        v = 0
                    col = GREEN if v >= 90 else (AMBER if v >= 80 else RED)
                else:
                    col = TEXT
            else:
                col = TEXT
            add_text(
                slide,
                Inches(xs[i]),
                Inches(y),
                Inches(3.0 if i == 1 else 2.2),
                Inches(0.35),
                cell,
                size=13,
                bold=(i == 2),
                color=col,
            )
        y += 0.42
    return y


def demo_slide(prs, blank, title, subtitle, demos, frames, keys):
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, BG)
    add_text(s, Inches(0.5), Inches(0.25), Inches(12), Inches(0.5), title, size=28, bold=True)
    add_text(
        s,
        Inches(0.5),
        Inches(0.75),
        Inches(12),
        Inches(0.35),
        subtitle + "  ·  click image to open MP4",
        size=13,
        color=MUTED,
    )
    n = len(keys)
    gap = 0.3
    usable = 12.3
    w = (usable - gap * (n - 1)) / n
    h = min(4.8, w * 0.65)
    x0 = 0.5
    y0 = 1.3
    for key in keys:
        if key not in frames:
            x0 += w + gap
            continue
        img_path, mp4 = frames[key]
        label = next(t for k, _, t in demos if k == key)
        pic = s.shapes.add_picture(str(img_path), Inches(x0), Inches(y0), width=Inches(w))
        hyperlink_shape(pic, mp4)
        add_text(
            s,
            Inches(x0),
            Inches(y0 + h + 0.15),
            Inches(w),
            Inches(0.4),
            label,
            size=12,
            align=PP_ALIGN.CENTER,
        )
        add_text(
            s,
            Inches(x0),
            Inches(y0 + h + 0.5),
            Inches(w),
            Inches(0.5),
            mp4.name,
            size=10,
            color=MUTED,
            align=PP_ALIGN.CENTER,
        )
        x0 += w + gap


def main():
    demos = [
        # TwoRoom
        ("tr_base_ok", ROOT / "dataset/eval/tworoom.yaml/env_0.mp4", "TwoRoom baseline · env_0 · ok"),
        ("tr_base_fail", ROOT / "dataset/eval/tworoom.yaml/env_1.mp4", "TwoRoom baseline · env_1 · fail"),
        ("tr_ext20_ok", ROOT / "dataset/eval/tworoom_exterior.yaml/size_20/env_0.mp4", "TwoRoom ext×20 · env_0"),
        ("tr_ext30_ok", ROOT / "dataset/eval/tworoom_exterior.yaml/size_30/env_0.mp4", "TwoRoom ext×30 · env_0"),
        ("tr_mov_ok", ROOT / "dataset/eval/tworoom_moving.yaml/size_20/speed_3/env_0.mp4", "TwoRoom moving · env_0"),
        # PushT
        ("pt_base_ok", ROOT / "dataset/eval/pusht.yaml/env_0.mp4", "PushT baseline · env_0 · ok"),
        ("pt_base_fail", ROOT / "dataset/eval/pusht.yaml/env_14.mp4", "PushT baseline · env_14 · fail"),
        ("pt_ext5_ok", ROOT / "dataset/eval/pusht_exterior.yaml/size_5/env_0.mp4", "PushT ext×5 · env_0"),
        ("pt_ext20_ok", ROOT / "dataset/eval/pusht_exterior.yaml/size_20/env_0.mp4", "PushT ext×20 · env_0"),
        ("pt_ext20_fail", ROOT / "dataset/eval/pusht_exterior.yaml/size_20/env_11.mp4", "PushT ext×20 · env_11 · fail"),
        ("pt_ext30_ok", ROOT / "dataset/eval/pusht_exterior.yaml/size_30/env_0.mp4", "PushT ext×30 · env_0"),
        ("pt_ext30_fail", ROOT / "dataset/eval/pusht_exterior.yaml/size_30/env_11.mp4", "PushT ext×30 · env_11 · fail"),
        # Reacher
        ("rc_base_ok", ROOT / "dataset/eval/reacher.yaml/env_0.mp4", "Reacher baseline · env_0 · ok"),
        ("rc_base_fail", ROOT / "dataset/eval/reacher.yaml/env_4.mp4", "Reacher baseline · env_4 · fail"),
        ("rc_ext5_ok", ROOT / "dataset/eval/reacher_exterior.yaml/size_5/env_0.mp4", "Reacher ext×5 · env_0"),
        ("rc_ext5_fail", ROOT / "dataset/eval/reacher_exterior.yaml/size_5/env_3.mp4", "Reacher ext×5 · env_3 · fail"),
        ("rc_ext20_ok", ROOT / "dataset/eval/reacher_exterior.yaml/size_20/env_0.mp4", "Reacher ext×20 · env_0"),
        ("rc_ext20_fail", ROOT / "dataset/eval/reacher_exterior.yaml/size_20/env_6.mp4", "Reacher ext×20 · env_6 · fail"),
        ("rc_ext30_ok", ROOT / "dataset/eval/reacher_exterior.yaml/size_30/env_0.mp4", "Reacher ext×30 · env_0"),
        ("rc_ext30_fail", ROOT / "dataset/eval/reacher_exterior.yaml/size_30/env_3.mp4", "Reacher ext×30 · env_3 · fail"),
    ]

    frames = {}
    for key, path, _ in demos:
        out = ASSETS / f"{key}.png"
        if path.exists():
            f = extract_frame(path, out)
            if f:
                frames[key] = (f, path)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # 1. Title
    # ------------------------------------------------------------------
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide, BG)
    add_text(
        slide,
        Inches(0.8),
        Inches(1.8),
        Inches(11.5),
        Inches(1),
        "LeWM Evaluation Results",
        size=40,
        bold=True,
    )
    add_text(
        slide,
        Inches(0.8),
        Inches(2.7),
        Inches(11.5),
        Inches(0.8),
        "TwoRoom · PushT · Reacher  —  latent WM + CEM · visual OOD distractors",
        size=20,
        color=MUTED,
    )
    add_text(
        slide,
        Inches(0.8),
        Inches(3.6),
        Inches(11.5),
        Inches(0.5),
        "Exterior = static blue square in a corner (visual-only, no physics)",
        size=16,
        color=MUTED,
    )
    add_text(
        slide,
        Inches(0.8),
        Inches(5.5),
        Inches(11.5),
        Inches(0.5),
        "July 2026  ·  seed 42  ·  RTX 3050 Laptop  ·  CUDA  ·  50 episodes / condition",
        size=16,
        color=ACCENT,
    )

    # ------------------------------------------------------------------
    # 2. Machine
    # ------------------------------------------------------------------
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide, BG)
    add_text(slide, Inches(0.7), Inches(0.35), Inches(12), Inches(0.6), "Compute setup", size=32, bold=True)
    rows = [
        ("Laptop", "HP OMEN Gaming Laptop 16t-k000"),
        ("OS", "Windows 11 Home 64-bit (10.0.26200)"),
        ("CPU", "Intel Core i5-12500H · 12 cores / 16 threads"),
        ("RAM", "~16 GB"),
        ("GPU (eval)", "NVIDIA GeForce RTX 3050 Laptop · ~4.3 GB VRAM"),
        ("Python / Torch", "3.11.4  ·  PyTorch 2.9.1+cu128 (CUDA 12.8)"),
        ("STABLEWM_HOME", "le-wm/dataset"),
        ("Renderer", "PushT/TwoRoom: pygame · Reacher: MuJoCo GLFW"),
    ]
    y = 1.15
    for label, val in rows:
        add_card(slide, Inches(0.7), Inches(y), Inches(11.9), Inches(0.55))
        add_text(
            slide,
            Inches(0.95),
            Inches(y + 0.1),
            Inches(2.8),
            Inches(0.4),
            label,
            size=14,
            bold=True,
            color=ACCENT,
        )
        add_text(slide, Inches(3.8), Inches(y + 0.1), Inches(8.5), Inches(0.4), val, size=14)
        y += 0.7

    # ------------------------------------------------------------------
    # 3. Cross-env comparison
    # ------------------------------------------------------------------
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide, BG)
    add_text(
        slide,
        Inches(0.7),
        Inches(0.35),
        Inches(12),
        Inches(0.6),
        "Cross-environment comparison",
        size=32,
        bold=True,
    )
    add_text(
        slide,
        Inches(0.7),
        Inches(0.95),
        Inches(12),
        Inches(0.4),
        "Success rate (%) under exterior distractor size sweep  ·  baseline → ×5 → ×20 → ×30",
        size=14,
        color=MUTED,
    )

    # Three columns of metric cards
    envs = [
        ("TwoRoom", [("Base", "86%", GREEN), ("×5", "86%", GREEN), ("×20", "86%", GREEN), ("×30", "84%", AMBER)]),
        ("PushT", [("Base", "96%", GREEN), ("×5", "98%", GREEN), ("×20", "90%", AMBER), ("×30", "84%", AMBER)]),
        ("Reacher", [("Base", "82%", GREEN), ("×5", "78%", AMBER), ("×20", "72%", AMBER), ("×30", "56%", RED)]),
    ]
    x_env = 0.55
    for env_name, metrics in envs:
        add_card(slide, Inches(x_env), Inches(1.5), Inches(4.0), Inches(5.3))
        add_text(
            slide,
            Inches(x_env + 0.2),
            Inches(1.7),
            Inches(3.6),
            Inches(0.45),
            env_name,
            size=22,
            bold=True,
            color=ACCENT,
            align=PP_ALIGN.CENTER,
        )
        yy = 2.4
        for label, val, col in metrics:
            add_metric_card(
                slide,
                Inches(x_env + 0.35),
                Inches(yy),
                Inches(3.3),
                Inches(0.95),
                label,
                val,
                col,
            )
            yy += 1.05
        x_env += 4.2

    # ------------------------------------------------------------------
    # 4. Shared protocol
    # ------------------------------------------------------------------
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide, BG)
    add_text(slide, Inches(0.7), Inches(0.35), Inches(12), Inches(0.6), "Shared protocol", size=32, bold=True)
    left_items = [
        "•  World model: LeWM (ViT-Tiny encoder, patch 14, 224²)",
        "•  Predictor: 6 layers · 16 heads · dim 192",
        "•  Policy: WorldModelPolicy + CEM planner",
        "•  CEM: 300 samples · 30 steps · topk 30 · CUDA",
        "•  Plan: horizon / RH / block = 5 / 5 / 5",
    ]
    right_items = [
        "•  Eval: 50 episodes · budget 50 · goal offset 25 · seed 42",
        "•  Distractor: blue square [40,120,255], corner = top-left",
        "•  Visual-only (no collision / no obs-dim change)",
        "•  Goals / starts from expert HDF5 trajectories",
        "•  Videos: agent · dataset · goal · latent panels",
    ]
    add_card(slide, Inches(0.7), Inches(1.3), Inches(5.7), Inches(4.8))
    add_text(slide, Inches(0.95), Inches(1.5), Inches(5.2), Inches(0.4), "Model / planner", size=18, bold=True, color=ACCENT)
    add_bullet_block(slide, Inches(0.95), Inches(2.1), Inches(5.2), Inches(3.7), left_items, size=15)
    add_card(slide, Inches(6.8), Inches(1.3), Inches(5.8), Inches(4.8))
    add_text(slide, Inches(7.05), Inches(1.5), Inches(5.3), Inches(0.4), "Eval / OOD", size=18, bold=True, color=ACCENT)
    add_bullet_block(slide, Inches(7.05), Inches(2.1), Inches(5.3), Inches(3.7), right_items, size=15)

    # ==================================================================
    # PushT section
    # ==================================================================
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide, BG)
    add_text(slide, Inches(0.7), Inches(0.35), Inches(12), Inches(0.6), "PushT · results overview", size=32, bold=True)
    add_text(
        slide,
        Inches(0.7),
        Inches(0.95),
        Inches(12),
        Inches(0.35),
        "Checkpoint: dataset/checkpoints/pushT/  ·  Dataset: pusht_expert_train.h5  ·  Env: swm/PushT-v1 → local/PushTExterior-v1",
        size=13,
        color=MUTED,
    )
    metrics = [
        ("Baseline", "96%", GREEN),
        ("Exterior×5", "98%", GREEN),
        ("Exterior×20", "90%", AMBER),
        ("Exterior×30", "84%", AMBER),
    ]
    x = 1.3
    for label, val, col in metrics:
        add_metric_card(slide, Inches(x), Inches(1.5), Inches(2.5), Inches(1.4), label, val, col)
        x += 2.7

    results_table(
        slide,
        ["Condition", "Distractor", "Success", "Time"],
        [
            ("Baseline", "—", "96%", "~222 s"),
            ("Exterior size 5", "static blue square r=5", "98%", "~205 s"),
            ("Exterior size 20", "static blue square r=20", "90%", "~205 s"),
            ("Exterior size 30", "static blue square r=30", "84%", "~219 s"),
        ],
        y0=3.3,
    )
    add_text(
        slide,
        Inches(0.7),
        Inches(6.7),
        Inches(12),
        Inches(0.4),
        "Mild degradation with larger distractors (−6 pp at ×20, −12 pp at ×30). Size 5 is within noise of baseline.",
        size=13,
        color=MUTED,
    )

    demo_slide(
        prs,
        blank,
        "PushT · Baseline (96%)",
        "env_0 success · env_14 fail  |  panels: agent · dataset · goal · latent",
        demos,
        frames,
        ["pt_base_ok", "pt_base_fail"],
    )
    demo_slide(
        prs,
        blank,
        "PushT · Exterior size 20 (90%)",
        "Static blue square in top-left corner (visual OOD)",
        demos,
        frames,
        ["pt_ext20_ok", "pt_ext20_fail"],
    )
    demo_slide(
        prs,
        blank,
        "PushT · Exterior size 30 (84%)",
        "Largest static distractor; clearer success dip",
        demos,
        frames,
        ["pt_ext30_ok", "pt_ext30_fail"],
    )

    # ==================================================================
    # Reacher section
    # ==================================================================
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide, BG)
    add_text(slide, Inches(0.7), Inches(0.35), Inches(12), Inches(0.6), "Reacher · results overview", size=32, bold=True)
    add_text(
        slide,
        Inches(0.7),
        Inches(0.95),
        Inches(12),
        Inches(0.35),
        "Checkpoint: dataset/checkpoints/reacher/  ·  Dataset: reacher.h5  ·  Env: swm/ReacherDMControl-v0 → local/ReacherExterior-v1",
        size=13,
        color=MUTED,
    )
    metrics = [
        ("Baseline", "82%", GREEN),
        ("Exterior×5", "78%", AMBER),
        ("Exterior×20", "72%", AMBER),
        ("Exterior×30", "56%", RED),
    ]
    x = 1.3
    for label, val, col in metrics:
        add_metric_card(slide, Inches(x), Inches(1.5), Inches(2.5), Inches(1.4), label, val, col)
        x += 2.7

    results_table(
        slide,
        ["Condition", "Distractor", "Success", "Time"],
        [
            ("Baseline", "—", "82%", "~284 s"),
            ("Exterior size 5", "static blue square r=5", "78%", "~286 s"),
            ("Exterior size 20", "static blue square r=20", "72%", "~282 s"),
            ("Exterior size 30", "static blue square r=30", "56%", "~282 s"),
        ],
        y0=3.3,
    )
    add_text(
        slide,
        Inches(0.7),
        Inches(6.7),
        Inches(12),
        Inches(0.4),
        "Steep degradation (−4 / −10 / −26 pp). Dark low-contrast scene makes a bright square a much larger input-distribution shift.",
        size=13,
        color=MUTED,
    )

    demo_slide(
        prs,
        blank,
        "Reacher · Baseline (82%)",
        "env_0 success · env_4 fail  |  panels: agent · dataset · goal · latent",
        demos,
        frames,
        ["rc_base_ok", "rc_base_fail"],
    )
    demo_slide(
        prs,
        blank,
        "Reacher · Exterior size 20 (72%)",
        "Static blue square in top-left corner (visual OOD)",
        demos,
        frames,
        ["rc_ext20_ok", "rc_ext20_fail"],
    )
    demo_slide(
        prs,
        blank,
        "Reacher · Exterior size 30 (56%)",
        "Largest distractor; sharp drop vs baseline",
        demos,
        frames,
        ["rc_ext30_ok", "rc_ext30_fail"],
    )

    # ==================================================================
    # TwoRoom (kept for completeness of RESULTS0714)
    # ==================================================================
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide, BG)
    add_text(slide, Inches(0.7), Inches(0.35), Inches(12), Inches(0.6), "TwoRoom · results overview", size=32, bold=True)
    add_text(
        slide,
        Inches(0.7),
        Inches(0.95),
        Inches(12),
        Inches(0.35),
        "Checkpoint: dataset/checkpoints/tworoom/  ·  Dataset: tworoom.h5",
        size=13,
        color=MUTED,
    )
    metrics = [
        ("Baseline", "86%", GREEN),
        ("Exterior×5", "86%", GREEN),
        ("Exterior×20", "86%", GREEN),
        ("Exterior×30", "84%", AMBER),
        ("Moving 20@3", "86%", GREEN),
    ]
    x = 0.55
    for label, val, col in metrics:
        add_metric_card(slide, Inches(x), Inches(1.5), Inches(2.35), Inches(1.4), label, val, col)
        x += 2.5

    results_table(
        slide,
        ["Condition", "Distractor", "Success", "Time"],
        [
            ("Baseline", "—", "86%", "~186–192 s"),
            ("Exterior size 5", "static blue square r=5", "86%", "~188 s"),
            ("Exterior size 20", "static blue square r=20", "86%", "~192 s"),
            ("Exterior size 30", "static blue square r=30", "84%", "~190 s"),
            ("Moving size 20, speed 3", "sliding blue square", "86%", "~187 s"),
        ],
        y0=3.3,
    )

    demo_slide(
        prs,
        blank,
        "TwoRoom · Baseline & exterior×20",
        "Visual OOD barely hurts success on TwoRoom",
        demos,
        frames,
        ["tr_base_ok", "tr_base_fail", "tr_ext20_ok"],
    )

    # ------------------------------------------------------------------
    # Takeaways
    # ------------------------------------------------------------------
    slide = prs.slides.add_slide(blank)
    set_slide_bg(slide, BG)
    add_text(slide, Inches(0.7), Inches(0.35), Inches(12), Inches(0.6), "Takeaways", size=32, bold=True)
    takeaways = [
        "TwoRoom is nearly invariant to visual OOD (86% → 84% only at r=30; moving also 86%).",
        "PushT degrades mildly with size (96% → 98/90/84) — larger squares start to matter.",
        "Reacher is most fragile (82% → 78/72/56): dark scene + bright distractor is a big pixel shift.",
        "Same LeWM + CEM protocol across all three; only the rendered pixels change under exterior OOD.",
        "Full logs & videos: dataset/eval/{pusht,reacher,tworoom}*/  ·  Results/RESULTS0714.pptx",
    ]
    y = 1.3
    for t in takeaways:
        add_card(slide, Inches(0.7), Inches(y), Inches(11.9), Inches(0.9))
        add_text(
            slide,
            Inches(1.0),
            Inches(y + 0.22),
            Inches(11.3),
            Inches(0.55),
            "▸  " + t,
            size=15,
        )
        y += 1.05

    prs.save(str(OUT))
    # Also mirror to repo root for convenience
    root_out = ROOT / "RESULTS0714.pptx"
    prs.save(str(root_out))
    print("Wrote", OUT)
    print("Wrote", root_out)
    print("Frames:", sorted(frames.keys()))


if __name__ == "__main__":
    main()
