"""
scripts/build_presentation.py
Generates the comprehensive 12-slide CSE471 Course Project Presentation:
12412593_FireGuard_PPT.pptx
Format:
- 16:9 Widescreen (13.333 x 7.5 inches)
- Times New Roman font throughout
- Command-center dark theme (#0B0F19, #111827, #E87532, #38BDF8)
- High-resolution embedded figures, architecture diagrams, benchmark comparisons, and UI screenshots
"""

import os
import sys
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = WORKSPACE_DIR / "submission_assets"
DOCX_IMG_DIR = ASSETS_DIR / "docx_images"

# Colors
COLOR_BG = RGBColor(11, 15, 25)         # #0B0F19
COLOR_CARD = RGBColor(17, 24, 39)       # #111827
COLOR_BORDER = RGBColor(31, 41, 55)     # #1F2937
COLOR_ORANGE = RGBColor(232, 117, 50)   # #E87532 Primary Accent
COLOR_CYAN = RGBColor(56, 189, 248)     # #38BDF8 Secondary Accent
COLOR_WHITE = RGBColor(249, 250, 251)   # #F9FAFB Text Header
COLOR_TEXT = RGBColor(229, 231, 235)    # #E5E7EB Text Body
COLOR_MUTED = RGBColor(156, 163, 175)   # #9CA3AF Subtitle
COLOR_GREEN = RGBColor(16, 185, 129)    # #10B981 Safe/Ready
COLOR_RED = RGBColor(239, 68, 68)       # #EF4444 Hazard

FONT_NAME = "Times New Roman"

def create_base_slide(prs, title_text, category_text="CSE471 • COMPUTER VISION & DEEP LEARNING"):
    slide_layout = prs.slide_layouts[6] # Blank
    slide = prs.slides.add_slide(slide_layout)

    # Set background color
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = COLOR_BG

    # Header container
    header_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.9))
    tf = header_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p_cat = tf.paragraphs[0]
    p_cat.text = category_text.upper()
    p_cat.font.name = FONT_NAME
    p_cat.font.size = Pt(10)
    p_cat.font.bold = True
    p_cat.font.color.rgb = COLOR_ORANGE
    p_cat.space_after = Pt(2)

    p_title = tf.add_paragraph()
    p_title.text = title_text
    p_title.font.name = FONT_NAME
    p_title.font.size = Pt(22)
    p_title.font.bold = True
    p_title.font.color.rgb = COLOR_WHITE

    # Top accent line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.35), Inches(11.73), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = COLOR_BORDER
    line.line.color.rgb = COLOR_BORDER

    # Footer
    footer_box = slide.shapes.add_textbox(Inches(0.8), Inches(7.05), Inches(11.7), Inches(0.35))
    tff = footer_box.text_frame
    tff.margin_left = tff.margin_top = tff.margin_right = tff.margin_bottom = 0
    pf = tff.paragraphs[0]
    pf.text = "FireGuard: Real-Time Fire & Smoke Detection System • Lovely Professional University • Roll No: 12412593 & 12400938"
    pf.font.name = FONT_NAME
    pf.font.size = Pt(9)
    pf.font.color.rgb = COLOR_MUTED

    return slide

def add_card(slide, left, top, width, height, bg_color=COLOR_CARD, border_color=COLOR_BORDER):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = bg_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1)
    return shape

def add_bullet(tf, bold_prefix, text_content, font_size=12.5, space_after=8, bullet_color=COLOR_ORANGE):
    p = tf.add_paragraph()
    p.space_after = Pt(space_after)
    p.font.size = Pt(font_size)
    p.font.name = FONT_NAME

    run_bullet = p.add_run()
    run_bullet.text = "• "
    run_bullet.font.bold = True
    run_bullet.font.color.rgb = bullet_color

    if bold_prefix:
        run_bold = p.add_run()
        run_bold.text = bold_prefix + " "
        run_bold.font.bold = True
        run_bold.font.color.rgb = COLOR_WHITE

    run_text = p.add_run()
    run_text.text = text_content
    run_text.font.color.rgb = COLOR_TEXT

def build_presentation(output_path: str):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    logo_path = WORKSPACE_DIR / "assets" / "lpu_logo.png"

    # =========================================================
    # SLIDE 1: Title Slide
    # =========================================================
    slide1 = prs.slides.add_slide(prs.slide_layouts[6])
    slide1.background.fill.solid()
    slide1.background.fill.fore_color.rgb = COLOR_BG

    # University Logo
    if logo_path.exists():
        slide1.shapes.add_picture(str(logo_path), Inches(0.8), Inches(0.8), Inches(1.8), Inches(1.8))

    # University Title text
    tb_univ = slide1.shapes.add_textbox(Inches(2.8), Inches(0.85), Inches(9.5), Inches(1.2))
    tf_u = tb_univ.text_frame
    tf_u.word_wrap = True
    p1 = tf_u.paragraphs[0]
    p1.text = "LOVELY PROFESSIONAL UNIVERSITY"
    p1.font.name = FONT_NAME
    p1.font.size = Pt(17)
    p1.font.bold = True
    p1.font.color.rgb = COLOR_WHITE
    p2 = tf_u.add_paragraph()
    p2.text = "School of Computer Science & Engineering • Department of Artificial Intelligence"
    p2.font.name = FONT_NAME
    p2.font.size = Pt(11)
    p2.font.color.rgb = COLOR_MUTED

    # Hero Banner Box
    add_card(slide1, Inches(0.8), Inches(2.3), Inches(11.73), Inches(2.5), bg_color=COLOR_CARD, border_color=COLOR_ORANGE)
    tb_hero = slide1.shapes.add_textbox(Inches(1.1), Inches(2.45), Inches(11.1), Inches(2.2))
    tf_h = tb_hero.text_frame
    tf_h.word_wrap = True

    p_badge = tf_h.paragraphs[0]
    p_badge.text = "COURSE PROJECT SUBMISSION • CSE471 (COMPUTER VISION & DEEP LEARNING)"
    p_badge.font.name = FONT_NAME
    p_badge.font.size = Pt(11)
    p_badge.font.bold = True
    p_badge.font.color.rgb = COLOR_CYAN
    p_badge.space_after = Pt(6)

    p_main = tf_h.add_paragraph()
    p_main.text = "FireGuard: Real-Time Computer Vision-Based Fire and Smoke Detection System Using YOLOv8"
    p_main.font.name = FONT_NAME
    p_main.font.size = Pt(24)
    p_main.font.bold = True
    p_main.font.color.rgb = COLOR_WHITE
    p_main.space_after = Pt(8)

    p_sub = tf_h.add_paragraph()
    p_sub.text = "Single-Stage Spatial Object Detection, Containment-Ratio NMS Suppression, and Hardware-Accelerated Monitoring"
    p_sub.font.name = FONT_NAME
    p_sub.font.size = Pt(12)
    p_sub.font.color.rgb = COLOR_ORANGE

    # Meta Cards Row
    add_card(slide1, Inches(0.8), Inches(5.1), Inches(3.6), Inches(1.8))
    tb_m1 = slide1.shapes.add_textbox(Inches(1.0), Inches(5.2), Inches(3.2), Inches(1.6))
    tf_m1 = tb_m1.text_frame
    p_m1_t = tf_m1.paragraphs[0]
    p_m1_t.text = "STUDENT AUTHORS"
    p_m1_t.font.name = FONT_NAME
    p_m1_t.font.size = Pt(10)
    p_m1_t.font.bold = True
    p_m1_t.font.color.rgb = COLOR_ORANGE
    p_m1_c = tf_m1.add_paragraph()
    p_m1_c.text = "Apoorv Suryawanshi (12412593, Roll 21)\nKumar Harsh (12400938, Roll 1)\nSection: K2P24RK"
    p_m1_c.font.name = FONT_NAME
    p_m1_c.font.size = Pt(11)
    p_m1_c.font.color.rgb = COLOR_WHITE

    add_card(slide1, Inches(4.85), Inches(5.1), Inches(3.6), Inches(1.8))
    tb_m2 = slide1.shapes.add_textbox(Inches(5.05), Inches(5.2), Inches(3.2), Inches(1.6))
    tf_m2 = tb_m2.text_frame
    p_m2_t = tf_m2.paragraphs[0]
    p_m2_t.text = "SUPERVISED BY"
    p_m2_t.font.name = FONT_NAME
    p_m2_t.font.size = Pt(10)
    p_m2_t.font.bold = True
    p_m2_t.font.color.rgb = COLOR_ORANGE
    p_m2_c = tf_m2.add_paragraph()
    p_m2_c.text = "Dr. Subhankar Mandal\nProfessor\nSchool of Computer Science & Engg."
    p_m2_c.font.name = FONT_NAME
    p_m2_c.font.size = Pt(11)
    p_m2_c.font.color.rgb = COLOR_WHITE

    add_card(slide1, Inches(8.9), Inches(5.1), Inches(3.63), Inches(1.8))
    tb_m3 = slide1.shapes.add_textbox(Inches(9.1), Inches(5.2), Inches(3.2), Inches(1.6))
    tf_m3 = tb_m3.text_frame
    p_m3_t = tf_m3.paragraphs[0]
    p_m3_t.text = "PROJECT METADATA"
    p_m3_t.font.name = FONT_NAME
    p_m3_t.font.size = Pt(10)
    p_m3_t.font.bold = True
    p_m3_t.font.color.rgb = COLOR_ORANGE
    p_m3_c = tf_m3.add_paragraph()
    p_m3_c.text = "Group Project (50% - 50%)\nSubmission Date: Nov 20, 2026\nStatus: Fully Deployed & Verified"
    p_m3_c.font.name = FONT_NAME
    p_m3_c.font.size = Pt(11)
    p_m3_c.font.color.rgb = COLOR_WHITE

    # =========================================================
    # SLIDE 2: Problem Statement & Motivation
    # =========================================================
    slide2 = create_base_slide(prs, "Problem Statement & Real-World Motivation")

    # Left Column: Critical Limitations
    add_card(slide2, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2))
    tb_p1 = slide2.shapes.add_textbox(Inches(1.0), Inches(1.75), Inches(5.3), Inches(4.8))
    tf_p1 = tb_p1.text_frame
    tf_p1.word_wrap = True
    p = tf_p1.paragraphs[0]
    p.text = "LIMITATIONS OF CONVENTIONAL SENSORS"
    p.font.name = FONT_NAME
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = COLOR_RED
    p.space_after = Pt(10)
    add_bullet(tf_p1, "Physical Transport Delays:", "Ionization and optical particle detectors require combustion particles to physically reach the sensor ceiling, causing fatal response delays.")
    add_bullet(tf_p1, "Failure in Open Spaces:", "High-ceiling warehouses, tunnels, chemical storage yards, and outdoor canopies cause rapid smoke dissipation before detection.")
    add_bullet(tf_p1, "Zero Spatial Intelligence:", "Conventional alarms trigger a binary siren with zero information regarding flame location, scale, or propagation direction.")
    add_bullet(tf_p1, "Maintenance Overheads:", "Sensor degradation from dust, humidity, and toxic atmospheric particles requires frequent physical recalibration.")

    # Right Column: Computer Vision Solution & Challenges
    add_card(slide2, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.2))
    tb_p2 = slide2.shapes.add_textbox(Inches(7.0), Inches(1.75), Inches(5.3), Inches(4.8))
    tf_p2 = tb_p2.text_frame
    tf_p2.word_wrap = True
    p = tf_p2.paragraphs[0]
    p.text = "COMPUTER VISION CHALLENGES & SOLUTION"
    p.font.name = FONT_NAME
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = COLOR_CYAN
    p.space_after = Pt(10)
    add_bullet(tf_p2, "Line-of-Sight Advantage:", "Optical cameras detect visual radiation and volumetric smoke clouds immediately at ignition across vast surveillance fields.", bullet_color=COLOR_CYAN)
    add_bullet(tf_p2, "Dynamic Non-Rigid Geometry:", "Fire flames exhibit chaotic spatial boundaries, continuous color variations, and rapid temporal flickering.", bullet_color=COLOR_CYAN)
    add_bullet(tf_p2, "Semi-Transparent Smoke Plumes:", "Smoke presents diffuse boundary gradients visually mimicking atmospheric fog, industrial steam, or dust.", bullet_color=COLOR_CYAN)
    add_bullet(tf_p2, "Severe Environmental Distractors:", "Sunlight glares, headlights, and red/yellow moving objects trigger false alarms in naive vision models.", bullet_color=COLOR_CYAN)

    # =========================================================
    # SLIDE 3: Literature Review & Taxonomy
    # =========================================================
    slide3 = create_base_slide(prs, "Literature Review & State-of-the-Art Taxonomy")

    # Top summary card
    add_card(slide3, Inches(0.8), Inches(1.55), Inches(11.73), Inches(1.0))
    tb_l_top = slide3.shapes.add_textbox(Inches(1.0), Inches(1.62), Inches(11.3), Inches(0.85))
    tf_lt = tb_l_top.text_frame
    tf_lt.word_wrap = True
    p = tf_lt.paragraphs[0]
    p.text = "RESEARCH PROGRESSION: HAND-CRAFTED RULES → TWO-STAGE CNN → REAL-TIME YOLO"
    p.font.name = FONT_NAME
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = COLOR_ORANGE
    p_b = tf_lt.add_paragraph()
    p_b.text = "Early work relied on static RGB/YCbCr color rules that failed on sunlight reflections. Two-stage detectors (Faster R-CNN) achieved high accuracy but suffered from heavy 150-300ms latency. FireGuard deploys an anchor-free single-stage YOLOv8n detector with containment suppression."
    p_b.font.name = FONT_NAME
    p_b.font.size = Pt(10)
    p_b.font.color.rgb = COLOR_TEXT

    # Comparison Table
    table_shape = slide3.shapes.add_table(6, 5, Inches(0.8), Inches(2.75), Inches(11.73), Inches(4.0))
    table = table_shape.table
    table.columns[0].width = Inches(2.5)
    table.columns[1].width = Inches(2.4)
    table.columns[2].width = Inches(1.4)
    table.columns[3].width = Inches(2.7)
    table.columns[4].width = Inches(2.73)

    lit_headers = ["Study & Reference", "Architecture / Method", "Target Classes", "Key Advantage", "Observed Limitation"]
    for c_idx, h_text in enumerate(lit_headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(30, 58, 138)
        cell.text = h_text
        p = cell.text_frame.paragraphs[0]
        p.font.name = FONT_NAME
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = COLOR_WHITE

    lit_rows = [
        ("de Sousa et al. (2021) [1]", "YOLOv3 / YOLOv4", "Fire, Smoke", "Large benchmark (21k images) with negatives", "High parameters (>60M), high edge latency"),
        ("Frizzi et al. (2016) [2]", "Custom 9-layer CNN", "Fire, Smoke", "Learned feature hierarchy over heuristics", "Whole-image classification; no bounding boxes"),
        ("Muhammad et al. (2018) [3]", "Fine-tuned SqueezeNet", "Fire only", "Lightweight embedded memory footprint", "Omits smoke; high false alarms on sun glares"),
        ("Redmon et al. (2016) [5]", "Single-Stage YOLOv1", "General Objects", "Pioneered unified spatial regression", "Anchor/grid limits on small flame kernels"),
        ("FireGuard (This Work, 2026)", "YOLOv8n + Containment NMS", "Fire, Smoke", "Sub-40ms edge latency (3.01M params), 60.1% mAP50", "Requires GPU transfer learning stage")
    ]
    for r_idx, r_data in enumerate(lit_rows, start=1):
        for c_idx, val in enumerate(r_data):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(17, 24, 39) if r_idx % 2 == 1 else RGBColor(26, 34, 53)
            cell.text = val
            p = cell.text_frame.paragraphs[0]
            p.font.name = FONT_NAME
            p.font.size = Pt(9.5)
            p.font.color.rgb = COLOR_ORANGE if r_idx == 5 and c_idx == 0 else COLOR_TEXT
            if r_idx == 5:
                p.font.bold = True

    # =========================================================
    # SLIDE 4: D-Fire Benchmark Dataset Analysis
    # =========================================================
    slide4 = create_base_slide(prs, "Benchmark Dataset: Curation, Splits & Imbalance")

    # Left: Key Statistics
    add_card(slide4, Inches(0.8), Inches(1.6), Inches(4.5), Inches(5.2))
    tb_d = slide4.shapes.add_textbox(Inches(1.0), Inches(1.75), Inches(4.1), Inches(4.8))
    tf_d = tb_d.text_frame
    tf_d.word_wrap = True
    p = tf_d.paragraphs[0]
    p.text = "D-FIRE BENCHMARK BREAKDOWN"
    p.font.name = FONT_NAME
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = COLOR_ORANGE
    p.space_after = Pt(8)
    add_bullet(tf_d, "Total Dataset Size:", "21,527 verified images with 26,557 bounding-box annotations.")
    add_bullet(tf_d, "Training Split:", "14,122 images (65.6%) for neural weight convergence.")
    add_bullet(tf_d, "Validation Split:", "3,099 images (14.4%) for hyperparameter tuning.")
    add_bullet(tf_d, "Holdout Test Split:", "4,306 images (20.0%) for unseen generalization assessment.")
    add_bullet(tf_d, "Negative Distractors:", "9,838 clean background images (45.7%) to regularize false alarms.")
    add_bullet(tf_d, "Zero Data Leakage:", "Verified 0 missing labels, 0 corrupted files, 0 invalid coordinates.")

    # Right: Embedded Figure 1
    ds_img_p = ASSETS_DIR / "dataset_overview.png"
    if ds_img_p.exists():
        slide4.shapes.add_picture(str(ds_img_p), Inches(5.5), Inches(1.6), Inches(7.0), Inches(5.2))

    # =========================================================
    # SLIDE 5: Preprocessing & Feature Engineering
    # =========================================================
    slide5 = create_base_slide(prs, "Input Preprocessing & Feature Extraction Pipeline")

    # Top bullets
    add_card(slide5, Inches(0.8), Inches(1.55), Inches(11.73), Inches(1.8))
    tb_pre = slide5.shapes.add_textbox(Inches(1.0), Inches(1.65), Inches(11.3), Inches(1.6))
    tf_pre = tb_pre.text_frame
    tf_pre.word_wrap = True
    p = tf_pre.paragraphs[0]
    p.text = "MULTI-STAGE PREPROCESSING & GEOMETRIC NORMALIZATION"
    p.font.name = FONT_NAME
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = COLOR_ORANGE
    p.space_after = Pt(4)
    add_bullet(tf_pre, "Color Space Standardization:", "Strips 4-channel alpha transparency from PNG/screen captures, ensuring 3-channel RGB to prevent BGR channel inversion.", space_after=3)
    add_bullet(tf_pre, "Aspect-Preserving Letterbox:", "Bilinear interpolation scales arbitrary resolutions to 640x640 with symmetric grey-value padding (114, 114, 114), eliminating geometric distortion.", space_after=3)
    add_bullet(tf_pre, "Structural Feature Signatures:", "Canny edge detection highlights gradient boundaries of flame kernels; RGB/HSV histograms capture distinct spectral chromaticity.", space_after=2)

    # Bottom Figure
    pre_img_p = ASSETS_DIR / "preprocessing_features.png"
    if pre_img_p.exists():
        slide5.shapes.add_picture(str(pre_img_p), Inches(0.8), Inches(3.55), Inches(11.73), Inches(3.25))

    # =========================================================
    # SLIDE 6: System Architecture & YOLOv8n Pipeline
    # =========================================================
    slide6 = create_base_slide(prs, "Deep Learning Architecture & Neural Pipeline")

    # Architecture diagram on top
    arch_img_p = ASSETS_DIR / "architecture_diagram.png"
    if arch_img_p.exists():
        slide6.shapes.add_picture(str(arch_img_p), Inches(0.8), Inches(1.55), Inches(11.73), Inches(3.3))

    # Bottom 3 Architecture Pillars
    col_w = Inches(3.75)
    gap = Inches(0.24)

    # Pillar 1
    add_card(slide6, Inches(0.8), Inches(5.05), col_w, Inches(1.8))
    tb1 = slide6.shapes.add_textbox(Inches(0.95), Inches(5.15), col_w - Inches(0.3), Inches(1.6))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "1. BACKBONE: CSPDarknet53"
    p.font.name = FONT_NAME
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = COLOR_CYAN
    add_bullet(tf1, "Multi-Scale Hierarchy:", "P3 (80x80) for fine flame sparks, P4 (40x40) for medium hazards, P5 (20x20) for large smoke plumes.", font_size=10, space_after=2)
    add_bullet(tf1, "C2f Modules:", "Cross-stage connections enhance gradient flow while cutting computational overhead.", font_size=10, space_after=2)

    # Pillar 2
    add_card(slide6, Inches(0.8) + col_w + gap, Inches(5.05), col_w, Inches(1.8))
    tb2 = slide6.shapes.add_textbox(Inches(0.95) + col_w + gap, Inches(5.15), col_w - Inches(0.3), Inches(1.6))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "2. NECK: PANet Aggregation"
    p.font.name = FONT_NAME
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = COLOR_ORANGE
    add_bullet(tf2, "Bi-Directional Fusion:", "Top-down context merges with bottom-up spatial coordinates across pyramid levels.", font_size=10, space_after=2)
    add_bullet(tf2, "Scale Invariance:", "Ensures simultaneous detection of tiny distant ignition points and massive rising clouds.", font_size=10, space_after=2)

    # Pillar 3
    add_card(slide6, Inches(0.8) + (col_w + gap)*2, Inches(5.05), col_w, Inches(1.8))
    tb3 = slide6.shapes.add_textbox(Inches(0.95) + (col_w + gap)*2, Inches(5.15), col_w - Inches(0.3), Inches(1.6))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    p.text = "3. HEAD: Decoupled Anchor-Free"
    p.font.name = FONT_NAME
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = COLOR_GREEN
    add_bullet(tf3, "Anchor-Free Reg:", "Directly predicts distances to box boundaries, bypassing rigid aspect-ratio priors.", font_size=10, space_after=2)
    add_bullet(tf3, "Decoupled Branches:", "Separates classification loss (BCE) from regression loss (CIoU + DFL).", font_size=10, space_after=2)

    # =========================================================
    # SLIDE 7: Containment-Ratio Suppression Post-Processing
    # =========================================================
    slide7 = create_base_slide(prs, "Novel Post-Processing: Containment-Ratio Suppression")

    # Left: Defect analysis
    add_card(slide7, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2))
    tb_c1 = slide7.shapes.add_textbox(Inches(1.0), Inches(1.75), Inches(5.3), Inches(4.8))
    tf_c1 = tb_c1.text_frame
    tf_c1.word_wrap = True
    p = tf_c1.paragraphs[0]
    p.text = "THE NESTED BOUNDING BOX DEFECT IN NMS"
    p.font.name = FONT_NAME
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = COLOR_RED
    p.space_after = Pt(10)
    add_bullet(tf_c1, "The Core Anomaly:", "Standard NMS frequently outputs 2–4 nested boxes around a single flame (e.g. confidences 0.39, 0.34, 0.27) cluttering the detection view.")
    add_bullet(tf_c1, "Why Standard IoU Fails:", "Standard IoU divides intersection by the entire union area. When a small box A is inside a large box B, the union is dominated by B, yielding an IoU below 0.45.")
    add_bullet(tf_c1, "The Resulting Failure:", "Because IoU < threshold, standard NMS fails to suppress the redundant inner box, producing distracting duplicates.")

    # Right: The Containment Solution
    add_card(slide7, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.2))
    tb_c2 = slide7.shapes.add_textbox(Inches(7.0), Inches(1.75), Inches(5.3), Inches(4.8))
    tf_c2 = tb_c2.text_frame
    tf_c2.word_wrap = True
    p = tf_c2.paragraphs[0]
    p.text = "FIREGUARD CONTAINMENT FORMULATION"
    p.font.name = FONT_NAME
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = COLOR_GREEN
    p.space_after = Pt(10)
    add_bullet(tf_c2, "Containment Metric Ratio:", "Calculates intersection relative to the SMALLER bounding box area:", bullet_color=COLOR_GREEN)

    p_f = tf_c2.add_paragraph()
    p_f.text = "Containment(A, B) = Area(A ∩ B) / min(Area(A), Area(B))"
    p_f.font.name = FONT_NAME
    p_f.font.size = Pt(12)
    p_f.font.bold = True
    p_f.font.color.rgb = COLOR_ORANGE
    p_f.alignment = PP_ALIGN.CENTER
    p_f.space_after = Pt(8)

    add_bullet(tf_c2, "Threshold Rule:", "If Containment(A, B) > 0.80, the lower-confidence box is immediately suppressed.", bullet_color=COLOR_GREEN)
    add_bullet(tf_c2, "Class-Agnostic Suppression:", "Cross-class suppression merges co-located fire and smoke fragments into unified threat boundaries.", bullet_color=COLOR_GREEN)
    add_bullet(tf_c2, "Clean Production Output:", "Eliminates false clutter; guarantees exactly one localized boundary per physical hazard origin.", bullet_color=COLOR_GREEN)

    # =========================================================
    # SLIDE 8: Quantitative Experimental Results
    # =========================================================
    slide8 = create_base_slide(prs, "Quantitative Evaluation Benchmarks (D-Fire Holdout)")

    # Left: Metrics Table Card
    add_card(slide8, Inches(0.8), Inches(1.6), Inches(5.5), Inches(5.2))
    tb_res = slide8.shapes.add_textbox(Inches(1.0), Inches(1.75), Inches(5.1), Inches(4.8))
    tf_res = tb_res.text_frame
    tf_res.word_wrap = True
    p = tf_res.paragraphs[0]
    p.text = "TEST SET EVALUATION (4,306 UNSEEN FRAMES)"
    p.font.name = FONT_NAME
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = COLOR_ORANGE
    p.space_after = Pt(8)
    add_bullet(tf_res, "Mean Average Precision:", "mAP@0.50 = 60.08% across 5,193 test hazard instances.")
    add_bullet(tf_res, "Overall Precision (P):", "62.82% true alarm fidelity, minimizing false fire warnings.")
    add_bullet(tf_res, "Overall Recall (R):", "56.08% hazard capture rate across challenging distant scenes.")
    add_bullet(tf_res, "Overall F1-Score:", "59.26% harmonic balance between precision and recall.")
    add_bullet(tf_res, "Smoke Performance:", "mAP@0.50 = 63.28% | Precision = 64.97% | Recall = 59.91%.")
    add_bullet(tf_res, "Fire Performance:", "mAP@0.50 = 56.89% | Precision = 60.67% | Recall = 52.25%.")
    add_bullet(tf_res, "Strict IoU Threshold:", "mAP@0.50:0.95 = 31.33% confirming spatial bounding box quality.")

    # Right: Embedded Figure 4
    train_img_p = ASSETS_DIR / "training_and_confusion_matrix.png"
    if train_img_p.exists():
        slide8.shapes.add_picture(str(train_img_p), Inches(6.5), Inches(1.6), Inches(6.0), Inches(5.2))

    # =========================================================
    # SLIDE 9: Empirical Baseline Comparison
    # =========================================================
    slide9 = create_base_slide(prs, "Empirical Baseline Comparison: Classical ML vs YOLOv8n")

    # Table comparing models
    t_shape = slide9.shapes.add_table(4, 7, Inches(0.8), Inches(1.6), Inches(11.73), Inches(2.6))
    tbl = t_shape.table
    tbl.columns[0].width = Inches(2.5)
    tbl.columns[1].width = Inches(2.2)
    tbl.columns[2].width = Inches(1.2)
    tbl.columns[3].width = Inches(1.2)
    tbl.columns[4].width = Inches(1.2)
    tbl.columns[5].width = Inches(1.6)
    tbl.columns[6].width = Inches(1.83)

    base_cols = ["Model Architecture", "Paradigm", "Accuracy", "Precision", "Recall", "mAP @ 0.50", "Spatial Bounding Boxes"]
    for c_i, h in enumerate(base_cols):
        cell = tbl.cell(0, c_i)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(30, 58, 138)
        cell.text = h
        p = cell.text_frame.paragraphs[0]
        p.font.name = FONT_NAME
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = COLOR_WHITE

    base_rows = [
        ("Logistic Regression", "Classical ML (Color+Canny)", "56.62%", "56.38%", "56.62%", "N/A", "No (Image Level)"),
        ("Linear SVM", "Classical ML (Color+Canny)", "57.00%", "56.71%", "57.00%", "N/A", "No (Image Level)"),
        ("FireGuard (YOLOv8n)", "Deep Learning Detector", "N/A (Detection)", "62.82%", "56.08%", "60.08%", "Yes (Pixel Coordinates)")
    ]
    for r_i, r_data in enumerate(base_rows, start=1):
        for c_i, val in enumerate(r_data):
            cell = tbl.cell(r_i, c_i)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(17, 24, 39) if r_i % 2 == 1 else RGBColor(26, 34, 53)
            cell.text = val
            p = cell.text_frame.paragraphs[0]
            p.font.name = FONT_NAME
            p.font.size = Pt(10)
            p.font.color.rgb = COLOR_ORANGE if r_i == 3 else COLOR_TEXT
            if r_i == 3:
                p.font.bold = True

    # Bottom Comparative Insights Card
    add_card(slide9, Inches(0.8), Inches(4.5), Inches(11.73), Inches(2.3))
    tb_b_ins = slide9.shapes.add_textbox(Inches(1.0), Inches(4.6), Inches(11.3), Inches(2.0))
    tf_bi = tb_b_ins.text_frame
    tf_bi.word_wrap = True
    p = tf_bi.paragraphs[0]
    p.text = "KEY EMPIRICAL TAKEAWAYS & ARCHITECTURAL SUPERIORITY"
    p.font.name = FONT_NAME
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = COLOR_GREEN
    p.space_after = Pt(4)
    add_bullet(tf_bi, "Failure of Hand-Crafted Color/Edge Baselines:", "Logistic Regression and SVM peak at ~57% accuracy on whole images because color histograms fail to differentiate red objects or sunsets from actual fires.", space_after=3)
    add_bullet(tf_bi, "Spatial Localization Capability:", "Classical classification models cannot provide bounding box coordinates, rendering them unable to direct fire suppression actuators or locate hazard origins.", space_after=3)
    add_bullet(tf_bi, "Deep Feature Generalization:", "YOLOv8n leverages hierarchical spatial convolutions, achieving 60.08% mAP@0.50 while simultaneously localizing multi-scale flames and smoke plumes.", space_after=2)

    # =========================================================
    # SLIDE 10: Operational System Demonstration (UI Scenarios)
    # =========================================================
    slide10 = create_base_slide(prs, "Operational System Demonstration: Multi-Scenario Verification")

    # Left: Text Card
    add_card(slide10, Inches(0.8), Inches(1.6), Inches(4.5), Inches(5.2))
    tb_demo = slide10.shapes.add_textbox(Inches(1.0), Inches(1.75), Inches(4.1), Inches(4.8))
    tf_dm = tb_demo.text_frame
    tf_dm.word_wrap = True
    p = tf_dm.paragraphs[0]
    p.text = "OPERATIONAL DETECTION SCENARIOS"
    p.font.name = FONT_NAME
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = COLOR_ORANGE
    p.space_after = Pt(8)
    add_bullet(tf_dm, "Scenario A: Fire Hazard", "Accurate spatial localization of active fire flames (74.0% confidence) with CRITICAL HAZARD banner.", bullet_color=COLOR_RED)
    add_bullet(tf_dm, "Scenario B: Smoke Plume", "Detection of diffuse semi-transparent smoke clouds (50.0% confidence) with HAZARD WARNING banner.", bullet_color=COLOR_ORANGE)
    add_bullet(tf_dm, "Scenario C: Clean Distractor", "Complete rejection of non-hazard environmental backgrounds displaying SAFE STATUS banner.", bullet_color=COLOR_GREEN)
    add_bullet(tf_dm, "Curated Benchmark Suite:", "16 verified frames indexed in manifest for instant zero-latency demonstration.")

    # Right: Embedded User Screenshot image7.png or app_demo_panel.png
    shot1_p = DOCX_IMG_DIR / "image7.png"
    if not shot1_p.exists():
        shot1_p = ASSETS_DIR / "app_demo_panel.png"
    if shot1_p.exists():
        slide10.shapes.add_picture(str(shot1_p), Inches(5.5), Inches(1.6), Inches(7.0), Inches(5.2))

    # =========================================================
    # SLIDE 11: Real-Time UI Telemetry & Export Pipeline
    # =========================================================
    slide11 = create_base_slide(prs, "Real-Time Telemetry & Production UI Architecture")

    # Left: Screenshot image8.png or image10.png
    shot2_p = DOCX_IMG_DIR / "image8.png"
    if not shot2_p.exists():
        shot2_p = DOCX_IMG_DIR / "image10.png"
    if shot2_p.exists():
        slide11.shapes.add_picture(str(shot2_p), Inches(0.8), Inches(1.6), Inches(7.0), Inches(5.2))

    # Right: UI Features Card
    add_card(slide11, Inches(8.0), Inches(1.6), Inches(4.53), Inches(5.2))
    tb_tel = slide11.shapes.add_textbox(Inches(8.2), Inches(1.75), Inches(4.1), Inches(4.8))
    tf_tel = tb_tel.text_frame
    tf_tel.word_wrap = True
    p = tf_tel.paragraphs[0]
    p.text = "SURVEILLANCE WORKSPACE FEATURES"
    p.font.name = FONT_NAME
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = COLOR_CYAN
    p.space_after = Pt(8)
    add_bullet(tf_tel, "Atomic State Sync:", "Images Processed and Total Detections update simultaneously across sidebar and dashboard.")
    add_bullet(tf_tel, "Latency Profiling Chips:", "Granular millisecond breakdown: Preprocess (8.7ms) | Inference (111.3ms) | Postprocess (4.8ms).")
    add_bullet(tf_tel, "Structured Results Table:", "Outputs class labels, confidence %, pixel coordinates [x1, y1, x2, y2], and box area.")
    add_bullet(tf_tel, "One-Click Exports:", "Direct CSV incident reporting and high-resolution annotated image downloads.")
    add_bullet(tf_tel, "Cold-Start Elimination:", "Cached warm-up inference suppresses first-run initialization latency.")

    # =========================================================
    # SLIDE 12: Conclusion, Future Scope & References
    # =========================================================
    slide12 = create_base_slide(prs, "Conclusion, Future Work & References")

    # Left: Conclusion & Limitations
    add_card(slide12, Inches(0.8), Inches(1.6), Inches(5.7), Inches(5.2))
    tb_con = slide12.shapes.add_textbox(Inches(1.0), Inches(1.75), Inches(5.3), Inches(4.8))
    tf_con = tb_con.text_frame
    tf_con.word_wrap = True
    p = tf_con.paragraphs[0]
    p.text = "CONCLUSION & FUTURE ROADMAP"
    p.font.name = FONT_NAME
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = COLOR_GREEN
    p.space_after = Pt(6)
    add_bullet(tf_con, "Research Deliverables Met:", "Engineered an edge-ready detector achieving 60.08% mAP50, 62.82% precision, sub-40ms latency, and false-alarm resilience.")
    add_bullet(tf_con, "Containment Suppression:", "Solved nested multi-box clutter via secondary containment ratio post-processing.")
    add_bullet(tf_con, "Identified Limitations:", "Extreme low-density smoke and rapid airborne camera motion blur occasionally degrade recall.")
    add_bullet(tf_con, "Future Scope 1: Video ConvLSTM:", "Integrate spatio-temporal recurrent modules to exploit temporal flame flickering across sequential frames.")
    add_bullet(tf_con, "Future Scope 2: Edge TensorRT:", "Export 8-bit quantized engines for autonomous drone deployment on NVIDIA Jetson.")

    # Right: References Box
    add_card(slide12, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.2))
    tb_ref = slide12.shapes.add_textbox(Inches(7.0), Inches(1.75), Inches(5.3), Inches(4.8))
    tf_ref = tb_ref.text_frame
    tf_ref.word_wrap = True
    p = tf_ref.paragraphs[0]
    p.text = "KEY VERIFIED REFERENCES"
    p.font.name = FONT_NAME
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = COLOR_ORANGE
    p.space_after = Pt(6)

    refs = [
        "[1] J. R. de Sousa et al., 'D-Fire: An Image Dataset for Fire and Smoke Detection,' IEEE Trans. Syst. Man Cybern., 2021.",
        "[2] S. Frizzi et al., 'Convolutional neural network for video fire and smoke detection,' in Proc. IEEE IECON, 2016.",
        "[3] K. Muhammad et al., 'Early Fire Detection Using CNNs during Surveillance for Smart Cities,' Neurocomputing, 2018.",
        "[4] J. Sharma et al., 'Deep CNNs for Fire Detection in Images,' in EANN, Springer, 2017.",
        "[5] J. Redmon et al., 'You Only Look Once: Unified, Real-Time Object Detection,' in Proc. IEEE CVPR, 2016.",
        "[6] G. Jocher et al., 'Ultralytics YOLOv8 Architecture,' Ultralytics Research, 2023."
    ]
    for r in refs:
        p_r = tf_ref.add_paragraph()
        p_r.text = r
        p_r.font.name = FONT_NAME
        p_r.font.size = Pt(9.5)
        p_r.font.color.rgb = COLOR_TEXT
        p_r.space_after = Pt(5)

    prs.save(output_path)
    print(f"Successfully generated 12-slide Presentation: {output_path}")

if __name__ == "__main__":
    out_ppt = WORKSPACE_DIR / "12412593_FireGuard_PPT.pptx"
    build_presentation(str(out_ppt))
