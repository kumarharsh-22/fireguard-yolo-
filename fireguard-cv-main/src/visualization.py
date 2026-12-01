"""
visualization.py - Visualization utilities for Fire and Smoke Detection

Provides OpenCV and Matplotlib drawing tools:
- Converting YOLO normalized coordinates to pixel coordinates
- Drawing bounding boxes with colored labels on images
- Plotting multi-image comparison grids
- Creating EDA charts (class distribution, bounding box distribution, etc.)
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# Color mapping in BGR for OpenCV
# Smoke: Cyan / Light Blue (230, 216, 173) or Yellow-Cyan
# Fire: Bright Orange-Red (0, 102, 255)
CLASS_COLORS_BGR = {
    0: (235, 206, 135),  # Smoke: Sky Blue / Cyan (BGR)
    1: (0, 69, 255),    # Fire: Red-Orange (BGR)
}

CLASS_COLORS_RGB = {
    0: (135, 206, 235),  # Smoke: Sky Blue
    1: (255, 69, 0),     # Fire: Red-Orange
}

DEFAULT_NAMES = {0: "smoke", 1: "fire"}

def yolo_to_pixel(box, img_w, img_h):
    """
    Convert normalized YOLO [x_center, y_center, w, h] to pixel [xmin, ymin, xmax, ymax].
    Clamps coordinates within [0, img_w] and [0, img_h].
    """
    x_c, y_c, w, h = box
    xmin = int(max(0, (x_c - w / 2.0) * img_w))
    xmax = int(min(img_w, (x_c + w / 2.0) * img_w))
    ymin = int(max(0, (y_c - h / 2.0) * img_h))
    ymax = int(min(img_h, (y_c + h / 2.0) * img_h))
    return xmin, ymin, xmax, ymax

def draw_detections(
    image,
    boxes,
    class_names=None,
    scores=None,
    colors_bgr=None,
    line_thickness=2
):
    """
    Draw bounding boxes, labels, and optional confidence scores on an OpenCV image.
    
    Args:
        image: np.ndarray (BGR format)
        boxes: list of [cls_id, x_center, y_center, w, h] (normalized)
               OR list of [xmin, ymin, xmax, ymax] if scores provided
        class_names: dict mapping cls_id -> str (default: {0: 'smoke', 1: 'fire'})
        scores: optional list of float confidence scores
        colors_bgr: optional dict mapping cls_id -> (B, G, R)
        line_thickness: int thickness of bounding box
        
    Returns:
        annotated_image: np.ndarray (BGR format)
    """
    if class_names is None:
        class_names = DEFAULT_NAMES
    if colors_bgr is None:
        colors_bgr = CLASS_COLORS_BGR

    annotated = image.copy()
    h_img, w_img = annotated.shape[:2]

    for idx, box_item in enumerate(boxes):
        if len(box_item) == 5:
            cls_id = int(box_item[0])
            coords = box_item[1:]
            xmin, ymin, xmax, ymax = yolo_to_pixel(coords, w_img, h_img)
        elif len(box_item) == 4:
            # Assume normalized or pixel coords
            cls_id = 0
            if max(box_item) <= 1.0:
                xmin, ymin, xmax, ymax = yolo_to_pixel(box_item, w_img, h_img)
            else:
                xmin, ymin, xmax, ymax = [int(v) for v in box_item]
        else:
            continue

        color = colors_bgr.get(cls_id, (0, 255, 0))
        label_text = class_names.get(cls_id, f"Class {cls_id}")

        if scores is not None and idx < len(scores):
            label_text += f" {scores[idx]:.2f}"

        # Draw bounding rectangle
        cv2.rectangle(annotated, (xmin, ymin), (xmax, ymax), color, line_thickness)

        # Draw filled label text background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        (txt_w, txt_h), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)
        
        # Position label above box if space allows, otherwise inside
        label_ymin = max(ymin, txt_h + baseline + 4)
        cv2.rectangle(
            annotated,
            (xmin, label_ymin - txt_h - baseline - 4),
            (xmin + txt_w + 6, label_ymin),
            color,
            -1
        )
        cv2.putText(
            annotated,
            label_text,
            (xmin + 3, label_ymin - baseline - 2),
            font,
            font_scale,
            (0, 0, 0) if cls_id == 0 else (255, 255, 255),
            font_thickness,
            cv2.LINE_AA
        )

    return annotated

def plot_class_distribution(
    class_counts,
    category_counts,
    split_counts,
    save_path="results/class_distribution.png"
):
    """
    Plots comprehensive distribution bar charts for D-Fire dataset.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Bounding Boxes per Class
    classes = list(class_counts.keys())
    counts = [class_counts[c] for c in classes]
    colors = ['#4A90E2' if c == 'smoke' else '#E94E27' for c in classes]
    bars1 = axes[0].bar(classes, counts, color=colors, edgecolor='black', width=0.5)
    axes[0].set_title("Total Bounding Boxes by Class", fontsize=13, fontweight='bold')
    axes[0].set_ylabel("Number of Bounding Boxes", fontsize=11)
    axes[0].grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars1:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2.0, yval + 200, f"{yval:,}", ha='center', va='bottom', fontweight='bold')

    # 2. Image Categories (Only Fire, Only Smoke, Both, None)
    cat_names = list(category_counts.keys())
    cat_vals = [category_counts[k] for k in cat_names]
    cat_colors = ['#E94E27', '#4A90E2', '#8E44AD', '#7F8C8D']
    bars2 = axes[1].bar(cat_names, cat_vals, color=cat_colors, edgecolor='black', width=0.55)
    axes[1].set_title("Images by Occurrence Category", fontsize=13, fontweight='bold')
    axes[1].set_ylabel("Number of Images", fontsize=11)
    axes[1].tick_params(axis='x', rotation=15)
    axes[1].grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars2:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2.0, yval + 100, f"{yval:,}", ha='center', va='bottom', fontweight='bold')

    # 3. Splits Distribution
    split_names = [s.upper() for s in split_counts.keys()]
    split_vals = list(split_counts.values())
    split_colors = ['#2ECC71', '#3498DB', '#F1C40F']
    bars3 = axes[2].bar(split_names, split_vals, color=split_colors, edgecolor='black', width=0.5)
    axes[2].set_title("Images by Dataset Split", fontsize=13, fontweight='bold')
    axes[2].set_ylabel("Number of Images", fontsize=11)
    axes[2].grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars3:
        yval = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2.0, yval + 150, f"{yval:,}", ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved class distribution plot to: {save_path}")

def plot_bbox_dimensions(
    bbox_data,
    save_path="results/bbox_distribution.png"
):
    """
    Plots normalized bounding box width, height, and aspect ratio distributions.
    bbox_data: list of dicts with 'class', 'w', 'h', 'aspect_ratio'
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    smoke_w = [b['w'] for b in bbox_data if b['class'] == 'smoke']
    smoke_h = [b['h'] for b in bbox_data if b['class'] == 'smoke']
    fire_w = [b['w'] for b in bbox_data if b['class'] == 'fire']
    fire_h = [b['h'] for b in bbox_data if b['class'] == 'fire']

    # Scatter plot: Width vs Height
    axes[0].scatter(smoke_w, smoke_h, alpha=0.2, c='#4A90E2', s=10, label='Smoke')
    axes[0].scatter(fire_w, fire_h, alpha=0.2, c='#E94E27', s=10, label='Fire')
    axes[0].set_title("Normalized Bounding Box Dimensions (Width vs Height)", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Normalized Width", fontsize=11)
    axes[0].set_ylabel("Normalized Height", fontsize=11)
    axes[0].set_xlim(0, 1.05)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(loc='upper right', frameon=True)
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Box size (area = w * h) distribution
    smoke_area = [w * h for w, h in zip(smoke_w, smoke_h)]
    fire_area = [w * h for w, h in zip(fire_w, fire_h)]

    axes[1].hist(
        [smoke_area, fire_area],
        bins=30,
        density=True,
        color=['#4A90E2', '#E94E27'],
        label=['Smoke Area', 'Fire Area'],
        edgecolor='black',
        alpha=0.75
    )
    axes[1].set_title("Normalized Area Distribution (Width x Height)", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Bounding Box Area (fraction of image)", fontsize=11)
    axes[1].set_ylabel("Density", fontsize=11)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved bbox distribution plot to: {save_path}")

def plot_image_dimensions(
    resolutions,
    save_path="results/image_dimensions.png"
):
    """
    Plots the resolution (width x height) distribution of images.
    resolutions: list of (width, height) tuples
    """
    widths = [r[0] for r in resolutions]
    heights = [r[1] for r in resolutions]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(widths, bins=25, color='#3498DB', edgecolor='black', alpha=0.8)
    axes[0].set_title("Image Widths Distribution", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Width (pixels)", fontsize=11)
    axes[0].set_ylabel("Image Count", fontsize=11)
    axes[0].grid(axis='y', linestyle='--', alpha=0.6)

    axes[1].hist(heights, bins=25, color='#2ECC71', edgecolor='black', alpha=0.8)
    axes[1].set_title("Image Heights Distribution", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Height (pixels)", fontsize=11)
    axes[1].set_ylabel("Image Count", fontsize=11)
    axes[1].grid(axis='y', linestyle='--', alpha=0.6)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved image dimensions plot to: {save_path}")

def save_sample_annotated_grid(
    sample_items,
    save_path="results/sample_annotations.png"
):
    """
    Draws sample images with their ground-truth bounding boxes in a 2x3 grid.
    sample_items: list of (image_path, list_of_yolo_boxes, category_title)
    """
    n = len(sample_items)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = np.array(axes).reshape(-1)

    for i in range(len(axes)):
        if i < n:
            img_path, boxes, title = sample_items[i]
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is not None:
                annotated_bgr = draw_detections(img_bgr, boxes)
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                axes[i].imshow(annotated_rgb)
                axes[i].set_title(title, fontsize=11, fontweight='bold')
            else:
                axes[i].text(0.5, 0.5, "Image Load Failed", ha='center')
        axes[i].axis('off')

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved sample annotated grid to: {save_path}")
