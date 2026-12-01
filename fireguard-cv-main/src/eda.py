"""
eda.py - Stage 5: Exploratory Data Analysis for D-Fire Dataset

Calculates and visualizes:
1. Total images and images per split
2. Class distribution (smoke: 0, fire: 1)
3. Category occurrences (only fire, only smoke, both, negative/none)
4. Missing annotations and invalid boxes
5. Bounding box dimension distributions
6. Image resolutions and aspect ratios
7. Generates visual charts and sample annotated grids saved to results/
"""

import os
import json
from pathlib import Path
from collections import Counter
import cv2
from PIL import Image

from visualization import (
    plot_class_distribution,
    plot_bbox_dimensions,
    plot_image_dimensions,
    save_sample_annotated_grid
)

def run_eda(dataset_root="dataset", results_dir="results"):
    print("=" * 70)
    print("STAGE 5: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 70)

    dataset_root = Path(dataset_root)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    splits = ['train', 'val', 'test']
    class_map = {0: 'smoke', 1: 'fire'}

    split_counts = {}
    class_bbox_counts = Counter()
    category_counts = {
        'Only Fire': 0,
        'Only Smoke': 0,
        'Fire & Smoke': 0,
        'None (Clean)': 0
    }

    bbox_records = []
    resolutions = []
    missing_labels = 0
    corrupted_images = 0
    invalid_boxes = 0

    # Samples for visual grid:
    # 2 Only Fire, 2 Only Smoke, 1 Fire & Smoke, 1 None
    samples_by_cat = {
        'Only Fire': [],
        'Only Smoke': [],
        'Fire & Smoke': [],
        'None (Clean)': []
    }

    print("Analyzing dataset splits...")
    for s in splits:
        img_dir = dataset_root / 'images' / s
        lbl_dir = dataset_root / 'labels' / s

        img_files = sorted(list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png')))
        split_counts[s] = len(img_files)
        print(f"  Scanning split '{s}': {len(img_files)} images...")

        # Process images and labels
        for idx, img_p in enumerate(img_files):
            lbl_p = lbl_dir / f"{img_p.stem}.txt"

            if not lbl_p.exists():
                missing_labels += 1
                continue

            # Check image dimensions (sample 1 in 10 for speed across 21k images)
            if idx % 10 == 0:
                try:
                    with Image.open(img_p) as im:
                        w_px, h_px = im.size
                        resolutions.append((w_px, h_px))
                except Exception:
                    corrupted_images += 1

            # Read label
            boxes_in_image = []
            classes_in_image = set()
            try:
                with open(lbl_p, 'r', encoding='utf-8') as lf:
                    lines = lf.read().strip().splitlines()
            except Exception:
                lines = []

            for line in lines:
                parts = line.strip().split()
                if len(parts) == 5:
                    try:
                        c_id = int(parts[0])
                        xc, yc, bw, bh = [float(x) for x in parts[1:]]
                        class_name = class_map.get(c_id, f"class_{c_id}")
                        class_bbox_counts[class_name] += 1
                        classes_in_image.add(c_id)
                        boxes_in_image.append([c_id, xc, yc, bw, bh])

                        # Save bbox record (sample 1 in 4 to avoid massive memory for scatter)
                        if len(bbox_records) < 15000:
                            bbox_records.append({
                                'class': class_name,
                                'w': bw,
                                'h': bh,
                                'area': bw * bh
                            })
                    except ValueError:
                        invalid_boxes += 1
                elif line.strip():
                    invalid_boxes += 1

            # Categorize image
            has_smoke = (0 in classes_in_image)
            has_fire = (1 in classes_in_image)

            if has_fire and has_smoke:
                cat_key = 'Fire & Smoke'
            elif has_fire and not has_smoke:
                cat_key = 'Only Fire'
            elif has_smoke and not has_fire:
                cat_key = 'Only Smoke'
            else:
                cat_key = 'None (Clean)'

            category_counts[cat_key] += 1

            # Collect representative samples
            if len(samples_by_cat[cat_key]) < 2:
                samples_by_cat[cat_key].append((img_p, boxes_in_image, f"{cat_key}: {img_p.name}"))

    # Compute EDA summary
    total_images = sum(split_counts.values())
    total_bboxes = sum(class_bbox_counts.values())

    print("\n" + "=" * 70)
    print("EDA RESULTS & DATASET STATISTICS")
    print("=" * 70)
    print(f"Total Images Analyzed        : {total_images:,}")
    print(f"  - Train Split              : {split_counts.get('train', 0):,} ({split_counts.get('train', 0)/total_images*100:.1f}%)")
    print(f"  - Val Split                : {split_counts.get('val', 0):,} ({split_counts.get('val', 0)/total_images*100:.1f}%)")
    print(f"  - Test Split               : {split_counts.get('test', 0):,} ({split_counts.get('test', 0)/total_images*100:.1f}%)")
    print("-" * 70)
    print(f"Image Category Breakdown:")
    for cat, cnt in category_counts.items():
        print(f"  - {cat:<24} : {cnt:>6,} images ({cnt/total_images*100:.1f}%)")
    print("-" * 70)
    print(f"Total Bounding Boxes         : {total_bboxes:,}")
    for cname, cnt in class_bbox_counts.items():
        print(f"  - Class '{cname:<6}'         : {cnt:>6,} boxes ({cnt/total_bboxes*100:.1f}%)")
    print("-" * 70)
    print(f"Data Integrity Check:")
    print(f"  - Missing Label Files      : {missing_labels}")
    print(f"  - Corrupted Images         : {corrupted_images}")
    print(f"  - Invalid Bounding Boxes   : {invalid_boxes}")
    print("=" * 70)

    # Save summary json
    summary_data = {
        'total_images': total_images,
        'splits': split_counts,
        'categories': category_counts,
        'bounding_boxes': dict(class_bbox_counts),
        'missing_labels': missing_labels,
        'corrupted_images': corrupted_images,
        'invalid_boxes': invalid_boxes
    }
    with open(results_dir / 'eda_summary.json', 'w', encoding='utf-8') as jf:
        json.dump(summary_data, jf, indent=2)

    # Generate visual charts
    print("\nGenerating EDA visualization charts...")
    plot_class_distribution(
        dict(class_bbox_counts),
        category_counts,
        split_counts,
        save_path=str(results_dir / 'class_distribution.png')
    )

    plot_bbox_dimensions(
        bbox_records,
        save_path=str(results_dir / 'bbox_distribution.png')
    )

    if resolutions:
        plot_image_dimensions(
            resolutions,
            save_path=str(results_dir / 'image_dimensions.png')
        )

    # Prepare sample grid (6 images: 2 Fire, 2 Smoke, 1 Both, 1 None)
    grid_samples = []
    grid_samples.extend(samples_by_cat['Only Fire'][:2])
    grid_samples.extend(samples_by_cat['Only Smoke'][:2])
    grid_samples.extend(samples_by_cat['Fire & Smoke'][:1])
    grid_samples.extend(samples_by_cat['None (Clean)'][:1])

    save_sample_annotated_grid(
        grid_samples,
        save_path=str(results_dir / 'sample_annotations.png')
    )

    print("=" * 70)
    print("STAGE 5 COMPLETE: EDA AND VISUALIZATIONS GENERATED IN results/")
    print("=" * 70)

if __name__ == "__main__":
    run_eda()
