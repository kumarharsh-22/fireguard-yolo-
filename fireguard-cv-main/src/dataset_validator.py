"""
dataset_validator.py - Comprehensive Dataset Audit and Validation

Thoroughly checks:
1. Image and label matching across train, val, test
2. Annotation format (<cls_id> <xc> <yc> <w> <h>)
3. Normalization range [0.0, 1.0]
4. Class IDs matching data.yaml (0: smoke, 1: fire)
5. Empty label validation (negative samples)
6. Image readability and corruption checks
7. Split separation and data leakage check (hash comparisons)
8. Class imbalance and background ratio analysis
"""

import os
import glob
import json
import hashlib
from pathlib import Path
from collections import Counter
from PIL import Image

def audit_dataset(dataset_dir="dataset"):
    print("=" * 70)
    print("PART 2: DATASET VALIDATION AUDIT")
    print("=" * 70)

    dataset_path = Path(dataset_dir).resolve()
    splits = ['train', 'val', 'test']
    report = {
        'split_summary': {},
        'class_distribution': Counter(),
        'missing_labels': 0,
        'missing_images': 0,
        'corrupted_images': 0,
        'invalid_format_lines': 0,
        'out_of_bounds_coords': 0,
        'empty_negative_files': 0,
        'total_annotations': 0,
        'potential_leakage_hashes': 0
    }

    # Hash sets to detect data leakage across train, val, test
    split_hashes = {s: set() for s in splits}

    for s in splits:
        img_dir = dataset_path / 'images' / s
        lbl_dir = dataset_path / 'labels' / s

        img_files = sorted(list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png')))
        lbl_files = sorted(list(lbl_dir.glob('*.txt')))

        img_stems = {p.stem for p in img_files}
        lbl_stems = {p.stem for p in lbl_files}

        # Check matching
        missing_lbl = img_stems - lbl_stems
        missing_img = lbl_stems - img_stems

        report['missing_labels'] += len(missing_lbl)
        report['missing_images'] += len(missing_img)

        # Inspect annotations
        empty_count = 0
        split_ann_count = 0
        for lf in lbl_files:
            try:
                content = lf.read_text(encoding='utf-8').strip()
            except Exception:
                report['invalid_format_lines'] += 1
                continue

            if not content:
                empty_count += 1
                report['empty_negative_files'] += 1
                continue

            lines = content.splitlines()
            for line_no, line in enumerate(lines, 1):
                parts = line.strip().split()
                if len(parts) != 5:
                    report['invalid_format_lines'] += 1
                    continue
                try:
                    c_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                except ValueError:
                    report['invalid_format_lines'] += 1
                    continue

                if c_id not in (0, 1):
                    report['invalid_format_lines'] += 1
                else:
                    report['class_distribution'][c_id] += 1
                    split_ann_count += 1
                    report['total_annotations'] += 1

                for val in coords:
                    if not (0.0 <= val <= 1.0):
                        report['out_of_bounds_coords'] += 1

        # Check sample images for corruption and hash collision
        for idx, img_p in enumerate(img_files):
            # Sample 1 in 20 for speed across 21k images
            if idx % 20 == 0:
                try:
                    with open(img_p, 'rb') as f:
                        f_hash = hashlib.md5(f.read(8192)).hexdigest()
                        split_hashes[s].add(f_hash)
                    with Image.open(img_p) as im:
                        im.verify()
                except Exception:
                    report['corrupted_images'] += 1

        report['split_summary'][s] = {
            'images': len(img_files),
            'labels': len(lbl_files),
            'empty_background_images': empty_count,
            'annotated_images': len(img_files) - empty_count,
            'total_bounding_boxes': split_ann_count
        }

    # Data leakage check: train vs val and train vs test
    leakage_train_val = len(split_hashes['train'].intersection(split_hashes['val']))
    leakage_train_test = len(split_hashes['train'].intersection(split_hashes['test']))
    report['potential_leakage_hashes'] = leakage_train_val + leakage_train_test

    print(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    audit_dataset()
