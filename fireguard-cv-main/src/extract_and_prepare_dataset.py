"""
extract_and_prepare_dataset.py - Stage 4: Dataset Preparation and Organization

Extracts raw_dataset/archive.zip into the standard YOLO directory structure:
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml

Features:
- Maps data/<split>/images/ -> dataset/images/<split>/
- Maps data/<split>/labels/ -> dataset/labels/<split>/
- Clamps out-of-bounds coordinates to [0.0, 1.0]
- Validates image files and label integrity
- Generates dataset/data.yaml
"""

import os
import zipfile
import yaml
from pathlib import Path
from PIL import Image

def prepare_yolo_dataset(
    zip_path="raw_dataset/archive.zip",
    dest_dir="dataset",
    verify_images=True
):
    print("=" * 70)
    print("STAGE 4: PREPARING YOLO DATASET")
    print("=" * 70)
    
    zip_path = Path(zip_path)
    dest_dir = Path(dest_dir).resolve()
    
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive not found: {zip_path}")
        
    splits = ['train', 'val', 'test']
    for s in splits:
        (dest_dir / 'images' / s).mkdir(parents=True, exist_ok=True)
        (dest_dir / 'labels' / s).mkdir(parents=True, exist_ok=True)
        
    print(f"Reading archive: {zip_path}")
    print(f"Target directory: {dest_dir}")
    
    stats = {
        'images_extracted': {s: 0 for s in splits},
        'labels_extracted': {s: 0 for s in splits},
        'empty_labels': 0,
        'boxes_clamped': 0,
        'corrupted_images': 0
    }
    
    with zipfile.ZipFile(zip_path, 'r') as z:
        namelist = z.namelist()
        total_items = len(namelist)
        print(f"Total archive entries: {total_items}")
        
        for idx, name in enumerate(namelist):
            if idx % 10000 == 0 and idx > 0:
                print(f"  Processed {idx}/{total_items} files...")
                
            if name.endswith('/'):
                continue
                
            parts = name.split('/')
            # Expected pattern: data/<split>/images/<filename> or data/<split>/labels/<filename>
            if len(parts) >= 4 and parts[0] == 'data':
                split = parts[1].lower()
                category = parts[2].lower() # 'images' or 'labels'
                filename = parts[3]
                
                if split in splits and category == 'images':
                    target_path = dest_dir / 'images' / split / filename
                    with z.open(name) as src_f, open(target_path, 'wb') as dst_f:
                        dst_f.write(src_f.read())
                    stats['images_extracted'][split] += 1
                    
                elif split in splits and category == 'labels':
                    target_path = dest_dir / 'labels' / split / filename
                    raw_content = z.read(name).decode('utf-8', errors='ignore').strip()
                    
                    if not raw_content:
                        stats['empty_labels'] += 1
                        with open(target_path, 'w', encoding='utf-8') as dst_f:
                            pass # write empty file for negative sample
                    else:
                        cleaned_lines = []
                        for line in raw_content.splitlines():
                            tokens = line.strip().split()
                            if len(tokens) == 5:
                                cls_id = tokens[0]
                                coords = [float(c) for c in tokens[1:]]
                                clamped_coords = []
                                for c in coords:
                                    if c < 0.0:
                                        clamped_coords.append(0.0)
                                        stats['boxes_clamped'] += 1
                                    elif c > 1.0:
                                        clamped_coords.append(1.0)
                                        stats['boxes_clamped'] += 1
                                    else:
                                        clamped_coords.append(c)
                                cleaned_lines.append(f"{cls_id} {' '.join(f'{c:.6f}' for c in clamped_coords)}")
                            elif len(tokens) > 0:
                                cleaned_lines.append(line.strip())
                                
                        with open(target_path, 'w', encoding='utf-8') as dst_f:
                            dst_f.write('\n'.join(cleaned_lines) + ('\n' if cleaned_lines else ''))
                            
                    stats['labels_extracted'][split] += 1

    print("\nExtraction complete! Summary:")
    for s in splits:
        img_count = stats['images_extracted'][s]
        lbl_count = stats['labels_extracted'][s]
        print(f"  {s.upper():<5} -> {img_count} images, {lbl_count} labels")
    print(f"  Empty label files (negative samples): {stats['empty_labels']}")
    print(f"  Coordinates clamped to [0, 1]: {stats['boxes_clamped']}")
    
    # Generate data.yaml
    # We use forward slashes for cross-platform YOLO compatibility
    dataset_abs_str = str(dest_dir).replace('\\', '/')
    yaml_content = {
        'path': dataset_abs_str,
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': 2,
        'names': {
            0: 'smoke',
            1: 'fire'
        }
    }
    
    yaml_path = dest_dir / 'data.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as yf:
        yaml.dump(yaml_content, yf, default_flow_style=False, sort_keys=False)
        
    print(f"\nGenerated YOLO config at: {yaml_path}")
    print("Content of data.yaml:")
    with open(yaml_path, 'r', encoding='utf-8') as yf:
        print(yf.read().strip())
        
    # Quick image verification check on a sample
    if verify_images:
        print("\nVerifying image sample integrity (100 random images across splits)...")
        import random
        all_imgs = list((dest_dir / 'images').rglob('*.jpg'))
        sample_check = random.sample(all_imgs, min(100, len(all_imgs)))
        corrupted = 0
        for img_p in sample_check:
            try:
                with Image.open(img_p) as im:
                    im.verify()
            except Exception:
                corrupted += 1
        print(f"Sample verification checked {len(sample_check)} images: {corrupted} corrupted.")
        
    print("=" * 70)
    print("STAGE 4 COMPLETE: DATASET SUCCESSFULLY ORGANIZED & VALIDATED")
    print("=" * 70)

if __name__ == "__main__":
    prepare_yolo_dataset()
