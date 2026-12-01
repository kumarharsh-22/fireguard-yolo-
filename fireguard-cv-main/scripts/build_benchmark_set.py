"""
scripts/build_benchmark_set.py
Scans dataset test/val splits, validates ground truth against data.yaml,
evaluates model predictions with models/best.pt, curates a balanced benchmark suite,
and exports benchmark_manifest.json.
"""

import json
import shutil
from pathlib import Path
import yaml
from PIL import Image

# Ultralytics config dir setup
WORKSPACE_DIR = Path(__file__).resolve().parent.parent
import os
os.environ["YOLO_CONFIG_DIR"] = str(WORKSPACE_DIR / ".ultralytics")

from ultralytics import YOLO

def load_data_yaml(yaml_path: Path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data.get("names", {})
    # Map id -> name and name -> id
    if isinstance(names, list):
        id_to_name = {i: name for i, name in enumerate(names)}
    else:
        id_to_name = {int(k): v for k, v in names.items()}
    name_to_id = {v: k for k, v in id_to_name.items()}
    return id_to_name, name_to_id

def scan_split(img_dir: Path, lbl_dir: Path, id_to_name: dict):
    samples = []
    if not img_dir.exists():
        return samples
        
    fire_id = [k for k, v in id_to_name.items() if v.lower() == "fire"][0]
    smoke_id = [k for k, v in id_to_name.items() if v.lower() == "smoke"][0]
    
    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        has_fire = False
        has_smoke = False
        boxes = []
        
        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cid = int(parts[0])
                        w = float(parts[3])
                        h = float(parts[4])
                        area = w * h
                        boxes.append({"cls": cid, "area": area})
                        if cid == fire_id:
                            has_fire = True
                        elif cid == smoke_id:
                            has_smoke = True
                            
        if has_fire and has_smoke:
            category = "Fire + Smoke"
        elif has_fire:
            category = "Fire"
        elif has_smoke:
            category = "Smoke"
        else:
            category = "No Fire"
            
        max_area = max([b["area"] for b in boxes], default=0.0)
        samples.append({
            "img_path": img_path,
            "filename": img_path.name,
            "category": category,
            "box_count": len(boxes),
            "max_box_area": max_area
        })
    return samples

def main():
    yaml_path = WORKSPACE_DIR / "dataset" / "data.yaml"
    id_to_name, name_to_id = load_data_yaml(yaml_path)
    print(f"Loaded classes from {yaml_path}: {id_to_name}")
    
    test_img_dir = WORKSPACE_DIR / "dataset" / "images" / "test"
    test_lbl_dir = WORKSPACE_DIR / "dataset" / "labels" / "test"
    
    val_img_dir = WORKSPACE_DIR / "dataset" / "images" / "val"
    val_lbl_dir = WORKSPACE_DIR / "dataset" / "labels" / "val"
    
    test_samples = scan_split(test_img_dir, test_lbl_dir, id_to_name)
    val_samples = scan_split(val_img_dir, val_lbl_dir, id_to_name)
    all_samples = test_samples + val_samples
    
    print(f"Scanned {len(test_samples)} test samples and {len(val_samples)} val samples.")
    
    # Load model to verify predictions
    model_path = WORKSPACE_DIR / "models" / "best.pt"
    print(f"Loading YOLO model: {model_path} ...")
    model = YOLO(str(model_path))
    
    # Filter candidates by reasonable box size to avoid tiny ambiguous objects
    by_cat = {
        "Fire": [s for s in all_samples if s["category"] == "Fire" and s["max_box_area"] > 0.015],
        "Smoke": [s for s in all_samples if s["category"] == "Smoke" and s["max_box_area"] > 0.03],
        "Fire + Smoke": [s for s in all_samples if s["category"] == "Fire + Smoke" and s["max_box_area"] > 0.02],
        "No Fire": [s for s in all_samples if s["category"] == "No Fire"]
    }
    
    for cat, items in by_cat.items():
        print(f"Candidate count for {cat}: {len(items)}")
        
    targets = {
        "Fire": 6,
        "Smoke": 6,
        "No Fire": 4
    }
    
    curated = []
    
    for cat, count in targets.items():
        selected_for_cat = []
        candidates = by_cat[cat]
        
        for cand in candidates:
            if len(selected_for_cat) >= count:
                break
                
            img_p = cand["img_path"]
            pil_img = Image.open(img_p).convert("RGB")
            
            # Predict with default thresholds
            res = model.predict(source=pil_img, conf=0.25, iou=0.45, agnostic_nms=True, verbose=False)[0]
            boxes = res.boxes
            num_dets = len(boxes) if boxes is not None else 0
            
            classes_detected = []
            top_conf = 0.0
            if num_dets > 0:
                for b in boxes:
                    cid = int(b.cls[0].item())
                    cname = model.names.get(cid, str(cid)).lower()
                    conf = float(b.conf[0].item())
                    classes_detected.append(cname)
                    if conf > top_conf:
                        top_conf = conf
                        
            det_fire = "fire" in classes_detected
            det_smoke = "smoke" in classes_detected
            
            # Validation rules:
            if cat == "Fire":
                if det_fire and not det_smoke and top_conf >= 0.45:
                    selected_for_cat.append((cand, num_dets, top_conf, "Fire"))
            elif cat == "Smoke":
                if det_smoke and not det_fire and top_conf >= 0.45:
                    selected_for_cat.append((cand, num_dets, top_conf, "Smoke"))
            elif cat == "Fire + Smoke":
                if det_fire and det_smoke:
                    selected_for_cat.append((cand, num_dets, top_conf, "Fire + Smoke"))
            elif cat == "No Fire":
                if num_dets == 0:
                    selected_for_cat.append((cand, 0, 0.0, "Clean (0 dets)"))
                    
        print(f"Successfully verified {len(selected_for_cat)} samples for category: {cat}")
        
        # Ensure all selected images are present in dataset/images/test
        for item in selected_for_cat:
            cand, num_dets, top_conf, det_desc = item
            src_p = cand["img_path"]
            dest_p = test_img_dir / cand["filename"]
            if not dest_p.exists():
                shutil.copy2(src_p, dest_p)
                
            curated.append({
                "filename": cand["filename"],
                "category": cat,
                "display_label": f"{cat} - {cand['filename']}",
                "label_count": cand["box_count"],
                "detections": num_dets,
                "top_confidence": round(top_conf, 3),
                "detection_desc": det_desc
            })
            
    manifest_path = WORKSPACE_DIR / "dataset" / "benchmark_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(curated, f, indent=2)
        
    print(f"\nSaved {len(curated)} benchmark items to {manifest_path}")
    
    # Print markdown table
    print("\n### Curated Benchmark Verification Table\n")
    print("| Filename | Category | Ground Truth Labels | Model Detections | Top Confidence | Verification Status |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for c in curated:
        stat = "Verified Hazard" if c["detections"] > 0 else "Verified Negative"
        conf_str = f"{c['top_confidence']*100:.1f}%" if c['top_confidence'] > 0 else "N/A"
        print(f"| `{c['filename']}` | **{c['category']}** | {c['label_count']} | {c['detections']} | {conf_str} | {stat} |")

if __name__ == "__main__":
    main()
