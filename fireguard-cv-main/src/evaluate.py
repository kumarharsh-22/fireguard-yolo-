"""
evaluate.py - Stage 9: Comprehensive Model Evaluation on Test Split

Evaluates models/best.pt on the unseen test split (4,306 images):
- Computes Precision, Recall, mAP@0.5, mAP@0.5:0.95 overall and per-class
- Generates Confusion Matrix and Precision-Recall Curves
- Runs visual sample predictions on diverse test images and saves to results/predictions/
- Explains safety implications of high Recall in fire safety systems
"""

import os
import shutil
import json
from pathlib import Path
import cv2
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
os.environ["YOLO_CONFIG_DIR"] = str(WORKSPACE_DIR / ".ultralytics")

from ultralytics import YOLO

def evaluate_model(
    model_path="models/best.pt",
    data_yaml="dataset/data.yaml",
    results_dir="results",
    split="test",
    batch_size=16,
    imgsz=640
):
    print("=" * 70)
    print("STAGE 9: MODEL EVALUATION ON UNSEEN TEST SPLIT")
    print("=" * 70)

    model_path = Path(model_path)
    data_yaml = Path(data_yaml)
    results_dir = Path(results_dir)
    predictions_dir = results_dir / "predictions"
    metrics_dir = results_dir / "metrics"
    
    predictions_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Data YAML not found: {data_yaml}")

    print(f"Loading Model: {model_path}")
    model = YOLO(str(model_path))

    # 1. Run Validation / Test on the holdout split
    print(f"Running formal evaluation on '{split}' split...")
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        batch=batch_size,
        imgsz=imgsz,
        plots=True,
        save_json=False,
        project=str(WORKSPACE_DIR / "runs" / "val"),
        name="test_evaluation",
        exist_ok=True
    )

    # 2. Extract Overall Metrics
    mp = float(metrics.box.mp)       # Mean Precision
    mr = float(metrics.box.mr)       # Mean Recall
    map50 = float(metrics.box.map50) # mAP @ IoU 0.50
    map = float(metrics.box.map)     # mAP @ IoU 0.50:0.95

    # Class-wise metrics
    class_p = metrics.box.p
    class_r = metrics.box.r
    class_ap50 = metrics.box.ap50
    class_ap = metrics.box.ap

    class_names = model.names

    print("\n" + "=" * 70)
    print("EVALUATION METRICS (TEST SET HOLD-OUT)")
    print("=" * 70)
    print(f"{'Class':<12} | {'Precision':<10} | {'Recall':<10} | {'mAP@0.5':<10} | {'mAP@0.5:0.95':<12}")
    print("-" * 70)
    print(f"{'Overall (All)':<12} | {mp:<10.3f} | {mr:<10.3f} | {map50:<10.3f} | {map:<12.3f}")
    print("-" * 70)

    eval_summary = {
        'split': split,
        'overall': {
            'precision': round(mp, 4),
            'recall': round(mr, 4),
            'mAP_50': round(map50, 4),
            'mAP_50_95': round(map, 4)
        },
        'classes': {}
    }

    for c_id, c_name in class_names.items():
        p_val = float(class_p[c_id]) if c_id < len(class_p) else 0.0
        r_val = float(class_r[c_id]) if c_id < len(class_r) else 0.0
        ap50_val = float(class_ap50[c_id]) if c_id < len(class_ap50) else 0.0
        ap_val = float(class_ap[c_id]) if c_id < len(class_ap) else 0.0
        print(f"{c_name:<12} | {p_val:<10.3f} | {r_val:<10.3f} | {ap50_val:<10.3f} | {ap_val:<12.3f}")
        eval_summary['classes'][c_name] = {
            'precision': round(p_val, 4),
            'recall': round(r_val, 4),
            'mAP_50': round(ap50_val, 4),
            'mAP_50_95': round(ap_val, 4)
        }
    print("=" * 70)

    # Save summary JSON
    with open(results_dir / "evaluation_summary.json", "w", encoding="utf-8") as jf:
        json.dump(eval_summary, jf, indent=2)

    # 3. Copy Confusion Matrix and PR curves to results/
    val_run_dir = WORKSPACE_DIR / "runs" / "val" / "test_evaluation"
    if (val_run_dir / "confusion_matrix.png").exists():
        shutil.copy(val_run_dir / "confusion_matrix.png", results_dir / "confusion_matrix.png")
        shutil.copy(val_run_dir / "confusion_matrix.png", metrics_dir / "test_confusion_matrix.png")
    if (val_run_dir / "BoxPR_curve.png").exists():
        shutil.copy(val_run_dir / "BoxPR_curve.png", metrics_dir / "test_BoxPR_curve.png")

    # 4. Generate Sample Prediction Visualizations on Test Images
    print("\nGenerating sample prediction visual overlays on test images...")
    test_img_dir = WORKSPACE_DIR / "dataset" / "images" / split
    test_images = list(test_img_dir.glob("*.jpg"))[:12] # First 12 test samples

    sample_preds = model.predict(
        source=[str(p) for p in test_images],
        conf=0.25,
        save=False,
        device=0 if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1" else "cpu"
    )

    for idx, (img_path, pred) in enumerate(zip(test_images, sample_preds)):
        plotted_bgr = pred.plot(labels=True, conf=True)
        save_out = predictions_dir / f"test_pred_{idx+1}_{img_path.name}"
        cv2.imwrite(str(save_out), plotted_bgr)

    print(f"Saved {len(test_images)} prediction overlays to: {predictions_dir}")

    # 5. Educational Explanation
    print("\n" + "=" * 70)
    print("METRIC DEFINITIONS & SAFETY CONSIDERATIONS")
    print("=" * 70)
    print("""
1. Precision (P = TP / (TP + FP)):
   - "When the model sounds the alarm for fire/smoke, how often is it actually fire/smoke?"
   - High Precision prevents annoying false alarms (e.g., firefighters dispatched for an amber sunset).

2. Recall (R = TP / (TP + FN)):
   - "Out of ALL actual fires/smoke plumes in the images, how many did the model detect?"
   - High Recall guarantees you do NOT miss a fire.

3. Why Recall is Paramount in Fire Safety:
   - In a safety-critical application like fire detection, a False Negative (missed fire) can result
     in loss of life, wildfire catastrophe, or total building destruction.
   - Conversely, a False Positive (false alarm) causes mild inconvenience.
   - Therefore, fire detection models are typically tuned with a lower confidence threshold
     (e.g., 0.25) to maximize Recall and ensure zero misses.

4. mAP@0.5 (Mean Average Precision at IoU 0.50):
   - The area under the Precision-Recall curve across all classes when a prediction is counted
     correct if it overlaps the ground truth by at least 50% IoU.
""")
    print("=" * 70)
    print("STAGE 9 COMPLETE: MODEL EVALUATION FINISHED")
    print("=" * 70)

if __name__ == "__main__":
    evaluate_model()
