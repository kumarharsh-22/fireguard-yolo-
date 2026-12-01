"""
predict_image.py - Stage 10/Fixed: Single Image & Batch Inference Pipeline

Fixes applied:
1. Replaced incorrect cv2.cuda check with torch.cuda.is_available() for proper GPU utilization.
2. Standardized color space: ensures RGB/BGR channel integrity so YOLO never inverts Red and Blue.
3. Clean reporting: displays bounding boxes, class names, confidence percentages, and clear 'No Fire or Smoke Detected'.
4. Saves high-quality annotated prediction images to results/predictions/.
"""

import os
import argparse
from pathlib import Path
import cv2
import torch

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
os.environ["YOLO_CONFIG_DIR"] = str(WORKSPACE_DIR / ".ultralytics")

from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="FireGuard - Image Detection Pipeline")
    parser.add_argument(
        "--source",
        type=str,
        default=str(WORKSPACE_DIR / "dataset" / "images" / "test" / "AoF06730.jpg"),
        help="Path to an image file or directory of images"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(WORKSPACE_DIR / "models" / "best.pt"),
        help="Path to trained YOLO model weights"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence detection threshold (default: 0.25)"
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold (default: 0.45)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(WORKSPACE_DIR / "results" / "predictions"),
        help="Directory to save output annotated images"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run on: '0', 'cpu', or 'auto'"
    )
    return parser.parse_args()

def run_image_prediction(
    source,
    model_path="models/best.pt",
    conf=0.25,
    iou=0.45,
    output_dir="results/predictions",
    device="auto"
):
    source_p = Path(source)
    output_p = Path(output_dir)
    output_p.mkdir(parents=True, exist_ok=True)

    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path}")

    # Determine execution device via PyTorch CUDA
    if device == "auto":
        resolved_device = "0" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = device

    print(f"Loading model: {model_path} on device [{resolved_device}]")
    model = YOLO(str(model_path))

    # Collect images
    if source_p.is_file():
        image_paths = [source_p]
    elif source_p.is_dir():
        image_paths = sorted(list(source_p.glob("*.jpg")) + list(source_p.glob("*.png")))
    else:
        raise FileNotFoundError(f"Source path not found: {source_p}")

    print(f"Processing {len(image_paths)} image(s) (conf={conf}, iou={iou})...\n")

    results_summary = []
    for img_path in image_paths:
        # Pass file path directly to model.predict to preserve native BGR/RGB decoding
        results = model.predict(
            source=str(img_path),
            conf=conf,
            iou=iou,
            device=resolved_device,
            verbose=False
        )[0]

        boxes = results.boxes
        num_detections = len(boxes)
        counts = {'fire': 0, 'smoke': 0}
        detections_detail = []

        for b in boxes:
            cls_id = int(b.cls[0].item())
            cname = model.names.get(cls_id, f"class_{cls_id}")
            score = float(b.conf[0].item())
            counts[cname] = counts.get(cname, 0) + 1
            coords = b.xyxy[0].tolist() # [xmin, ymin, xmax, ymax]
            detections_detail.append({
                'class': cname,
                'confidence': round(score, 3),
                'confidence_pct': f"{score * 100:.1f}%",
                'box_xyxy': [round(x, 1) for x in coords]
            })

        # Save annotated image (results.plot() returns BGR image when source is file path)
        annotated_bgr = results.plot(labels=True, conf=True)
        out_filename = f"pred_{img_path.name}"
        save_dest = output_p / out_filename
        cv2.imwrite(str(save_dest), annotated_bgr)

        # Build clean status message
        if num_detections == 0:
            status = "No Fire or Smoke Detected"
        else:
            status_parts = []
            if counts.get('fire', 0) > 0:
                status_parts.append(f"{counts['fire']} Fire")
            if counts.get('smoke', 0) > 0:
                status_parts.append(f"{counts['smoke']} Smoke")
            status = f"Detected: {', '.join(status_parts)} ({num_detections} total instances)"

        print(f"[{img_path.name:<25}] -> {status}")
        results_summary.append({
            'image': img_path.name,
            'status': status,
            'total_detections': num_detections,
            'counts': counts,
            'detections': detections_detail,
            'saved_path': str(save_dest)
        })

    print(f"\nAnnotated outputs saved to: {output_p}")
    return results_summary

if __name__ == "__main__":
    args = parse_args()
    run_image_prediction(
        source=args.source,
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        output_dir=args.output_dir,
        device=args.device
    )
