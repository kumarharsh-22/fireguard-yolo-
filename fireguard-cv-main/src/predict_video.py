"""
predict_video.py - Stage 10: Video Stream Detection Pipeline

Processes video files (.mp4, .avi, etc.) frame-by-frame:
- Reads input video with OpenCV VideoCapture
- Performs YOLO inference on each frame
- Draws bounding boxes, confidence scores, and detection counters
- Overlays real-time FPS and Fire/Smoke Alert status HUD
- Saves annotated output video using cv2.VideoWriter
"""

import os
import time
import argparse
from pathlib import Path
import cv2

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
os.environ["YOLO_CONFIG_DIR"] = str(WORKSPACE_DIR / ".ultralytics")

from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="Fire and Smoke Detection on Video")
    parser.add_argument("--source", type=str, required=True, help="Path to input video file")
    parser.add_argument("--model", type=str, default=str(WORKSPACE_DIR / "models" / "best.pt"))
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--output", type=str, default=str(WORKSPACE_DIR / "results" / "predictions" / "annotated_video.mp4"))
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()

def process_video(source, model_path="models/best.pt", conf=0.25, output_path=None, device="auto"):
    source_p = Path(source)
    if not source_p.exists():
        raise FileNotFoundError(f"Video file not found: {source_p}")

    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(str(source_p))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {source_p}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if output_path is None:
        output_path = WORKSPACE_DIR / "results" / "predictions" / f"annotated_{source_p.stem}.mp4"
    output_p = Path(output_path)
    output_p.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_p), fourcc, fps, (width, height))

    print(f"Processing video: {source_p.name} ({width}x{height} @ {fps:.1f} FPS, {total_frames} frames)")
    frame_idx = 0
    t_start = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        t_frame_start = time.time()

        # Inference
        results = model.predict(source=frame, conf=conf, verbose=False)[0]
        annotated_frame = results.plot(labels=True, conf=True)

        # Count classes
        boxes = results.boxes
        counts = {'fire': 0, 'smoke': 0}
        for b in boxes:
            cname = model.names.get(int(b.cls[0].item()), "")
            counts[cname] = counts.get(cname, 0) + 1

        # Calculate FPS
        frame_time = time.time() - t_frame_start
        current_fps = 1.0 / max(frame_time, 1e-5)

        # Draw HUD Banner
        has_fire = counts.get('fire', 0) > 0
        has_smoke = counts.get('smoke', 0) > 0

        if has_fire:
            banner_color = (0, 0, 220) # Red
            banner_text = f"ALERT: FIRE DETECTED ({counts['fire']})"
        elif has_smoke:
            banner_color = (0, 140, 255) # Orange
            banner_text = f"WARNING: SMOKE DETECTED ({counts['smoke']})"
        else:
            banner_color = (0, 180, 0) # Green
            banner_text = "STATUS: SAFE (No Fire/Smoke)"

        cv2.rectangle(annotated_frame, (10, 10), (450, 75), (0, 0, 0), -1)
        cv2.rectangle(annotated_frame, (10, 10), (450, 75), banner_color, 2)
        cv2.putText(annotated_frame, banner_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, banner_color, 2)
        cv2.putText(annotated_frame, f"FPS: {current_fps:.1f} | Frame: {frame_idx}/{total_frames}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        out.write(annotated_frame)

        if frame_idx % 30 == 0:
            print(f"  Frame {frame_idx}/{total_frames} ({frame_idx/total_frames*100:.1f}%) | Current FPS: {current_fps:.1f}")

    cap.release()
    out.release()
    elapsed = time.time() - t_start
    print(f"\nVideo processing complete in {elapsed:.1f}s ({frame_idx/max(elapsed, 1e-5):.1f} avg FPS)")
    print(f"Saved annotated video to: {output_p}")

if __name__ == "__main__":
    args = parse_args()
    process_video(args.source, args.model, args.conf, args.output, args.device)
