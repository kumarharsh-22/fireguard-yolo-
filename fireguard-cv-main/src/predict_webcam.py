"""
predict_webcam.py - Stage 10: Real-Time Live Webcam Detection

Captures frames from laptop camera:
- Real-time YOLO inference using models/best.pt
- Live overlay HUD (FPS, Safety Status Banner, Bounding Boxes)
- Graceful exit via 'q' or ESC key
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
    parser = argparse.ArgumentParser(description="Live Webcam Fire & Smoke Detection")
    parser.add_argument("--camera-id", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--model", type=str, default=str(WORKSPACE_DIR / "models" / "best.pt"))
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()

def run_webcam(camera_id=0, model_path="models/best.pt", conf=0.25, device="auto"):
    print("=" * 70)
    print("REAL-TIME WEBCAM FIRE & SMOKE DETECTION")
    print("=" * 70)
    print(f"Opening camera {camera_id}...")
    print("Press 'q' or 'ESC' on the video window to stop.")

    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"Error: Could not open camera with index {camera_id}.")
        print("Tip: If you do not have a physical webcam attached, use predict_image.py or predict_video.py.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from camera.")
            break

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
        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-5)
        prev_time = curr_time

        # HUD Status
        has_fire = counts.get('fire', 0) > 0
        has_smoke = counts.get('smoke', 0) > 0

        if has_fire:
            banner_color = (0, 0, 230) # Red
            banner_text = f"ALERT: FIRE DETECTED ({counts['fire']})"
        elif has_smoke:
            banner_color = (0, 140, 255) # Orange
            banner_text = f"WARNING: SMOKE DETECTED ({counts['smoke']})"
        else:
            banner_color = (0, 180, 0) # Green
            banner_text = "STATUS: SAFE (No Fire/Smoke)"

        cv2.rectangle(annotated_frame, (15, 15), (460, 85), (20, 20, 20), -1)
        cv2.rectangle(annotated_frame, (15, 15), (460, 85), banner_color, 2)
        cv2.putText(annotated_frame, banner_text, (25, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, banner_color, 2)
        cv2.putText(annotated_frame, f"FPS: {fps:.1f} | Fire: {counts.get('fire', 0)} | Smoke: {counts.get('smoke', 0)}", (25, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

        cv2.imshow("Fire & Smoke Real-Time Detection (Press 'q' to exit)", annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27: # 'q' or ESC
            print("\nExiting webcam feed...")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam closed safely.")

if __name__ == "__main__":
    args = parse_args()
    run_webcam(args.camera_id, args.model, args.conf, args.device)
