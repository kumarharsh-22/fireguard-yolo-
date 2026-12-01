"""
src/inference.py - YOLOv8 model caching, warm-up, inference pipeline, and containment suppression.
"""

import os
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
import streamlit as st
import torch

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
os.environ["YOLO_CONFIG_DIR"] = str(WORKSPACE_DIR / ".ultralytics")

from ultralytics import YOLO

@st.cache_resource(show_spinner=False)
def get_cached_model(weights_path: str = "models/best.pt") -> Optional[YOLO]:
    """
    Loads and caches the fine-tuned YOLO model.
    Runs a single dummy warm-up pass at startup to eliminate the ~3.9s cold-start latency.
    """
    full_path = WORKSPACE_DIR / weights_path if not os.path.isabs(weights_path) else Path(weights_path)
    if not full_path.exists():
        return None
    try:
        model = YOLO(str(full_path))
        
        # Warm-up pass to initialize CUDA context / PyTorch graph
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dummy_input = np.zeros((640, 640, 3), dtype=np.uint8)
        _ = model.predict(source=dummy_input, device=device, verbose=False)
        
        return model
    except Exception as e:
        print(f"Error initializing YOLO model: {e}")
        return None

def suppress_nested_boxes(boxes_data: List[Dict[str, Any]], containment_threshold: float = 0.80) -> List[Dict[str, Any]]:
    """
    Bug 2b Fix: Containment Ratio Suppression.
    Detects when one bounding box is largely nested inside another (containment > 0.80)
    and suppresses the duplicate nested detection, retaining the higher-confidence box.
    """
    if len(boxes_data) <= 1:
        return boxes_data

    # Sort descending by confidence
    sorted_boxes = sorted(boxes_data, key=lambda x: x["confidence"], reverse=True)
    kept_boxes = []

    for current in sorted_boxes:
        suppress = False
        cur_x1, cur_y1, cur_x2, cur_y2 = current["bbox"]
        cur_area = max(1.0, (cur_x2 - cur_x1) * (cur_y2 - cur_y1))

        for kept in kept_boxes:
            k_x1, k_y1, k_x2, k_y2 = kept["bbox"]
            k_area = max(1.0, (k_x2 - k_x1) * (k_y2 - k_y1))

            # Calculate intersection
            inter_x1 = max(cur_x1, k_x1)
            inter_y1 = max(cur_y1, k_y1)
            inter_x2 = min(cur_x2, k_x2)
            inter_y2 = min(cur_y2, k_y2)

            inter_w = max(0.0, inter_x2 - inter_x1)
            inter_h = max(0.0, inter_y2 - inter_y1)
            inter_area = inter_w * inter_h

            # Containment relative to the smaller of the two boxes
            smaller_area = min(cur_area, k_area)
            containment_ratio = inter_area / smaller_area if smaller_area > 0 else 0.0

            if containment_ratio > containment_threshold:
                # Since sorted by confidence, 'kept' already has higher or equal confidence
                suppress = True
                break

        if not suppress:
            kept_boxes.append(current)

    return kept_boxes

def annotate_image_custom(pil_img: Image.Image, detections: List[Dict[str, Any]]) -> Image.Image:
    """
    Draws polished, high-contrast, color-coded bounding boxes on the image.
    Fire = Orange/Red (#EF4444)
    Smoke = Cyan/Sky Blue (#38BDF8)
    """
    annotated = pil_img.copy()
    draw = ImageDraw.Draw(annotated)
    
    # Try loading a clean font or fallback to default
    try:
        font = ImageFont.truetype("arial.ttf", size=14)
    except Exception:
        font = ImageFont.load_default()

    palette = {
        "fire": {"box": (239, 68, 68), "text_bg": (239, 68, 68), "text": (255, 255, 255)},
        "smoke": {"box": (56, 189, 248), "text_bg": (56, 189, 248), "text": (15, 23, 42)}
    }

    for d in detections:
        c_name = d["class"].lower()
        conf = d["confidence"]
        x1, y1, x2, y2 = d["bbox"]
        
        styling = palette.get(c_name, {"box": (232, 117, 50), "text_bg": (232, 117, 50), "text": (255, 255, 255)})
        
        # Bounding box rectangle (3px thickness)
        draw.rectangle([x1, y1, x2, y2], outline=styling["box"], width=3)
        
        # Label banner
        label = f"{d['class']} {conf * 100:.1f}%"
        bbox_text = draw.textbbox((x1, y1), label, font=font)
        text_w = bbox_text[2] - bbox_text[0]
        text_h = bbox_text[3] - bbox_text[1]
        
        pad = 3
        bg_y1 = max(0, y1 - text_h - (pad * 2))
        bg_y2 = bg_y1 + text_h + (pad * 2)
        bg_x2 = x1 + text_w + (pad * 2)
        
        draw.rectangle([x1, bg_y1, bg_x2, bg_y2], fill=styling["text_bg"])
        draw.text((x1 + pad, bg_y1 + pad), label, fill=styling["text"], font=font)

    return annotated

def execute_detection(
    model: YOLO,
    pil_image: Image.Image,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    agnostic_nms: bool = True
) -> Dict[str, Any]:
    """
    Executes full detection workflow on an input PIL image:
    1. Agnostic NMS + user-defined thresholds
    2. Containment-ratio box suppression
    3. Latency breakdown extraction (preprocess, inference, postprocess)
    4. Severity assessment
    5. Annotated image rendering
    """
    t_start = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    # YOLO prediction
    yolo_res = model.predict(
        source=pil_image,
        conf=conf_thresh,
        iou=iou_thresh,
        agnostic_nms=agnostic_nms,
        device=device,
        verbose=False
    )[0]
    
    total_latency_ms = (time.perf_counter() - t_start) * 1000.0
    
    # Parse YOLO internal speed timers (in ms)
    speed = getattr(yolo_res, "speed", {})
    t_prep = float(speed.get("preprocess", 0.0))
    t_inf = float(speed.get("inference", 0.0))
    t_post = float(speed.get("postprocess", 0.0))
    
    # Parse raw boxes
    raw_boxes: List[Dict[str, Any]] = []
    if yolo_res.boxes is not None and len(yolo_res.boxes) > 0:
        for b in yolo_res.boxes:
            cid = int(b.cls[0].item())
            cname = model.names.get(cid, f"Class {cid}")
            conf = float(b.conf[0].item())
            coords = [round(float(c), 1) for c in b.xyxy[0].tolist()]
            x1, y1, x2, y2 = coords
            area = max(0.0, (x2 - x1) * (y2 - y1))
            
            raw_boxes.append({
                "class": cname.capitalize(),
                "class_id": cid,
                "confidence": conf,
                "bbox": coords,
                "area": round(area, 1)
            })
            
    # Apply Containment Ratio Suppression (Bug 2b)
    filtered_boxes = suppress_nested_boxes(raw_boxes, containment_threshold=0.80)
    
    # Generate annotated image
    annotated_img = annotate_image_custom(pil_image, filtered_boxes)
    
    # Count classes
    fire_count = sum(1 for d in filtered_boxes if d["class"].lower() == "fire")
    smoke_count = sum(1 for d in filtered_boxes if d["class"].lower() == "smoke")
    
    # Determine Severity & Summary
    img_w, img_h = pil_image.size
    total_img_area = max(1.0, float(img_w * img_h))
    max_area_ratio = max([d["area"] / total_img_area for d in filtered_boxes], default=0.0)
    
    if fire_count > 0:
        if max_area_ratio > 0.10 or fire_count >= 2 or any(d["confidence"] > 0.70 for d in filtered_boxes if d["class"].lower() == "fire"):
            severity = "High"
        else:
            severity = "Medium"
        if smoke_count > 0:
            summary_text = f"Fire and Smoke Detected ({fire_count} Fire, {smoke_count} Smoke)"
        else:
            summary_text = f"Fire Detected ({fire_count} instance{'s' if fire_count > 1 else ''})"
    elif smoke_count > 0:
        severity = "Medium" if (max_area_ratio > 0.15 or smoke_count >= 2) else "Low"
        summary_text = f"Smoke Detected ({smoke_count} plume{'s' if smoke_count > 1 else ''})"
    else:
        severity = "Safe"
        summary_text = "No Fire or Smoke Detected"
        
    return {
        "detections": filtered_boxes,
        "counts": {"fire": fire_count, "smoke": smoke_count},
        "severity": severity,
        "summary_text": summary_text,
        "annotated_image": annotated_img,
        "latency_breakdown": {
            "preprocess": round(t_prep, 1),
            "inference": round(t_inf, 1),
            "postprocess": round(t_post, 1),
            "total": round(total_latency_ms, 1)
        }
    }
