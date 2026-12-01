"""
src/utils.py - State management, image validation, and reporting utilities for FireGuard.
"""

import io
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
import pandas as pd
from PIL import Image
import streamlit as st

def init_session_state() -> None:
    """Initializes all session state variables in one central location."""
    defaults = {
        "processed_count": 0,
        "total_detections": 0,
        "last_detection_result": "None",
        "last_severity": "Safe",
        "detection_history": [],
        "current_image": None,
        "current_results": None,
        "uploader_key": 0,
        "benchmark_key": 0,
        "active_source_name": None,
        "prev_input_mode": "Upload Custom Image",
        "prev_bm_category": "All",
        "conf_threshold": 0.25,
        "iou_threshold": 0.45,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

def reset_detection_state() -> None:
    """Completely resets the image detection workspace, uploader, benchmark selection, and cached results."""
    st.session_state["current_image"] = None
    st.session_state["current_results"] = None
    st.session_state["active_source_name"] = None
    st.session_state["uploader_key"] += 1
    st.session_state["benchmark_key"] += 1

def record_detection(source_name: str, result_dict: Dict[str, Any]) -> None:
    """
    Records a completed detection into session metrics and history.
    Guarantees state updates occur atomically before UI rendering.
    """
    st.session_state["processed_count"] += 1
    num_dets = len(result_dict.get("detections", []))
    st.session_state["total_detections"] += num_dets
    
    summary_text = result_dict.get("summary_text", "No Hazard Detected")
    st.session_state["last_detection_result"] = summary_text
    st.session_state["last_severity"] = result_dict.get("severity", "Safe")
    
    top_conf = 0.0
    if result_dict.get("detections"):
        top_conf = max(d["confidence"] for d in result_dict["detections"])
        
    history_entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "source": source_name,
        "fire_count": result_dict.get("counts", {}).get("fire", 0),
        "smoke_count": result_dict.get("counts", {}).get("smoke", 0),
        "total_detections": num_dets,
        "top_confidence": f"{top_conf * 100:.1f}%",
        "latency_ms": round(result_dict.get("latency_breakdown", {}).get("total", 0.0), 1),
        "severity": result_dict.get("severity", "Safe")
    }
    st.session_state["detection_history"].insert(0, history_entry)

def validate_and_format_image(uploaded_file_or_path: Any) -> Optional[Image.Image]:
    """
    Validates and standardizes an image from file uploads, raw bytes, or filesystem paths:
    1. Supports pathlib.Path, str, bytes, file buffers, or PIL.Image.
    2. Converts RGBA, CMYK, Palette, or Grayscale to 3-channel RGB.
    3. Resizes giant images exceeding 2560px on longest side with high-quality resampling.
    """
    try:
        if isinstance(uploaded_file_or_path, (str, Path)):
            p = Path(uploaded_file_or_path)
            if not p.exists():
                st.error(f"Image file does not exist: `{p}`")
                return None
            img = Image.open(p)
        elif isinstance(uploaded_file_or_path, bytes):
            img = Image.open(io.BytesIO(uploaded_file_or_path))
        elif hasattr(uploaded_file_or_path, "read"):
            img = Image.open(uploaded_file_or_path)
        elif isinstance(uploaded_file_or_path, Image.Image):
            img = uploaded_file_or_path
        else:
            st.error("Unsupported image input type.")
            return None
            
        # Standardize color channels to RGB (stripping alpha channels cleanly)
        if img.mode != "RGB":
            img = img.convert("RGB")
            
        # Protect against excessive image dimensions
        max_dim = 2560
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            
        return img
    except Exception as e:
        st.error(f"Failed to load or process image: {e}")
        return None

def detections_to_csv(detections: List[Dict[str, Any]], source_name: str) -> str:
    """Exports structured detection bounding boxes into standard CSV format."""
    rows = []
    for idx, d in enumerate(detections, start=1):
        rows.append({
            "detection_id": idx,
            "source_file": source_name,
            "class": d["class"],
            "confidence": f"{d['confidence']:.4f}",
            "x1": d["bbox"][0],
            "y1": d["bbox"][1],
            "x2": d["bbox"][2],
            "y2": d["bbox"][3],
            "box_area_px": d["area"]
        })
    df = pd.DataFrame(rows)
    return df.to_csv(index=False)
