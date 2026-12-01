"""
preprocessing.py - Stage 6: OpenCV Preprocessing Module

Provides foundational Computer Vision preprocessing:
1. Image Loading & Corrupted File Handling
2. Color Space Conversions (BGR <-> RGB, Grayscale)
3. Aspect-Ratio-Preserving Letterbox Resizing
4. Image Quality Inspection (Sharpness via Laplacian variance, Brightness, Contrast)
5. YOLO Annotation Parsing and Validation
6. Bounding Box Transformations
"""

import os
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union
import cv2
import numpy as np

def load_image(image_path: Union[str, Path]) -> Tuple[Optional[np.ndarray], Dict[str, any]]:
    """
    Safely loads an image from disk using OpenCV.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        image: np.ndarray in BGR format, or None if loading fails
        metadata: Dict with status, dimensions, channels, and error message if any
    """
    image_path = Path(image_path)
    metadata = {
        'path': str(image_path),
        'exists': image_path.exists(),
        'width': 0,
        'height': 0,
        'channels': 0,
        'valid': False,
        'error': None
    }
    
    if not image_path.exists():
        metadata['error'] = f"File does not exist: {image_path}"
        return None, metadata
        
    try:
        # cv2.imread loads images in BGR format by default
        img = cv2.imread(str(image_path))
        if img is None:
            metadata['error'] = f"OpenCV failed to decode image: {image_path}"
            return None, metadata
            
        h, w = img.shape[:2]
        c = img.shape[2] if len(img.shape) > 2 else 1
        metadata['height'] = h
        metadata['width'] = w
        metadata['channels'] = c
        metadata['valid'] = True
        return img, metadata
    except Exception as e:
        metadata['error'] = str(e)
        return None, metadata

def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """
    Converts an OpenCV image from BGR to RGB.
    OpenCV historically uses BGR because early camera manufacturers used BGR byte order.
    Most modern libraries (Matplotlib, PIL, PyTorch, Streamlit) require RGB.
    """
    if image is None:
        raise ValueError("Image is None")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """
    Converts an RGB image to OpenCV's native BGR format.
    """
    if image is None:
        raise ValueError("Image is None")
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

def letterbox_resize(
    image: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
    fill_color: Tuple[int, int, int] = (114, 114, 114)
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Resizes an image preserving aspect ratio with padding (letterboxing).
    This is the exact preprocessing technique YOLO uses to ensure rectangular images
    are not stretched or distorted when fed to the neural network.
    
    Args:
        image: Original image (BGR)
        target_size: Desired (target_w, target_h)
        fill_color: Padding color in BGR (114 is YOLO's default neutral gray)
        
    Returns:
        padded_image: Resized & padded image of shape (target_h, target_w, 3)
        gain: Scaling factor applied to original image
        (pad_x, pad_y): Pixel padding applied on each border (left/top)
    """
    h_orig, w_orig = image.shape[:2]
    target_w, target_h = target_size
    
    # Calculate scale factor (gain) to fit inside target without distortion
    gain = min(target_w / w_orig, target_h / h_orig)
    
    # New unpadded dimensions
    new_w = int(round(w_orig * gain))
    new_h = int(round(h_orig * gain))
    
    # Resize image with bilinear interpolation
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Compute padding needed to reach target_size
    pad_w = target_w - new_w
    pad_h = target_h - new_h
    
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    
    # Add border padding
    padded_image = cv2.copyMakeBorder(
        resized,
        pad_top, pad_bottom,
        pad_left, pad_right,
        cv2.BORDER_CONSTANT,
        value=fill_color
    )
    
    return padded_image, gain, (pad_left, pad_top)

def inspect_image_quality(image: np.ndarray) -> Dict[str, float]:
    """
    Computes objective image quality metrics using OpenCV:
    - Sharpness / Blur score via Laplacian variance
    - Mean brightness (0-255)
    - Contrast (Standard deviation of pixel intensities)
    
    In computer vision:
    - High Laplacian variance (> 100) indicates sharp, in-focus imagery.
    - Low Laplacian variance (< 50) indicates blurriness or camera defocus.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 1. Blur detection via Laplacian operator variance
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    
    # 2. Brightness & Contrast
    mean_brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    
    return {
        'sharpness_laplacian_var': round(laplacian_var, 2),
        'is_blurry': laplacian_var < 50.0,
        'mean_brightness': round(mean_brightness, 2),
        'contrast': round(contrast, 2),
        'is_underexposed': mean_brightness < 40.0,
        'is_overexposed': mean_brightness > 215.0
    }

def validate_yolo_annotation(
    annotation_path: Union[str, Path]
) -> Tuple[bool, List[List[float]], List[str]]:
    """
    Parses and validates a YOLO annotation file (.txt).
    
    Returns:
        is_valid: True if file is valid (or cleanly empty)
        boxes: List of [class_id, x_center, y_center, width, height]
        issues: List of warning/error messages
    """
    annotation_path = Path(annotation_path)
    boxes = []
    issues = []
    
    if not annotation_path.exists():
        return False, [], [f"File not found: {annotation_path}"]
        
    try:
        with open(annotation_path, 'r', encoding='utf-8') as f:
            lines = f.read().strip().splitlines()
    except Exception as e:
        return False, [], [f"Read error: {e}"]
        
    # An empty file is a valid negative background sample
    if not lines:
        return True, [], []
        
    for line_idx, line in enumerate(lines, 1):
        tokens = line.strip().split()
        if not tokens:
            continue
            
        if len(tokens) != 5:
            issues.append(f"Line {line_idx}: Expected 5 elements, got {len(tokens)}")
            continue
            
        try:
            cls_id = int(tokens[0])
            xc, yc, w, h = [float(x) for x in tokens[1:]]
        except ValueError:
            issues.append(f"Line {line_idx}: Non-numeric token found")
            continue
            
        if cls_id not in (0, 1):
            issues.append(f"Line {line_idx}: Unexpected class ID {cls_id} (expected 0: smoke, 1: fire)")
            
        # Check normalized range [0.0, 1.0]
        for name, val in [('x_center', xc), ('y_center', yc), ('width', w), ('height', h)]:
            if not (0.0 <= val <= 1.0):
                issues.append(f"Line {line_idx}: {name}={val} out of bounds [0, 1]")
                
        if w <= 0.0 or h <= 0.0:
            issues.append(f"Line {line_idx}: Non-positive box dimension w={w}, h={h}")
            
        boxes.append([cls_id, xc, yc, w, h])
        
    is_valid = (len(issues) == 0)
    return is_valid, boxes, issues

if __name__ == "__main__":
    print("Testing Preprocessing Module...")
    # Find a sample image
    sample_img_p = next(Path("dataset/images/train").glob("*.jpg"))
    sample_lbl_p = Path("dataset/labels/train") / f"{sample_img_p.stem}.txt"
    
    img, meta = load_image(sample_img_p)
    print(f"Loaded: {sample_img_p.name} | Shape: {img.shape} | Metadata: {meta}")
    
    quality = inspect_image_quality(img)
    print("Quality metrics:", quality)
    
    valid, boxes, issues = validate_yolo_annotation(sample_lbl_p)
    print(f"Annotation valid: {valid} | Boxes: {len(boxes)} | Issues: {issues}")
    
    letterboxed, gain, pad = letterbox_resize(img, target_size=(640, 640))
    print(f"Letterbox shape: {letterboxed.shape} | Gain: {gain:.4f} | Padding: {pad}")
    print("Preprocessing module functional!")
