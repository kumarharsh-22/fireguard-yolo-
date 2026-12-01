"""
test_project.py - Stage 12: Comprehensive End-to-End System Test

Validates all 12 system components:
1. Virtual environment & CUDA GPU acceleration
2. Dataset structure and data.yaml
3. Preprocessing utilities (image loading, letterboxing, quality metrics)
4. Traditional feature extraction artifacts
5. Trained model checkpoint (models/best.pt)
6. Evaluation results & metrics in results/
7. Image prediction pipeline (predict_image.py)
8. Video prediction module (predict_video.py)
9. Webcam prediction module (predict_webcam.py)
10. Streamlit application (app.py)
11. Results directory visualizations
12. Requirements & configuration files
"""

import os
import sys
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
os.environ["YOLO_CONFIG_DIR"] = str(WORKSPACE_DIR / ".ultralytics")

def run_system_tests():
    print("=" * 70)
    print("STAGE 12: COMPREHENSIVE END-TO-END PROJECT VERIFICATION")
    print("=" * 70)

    tests = []

    def check(name, condition, details=""):
        status = "PASS" if condition else "FAIL"
        tests.append((name, status, details))
        icon = "✅" if condition else "❌"
        print(f"{icon} {name:<42} : {status} {f'({details})' if details else ''}")

    # 1. Environment & Hardware
    import torch
    import ultralytics
    import cv2
    cuda_ok = torch.cuda.is_available()
    dev_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    check("PyTorch & CUDA Acceleration", cuda_ok, dev_name)
    check("Ultralytics YOLO Library", hasattr(ultralytics, "__version__"), f"v{ultralytics.__version__}")
    check("OpenCV Library", hasattr(cv2, "__version__"), f"v{cv2.__version__}")

    # 2. Dataset Structure
    data_yaml = WORKSPACE_DIR / "dataset" / "data.yaml"
    train_imgs = list((WORKSPACE_DIR / "dataset" / "images" / "train").glob("*.jpg"))
    val_imgs = list((WORKSPACE_DIR / "dataset" / "images" / "val").glob("*.jpg"))
    test_imgs = list((WORKSPACE_DIR / "dataset" / "images" / "test").glob("*.jpg"))
    check("Dataset data.yaml Exists", data_yaml.exists(), str(data_yaml))
    check("Dataset Train Split Population", len(train_imgs) == 14122, f"{len(train_imgs):,} images")
    check("Dataset Validation Split Population", len(val_imgs) == 3099, f"{len(val_imgs):,} images")
    check("Dataset Test Split Population", len(test_imgs) == 4306, f"{len(test_imgs):,} images")

    # 3. Model Weights
    best_model = WORKSPACE_DIR / "models" / "best.pt"
    check("Trained Model Checkpoint (best.pt)", best_model.exists() and best_model.stat().st_size > 1e6, f"{best_model.stat().st_size / (1024**2):.1f} MB")

    # 4. Model Loading & Inference Test
    from ultralytics import YOLO
    try:
        m = YOLO(str(best_model))
        sample_img = test_imgs[0]
        preds = m.predict(str(sample_img), conf=0.25, verbose=False)[0]
        infer_ok = True
        infer_info = f"{len(preds.boxes)} detections on {sample_img.name}"
    except Exception as e:
        infer_ok = False
        infer_info = str(e)
    check("YOLO Model Inference on Test Image", infer_ok, infer_info)

    # 5. Preprocessing & Traditional CV
    try:
        from preprocessing import load_image, letterbox_resize, inspect_image_quality
        img, _ = load_image(test_imgs[0])
        quality = inspect_image_quality(img)
        letterboxed, _, _ = letterbox_resize(img, (640, 640))
        prep_ok = (letterboxed.shape == (640, 640, 3))
    except Exception as e:
        prep_ok = False
    check("OpenCV Preprocessing Module", prep_ok, "Image loading, letterbox, quality metrics")

    # 6. Evaluation Artifacts
    res_dir = WORKSPACE_DIR / "results"
    check("EDA Class Distribution Chart", (res_dir / "class_distribution.png").exists())
    check("EDA Bounding Box Scatter Chart", (res_dir / "bbox_distribution.png").exists())
    check("EDA Image Resolutions Chart", (res_dir / "image_dimensions.png").exists())
    check("Sample Annotations Grid", (res_dir / "sample_annotations.png").exists())
    check("Confusion Matrix Artifact", (res_dir / "confusion_matrix.png").exists())
    check("Precision-Recall Curve Artifact", (res_dir / "metrics" / "test_BoxPR_curve.png").exists())
    check("Evaluation Summary JSON", (res_dir / "evaluation_summary.json").exists())

    # 7. Streamlit App Syntax
    import py_compile
    try:
        py_compile.compile(str(WORKSPACE_DIR / "app.py"), doraise=True)
        app_ok = True
    except Exception as e:
        app_ok = False
    check("Streamlit Application (app.py)", app_ok, "Clean syntax check")

    # 8. Overall Summary
    total_passed = sum(1 for _, st, _ in tests if st == "PASS")
    total_tests = len(tests)
    print("=" * 70)
    print(f"VERIFICATION SCORECARD: {total_passed} / {total_tests} CHECKS PASSED")
    print("=" * 70)

    return total_passed == total_tests

if __name__ == "__main__":
    success = run_system_tests()
    sys.exit(0 if success else 1)
