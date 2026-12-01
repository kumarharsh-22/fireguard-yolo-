"""
train.py - Stage 8: YOLO Model Training Pipeline

Handles:
- Dataset configuration loading
- Pretrained model loading (transfer learning from yolov8n.pt)
- Automatic device selection (GPU if available, CPU otherwise)
- Configurable training parameters (epochs, batch, imgsz, lr0, workers)
- Training and inline validation
- Checkpoint saving to models/best.pt
"""

import os
import sys
import shutil
import argparse
from pathlib import Path

# Fix Windows AppData permission issues by directing Ultralytics to workspace config dir
WORKSPACE_DIR = Path(__file__).resolve().parent.parent
os.environ["YOLO_CONFIG_DIR"] = str(WORKSPACE_DIR / ".ultralytics")

import torch
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on D-Fire Dataset")
    parser.add_argument(
        "--data",
        type=str,
        default=str(WORKSPACE_DIR / "dataset" / "data.yaml"),
        help="Path to data.yaml dataset descriptor"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(WORKSPACE_DIR / "models" / "yolov8n.pt"),
        help="Pretrained model weights to start transfer learning from"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 10)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size (default: 16, reduce to 8 if encountering memory constraints)"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image resolution (default: 640)"
    )
    parser.add_argument(
        "--lr0",
        type=float,
        default=0.01,
        help="Initial learning rate (default: 0.01)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run on: '0' for GPU, 'cpu' for CPU, or 'auto'"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early stopping patience epochs without validation improvement"
    )
    parser.add_argument(
        "--project",
        type=str,
        default=str(WORKSPACE_DIR / "runs" / "train"),
        help="Directory to save training run logs"
    )
    parser.add_argument(
        "--name",
        type=str,
        default="fire_smoke_detection",
        help="Run identifier"
    )
    return parser.parse_args()

def train_model(args):
    print("=" * 70)
    print("STAGE 8: YOLOv8 TRAINING PIPELINE")
    print("=" * 70)

    # 1. Device Resolution
    if args.device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Dataset Config   : {args.data}")
    print(f"Pretrained Model : {args.model}")
    print(f"Compute Device   : {device} ({'NVIDIA GPU' if device == '0' else 'CPU'})")
    print(f"Epochs           : {args.epochs}")
    print(f"Batch Size       : {args.batch_size}")
    print(f"Image Resolution : {args.imgsz}x{args.imgsz}")
    print(f"Learning Rate    : {args.lr0}")
    print(f"Patience         : {args.patience}")
    print("=" * 70)

    # 2. Verify files exist
    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Dataset config not found at: {args.data}")
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Base model not found at: {args.model}")

    # 3. Load Model
    print("Loading pretrained YOLOv8 model for transfer learning...")
    model = YOLO(args.model)

    # 4. Start Training
    print("\nStarting training loop...")
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.imgsz,
        lr0=args.lr0,
        device=device,
        project=args.project,
        name=args.name,
        patience=args.patience,
        save=True,
        exist_ok=True,
        verbose=True,
        workers=2 if sys.platform == 'win32' else 4
    )

    # 5. Checkpoint Management
    run_dir = Path(args.project) / args.name
    best_weights = run_dir / "weights" / "best.pt"
    models_dir = WORKSPACE_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_best = models_dir / "best.pt"

    if best_weights.exists():
        shutil.copy(best_weights, target_best)
        print("\n" + "=" * 70)
        print(f"TRAINING SUCCESSFUL! Best weights copied to: {target_best}")
        print("=" * 70)
    else:
        print(f"\nWarning: Expected checkpoint not found at {best_weights}")

    # 6. Copy training curves and plots to results/metrics
    metrics_dir = WORKSPACE_DIR / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    for plot_file in run_dir.glob("*.png"):
        shutil.copy(plot_file, metrics_dir / plot_file.name)
    print(f"Copied training metric plots to: {metrics_dir}")

    return results

if __name__ == "__main__":
    args = parse_args()
    train_model(args)
