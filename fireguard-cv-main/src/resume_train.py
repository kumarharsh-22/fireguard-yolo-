"""
resume_train.py - Resume YOLO Training from last.pt Checkpoint
"""

import os
import shutil
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
os.environ["YOLO_CONFIG_DIR"] = str(WORKSPACE_DIR / ".ultralytics")

from ultralytics import YOLO

def main():
    print("=" * 70)
    print("RESUMING YOLO TRAINING FROM CHECKPOINT (last.pt)")
    print("=" * 70)
    
    last_pt = WORKSPACE_DIR / "runs" / "train" / "fire_smoke_detection" / "weights" / "last.pt"
    if not last_pt.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {last_pt}")
        
    print(f"Loading checkpoint: {last_pt}")
    model = YOLO(str(last_pt))
    
    print("Resuming training on NVIDIA RTX 3050 GPU...")
    results = model.train(resume=True)
    
    # Update models/best.pt
    best_pt = WORKSPACE_DIR / "runs" / "train" / "fire_smoke_detection" / "weights" / "best.pt"
    target_best = WORKSPACE_DIR / "models" / "best.pt"
    if best_pt.exists():
        shutil.copy(best_pt, target_best)
        print(f"\nUpdated best model at: {target_best}")
        
    # Copy all generated plots to results/metrics/
    metrics_dir = WORKSPACE_DIR / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    run_dir = WORKSPACE_DIR / "runs" / "train" / "fire_smoke_detection"
    for p in run_dir.glob("*.png"):
        shutil.copy(p, metrics_dir / p.name)
    if (run_dir / "results.csv").exists():
        shutil.copy(run_dir / "results.csv", metrics_dir / "training_results.csv")
        
    print(f"Training metrics and plots saved to: {metrics_dir}")
    print("=" * 70)
    print("TRAINING RESUME COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    main()
