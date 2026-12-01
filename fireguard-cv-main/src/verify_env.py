import sys
import torch
import torchvision
import ultralytics
import cv2
import numpy as np
import pandas as pd
import matplotlib
import sklearn
import streamlit as st

def main():
    print("=" * 60)
    print("ENVIRONMENT & DEPENDENCY VERIFICATION")
    print("=" * 60)
    print(f"Python Version      : {sys.version.split()[0]}")
    print(f"PyTorch Version     : {torch.__version__}")
    cuda_avail = torch.cuda.is_available()
    print(f"CUDA Available      : {cuda_avail}")
    if cuda_avail:
        print(f"CUDA Device Name    : {torch.cuda.get_device_name(0)}")
        print(f"CUDA Device Count   : {torch.cuda.device_count()}")
    else:
        print("Compute Device      : CPU (training/inference will work on CPU)")
    print(f"Torchvision Version : {torchvision.__version__}")
    print(f"Ultralytics YOLO    : {ultralytics.__version__}")
    print(f"OpenCV Version      : {cv2.__version__}")
    print(f"NumPy Version       : {np.__version__}")
    print(f"Pandas Version      : {pd.__version__}")
    print(f"Matplotlib Version  : {matplotlib.__version__}")
    print(f"Scikit-Learn Version: {sklearn.__version__}")
    print(f"Streamlit Version   : {st.__version__}")
    print("=" * 60)
    print("STATUS: ALL DEPENDENCIES VERIFIED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    main()
