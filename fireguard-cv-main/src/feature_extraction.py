"""
feature_extraction.py - Stage 6: Traditional CV Feature Extraction

Demonstrates traditional Computer Vision features using OpenCV:
1. Color Space Analysis (RGB vs HSV)
2. HSV-based Color Segmentation for Fire & Smoke
3. Color Histograms (RGB and Hue-Saturation)
4. Canny Edge Detection (Gradient-based boundary extraction)
5. Comparison: Handcrafted Heuristics vs. Deep Learned YOLO Features
"""

from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def demonstrate_traditional_features(
    sample_image_path=None,
    save_features_path="results/traditional_features.png",
    save_hist_path="results/color_histograms.png"
):
    print("=" * 70)
    print("STAGE 6: TRADITIONAL COMPUTER VISION FEATURE EXTRACTION")
    print("=" * 70)

    # 1. Select a representative fire image if none provided
    if sample_image_path is None:
        # Search for an image with fire annotations
        for lbl_p in Path("dataset/labels/train").glob("*.txt"):
            try:
                content = lbl_p.read_text().strip()
                if any(line.startswith("1 ") for line in content.splitlines()):
                    img_candidate = Path("dataset/images/train") / f"{lbl_p.stem}.jpg"
                    if img_candidate.exists():
                        sample_image_path = img_candidate
                        break
            except Exception:
                continue

    if sample_image_path is None or not Path(sample_image_path).exists():
        sample_image_path = next(Path("dataset/images/train").glob("*.jpg"))

    print(f"Selected demo image: {sample_image_path}")
    bgr = cv2.imread(str(sample_image_path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # 2. HSV Fire Segmentation (Traditional Heuristic)
    # Fire typically exhibits hues in the red-orange-yellow band (Hue: 0-35 and 160-180 in OpenCV's 0-180 scale)
    # with high saturation and high brightness (value).
    lower_fire1 = np.array([0, 70, 150])
    upper_fire1 = np.array([30, 255, 255])
    lower_fire2 = np.array([165, 70, 150])
    upper_fire2 = np.array([180, 255, 255])
    
    mask1 = cv2.inRange(hsv, lower_fire1, upper_fire1)
    mask2 = cv2.inRange(hsv, lower_fire2, upper_fire2)
    fire_mask = cv2.bitwise_or(mask1, mask2)
    fire_segmented = cv2.bitwise_and(rgb, rgb, mask=fire_mask)

    # 3. Canny Edge Detection
    # Canny uses Gaussian blur, Sobel gradient computation, non-maximum suppression, and hysteresis thresholding
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
    edges = cv2.Canny(blurred, threshold1=50, threshold2=150)

    # 4. Save Feature Demonstration Figure (2x3 Multi-Panel)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("1. Original RGB Image", fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')

    # Hue Channel (Color tone independent of lighting)
    axes[0, 1].imshow(hsv[:, :, 0], cmap='hsv')
    axes[0, 1].set_title("2. HSV - Hue Channel (Color Tone)", fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')

    # Saturation Channel (Color purity)
    axes[0, 2].imshow(hsv[:, :, 1], cmap='plasma')
    axes[0, 2].set_title("3. HSV - Saturation (Color Purity)", fontsize=11, fontweight='bold')
    axes[0, 2].axis('off')

    # Value Channel (Brightness)
    axes[1, 0].imshow(hsv[:, :, 2], cmap='gray')
    axes[1, 0].set_title("4. HSV - Value Channel (Brightness)", fontsize=11, fontweight='bold')
    axes[1, 0].axis('off')

    # HSV Rule-Based Segmentation
    axes[1, 1].imshow(fire_segmented)
    axes[1, 1].set_title("5. Traditional HSV Color Segmentation", fontsize=11, fontweight='bold')
    axes[1, 1].axis('off')

    # Canny Edges
    axes[1, 2].imshow(edges, cmap='gray')
    axes[1, 2].set_title("6. Canny Edge Detection", fontsize=11, fontweight='bold')
    axes[1, 2].axis('off')

    plt.tight_layout()
    Path(save_features_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_features_path, dpi=200)
    plt.close()
    print(f"Saved traditional feature panel to: {save_features_path}")

    # 5. Color Histograms Demonstration
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # RGB Color Histogram
    colors = ('r', 'g', 'b')
    for i, col in enumerate(colors):
        hist = cv2.calcHist([rgb], [i], None, [256], [0, 256])
        axes[0].plot(hist, color=col, linewidth=1.5, label=f'{col.upper()} Channel')
    axes[0].set_title("RGB Color Intensity Histogram", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Pixel Intensity (0 - 255)", fontsize=11)
    axes[0].set_ylabel("Pixel Frequency", fontsize=11)
    axes[0].set_xlim([0, 256])
    axes[0].grid(True, linestyle='--', alpha=0.5)
    axes[0].legend()

    # 2D Hue-Saturation Histogram
    h_bins = 50
    s_bins = 60
    hist2d = cv2.calcHist([hsv], [0, 1], None, [h_bins, s_bins], [0, 180, 0, 256])
    im = axes[1].imshow(hist2d, interpolation='nearest', origin='lower', cmap='inferno', aspect='auto')
    axes[1].set_title("2D Hue-Saturation Histogram", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Saturation Bins", fontsize=11)
    axes[1].set_ylabel("Hue Bins", fontsize=11)
    plt.colorbar(im, ax=axes[1])

    plt.tight_layout()
    Path(save_hist_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_hist_path, dpi=200)
    plt.close()
    print(f"Saved color histogram visualization to: {save_hist_path}")

    # 6. Educational Printout: Handcrafted vs Deep Learning
    print("\n" + "=" * 70)
    print("THEORETICAL COMPARISON: HANDCRAFTED FEATURES VS. YOLO DEEP LEARNING")
    print("=" * 70)
    print("""
1. Traditional Computer Vision Approach (Handcrafted Heuristics):
   - Techniques: HSV color thresholding, Canny edge detection, optical flow, texture analysis.
   - Mechanism: A human engineer manually invents hardcoded rules (e.g., "if Hue is between 0 and 30, and Value > 180, classify as fire").
   - Severe Limitations:
     * High false positive rate: Red shirts, yellow sunset, car tail lights, or autumn leaves trigger false alarms.
     * Illumination sensitivity: Changes in sunlight, shadows, or night conditions break fixed thresholds.
     * No semantic understanding: An edge detector sees high gradients around a brick wall just like a flame.

2. Deep Learning YOLO Approach (Learned Representations):
   - Techniques: Multi-layer Convolutional Neural Networks (CNNs) + Spatial Attention.
   - Mechanism: The model automatically learns hierarchical visual features directly from data:
     * Layer 1-3: Low-level features (directional edges, color transitions, micro-textures).
     * Layer 4-8: Mid-level features (flame flickers, smoke dissipation patterns, plume shapes).
     * Deep layers: High-level semantic context (understanding that a red object is a taillight, not a fire).
   - Core Advantages:
     * End-to-end joint classification and localization in a single neural network pass.
     * Robustness against lighting variations, occlusions, and diverse environmental conditions.
""")
    print("=" * 70)

if __name__ == "__main__":
    demonstrate_traditional_features()
