import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CASE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "baseline"
    / "swin_mr"
    / "validation"
    / "Case_1"
)

IMAGE_PATH = CASE_DIR / "image.npy"
GROUND_TRUTH_PATH = CASE_DIR / "mask.npy"
PREDICTION_PATH = CASE_DIR / "prediction.npy"

OUTPUT_PATH = CASE_DIR / "prediction_visualization.png"


# ============================================================
# LOAD DATA
# ============================================================

image = np.load(IMAGE_PATH)
ground_truth = np.load(GROUND_TRUTH_PATH)
prediction = np.load(PREDICTION_PATH)

print("=" * 60)
print("PREDICTION VISUALIZATION")
print("=" * 60)

print("Image shape:", image.shape)
print("Ground Truth shape:", ground_truth.shape)
print("Prediction shape:", prediction.shape)

print("Ground Truth labels:", np.unique(ground_truth))
print("Prediction labels:", np.unique(prediction))


# ============================================================
# SELECT MIDDLE SLICE
# ============================================================

slice_index = image.shape[0] // 2

image_slice = image[slice_index]
ground_truth_slice = ground_truth[slice_index]
prediction_slice = prediction[slice_index]


# ============================================================
# CREATE VISUALIZATION
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 5))


# Original MRI
axes[0].imshow(image_slice, cmap="gray")
axes[0].set_title("MRI Image")
axes[0].axis("off")


# Ground Truth
axes[1].imshow(image_slice, cmap="gray")
axes[1].imshow(
    ground_truth_slice,
    alpha=0.5,
    vmin=0,
    vmax=4
)
axes[1].set_title("Ground Truth")
axes[1].axis("off")


# Prediction
axes[2].imshow(image_slice, cmap="gray")
axes[2].imshow(
    prediction_slice,
    alpha=0.5,
    vmin=0,
    vmax=4
)
axes[2].set_title("Swin UNETR Prediction")
axes[2].axis("off")


plt.tight_layout()

plt.savefig(
    OUTPUT_PATH,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nVisualization saved to:")
print(OUTPUT_PATH)

print("\n✅ VISUALIZATION COMPLETED")
print("=" * 60)