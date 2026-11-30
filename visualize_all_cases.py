import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

VALIDATION_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "baseline"
    / "swin_mr"
    / "validation"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "baseline"
    / "evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# VALIDATION CASES
# ============================================================

VALIDATION_CASES = [
    "Case_1",
    "Case_5",
    "Case_15",
    "Case_19"
]


# ============================================================
# PROCESS EACH CASE
# ============================================================

print("=" * 70)
print("FINAL VALIDATION VISUALIZATION")
print("=" * 70)

for case_name in VALIDATION_CASES:

    print("\nProcessing:", case_name)

    case_dir = VALIDATION_DIR / case_name

    image_path = case_dir / "image.npy"
    ground_truth_path = case_dir / "mask.npy"
    prediction_path = case_dir / "prediction.npy"

    image = np.load(image_path)
    ground_truth = np.load(ground_truth_path)
    prediction = np.load(prediction_path)

    print("Image shape:", image.shape)
    print("Ground Truth shape:", ground_truth.shape)
    print("Prediction shape:", prediction.shape)

    # --------------------------------------------------------
    # SELECT MIDDLE SLICE
    # --------------------------------------------------------

    slice_index = image.shape[0] // 2

    image_slice = image[slice_index]
    ground_truth_slice = ground_truth[slice_index]
    prediction_slice = prediction[slice_index]

    # --------------------------------------------------------
    # CREATE FIGURE
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5)
    )

    # --------------------------------------------------------
    # MRI IMAGE
    # --------------------------------------------------------

    axes[0].imshow(
        image_slice,
        cmap="gray"
    )

    axes[0].set_title(
        f"{case_name} - MRI Image"
    )

    axes[0].axis("off")

    # --------------------------------------------------------
    # GROUND TRUTH
    # --------------------------------------------------------

    axes[1].imshow(
        image_slice,
        cmap="gray"
    )

    axes[1].imshow(
        ground_truth_slice,
        alpha=0.5,
        vmin=0,
        vmax=4
    )

    axes[1].set_title(
        "Ground Truth"
    )

    axes[1].axis("off")

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    axes[2].imshow(
        image_slice,
        cmap="gray"
    )

    axes[2].imshow(
        prediction_slice,
        alpha=0.5,
        vmin=0,
        vmax=4
    )

    axes[2].set_title(
        "3D Swin UNETR Prediction"
    )

    axes[2].axis("off")

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    output_path = (
        OUTPUT_DIR
        / f"{case_name}_visualization.png"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("✅ ALL VALIDATION VISUALIZATIONS COMPLETED")
print("=" * 70)

print("\nOutput folder:")
print(OUTPUT_DIR)