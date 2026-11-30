import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from pathlib import Path
from matplotlib.patches import Patch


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
# ORGAN LABELS
# ============================================================

ORGAN_NAMES = {
    1: "Liver",
    2: "Right Kidney",
    3: "Left Kidney",
    4: "Spleen"
}


# ============================================================
# ORGAN COLORS
# ============================================================

ORGAN_COLORS = [
    "red",
    "blue",
    "green",
    "yellow"
]

ORGAN_CMAP = ListedColormap(
    ["black"] + ORGAN_COLORS
)


# ============================================================
# LEGEND
# ============================================================

legend_elements = [
    Patch(
        facecolor=ORGAN_COLORS[0],
        label="Liver"
    ),
    Patch(
        facecolor=ORGAN_COLORS[1],
        label="Right Kidney"
    ),
    Patch(
        facecolor=ORGAN_COLORS[2],
        label="Left Kidney"
    ),
    Patch(
        facecolor=ORGAN_COLORS[3],
        label="Spleen"
    )
]


# ============================================================
# PROCESS CASES
# ============================================================

print("=" * 70)
print("ORGAN-WISE SEGMENTATION VISUALIZATION")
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
        figsize=(18, 6)
    )

    # --------------------------------------------------------
    # ORIGINAL MRI
    # --------------------------------------------------------

    axes[0].imshow(
        image_slice,
        cmap="gray"
    )

    axes[0].set_title(
        f"{case_name}\nOriginal MRI"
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
        cmap=ORGAN_CMAP,
        alpha=0.55,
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
        cmap=ORGAN_CMAP,
        alpha=0.55,
        vmin=0,
        vmax=4
    )

    axes[2].set_title(
        "3D Swin UNETR Prediction"
    )

    axes[2].axis("off")

    # --------------------------------------------------------
    # ADD ORGAN LEGEND
    # --------------------------------------------------------

    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.02)
    )

    plt.tight_layout(
        rect=[0, 0.08, 1, 1]
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    output_path = (
        OUTPUT_DIR
        / f"{case_name}_organ_visualization.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Saved:",
        output_path
    )


print("\n" + "=" * 70)
print("✅ ORGAN-WISE VISUALIZATION COMPLETED")
print("=" * 70)

print("\nOutput folder:")
print(OUTPUT_DIR)