import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# ORGAN INFORMATION
# ============================================================

ORGAN_NAMES = {
    1: "Liver",
    2: "Right Kidney",
    3: "Left Kidney",
    4: "Spleen"
}


# ============================================================
# GET SLICE
# ============================================================

def get_slice(volume, slice_index):
    """
    Extract one axial slice from a 3D volume.
    """

    if volume.ndim != 3:
        raise ValueError(
            "Volume must be a 3D NumPy array."
        )

    if not 0 <= slice_index < volume.shape[0]:
        raise ValueError(
            f"Slice index must be between "
            f"0 and {volume.shape[0] - 1}."
        )

    return volume[slice_index]


# ============================================================
# CREATE SEGMENTATION OVERLAY
# ============================================================

def create_overlay(
    image_slice,
    prediction_slice,
    alpha=0.45
):
    """
    Create MRI + segmentation overlay.

    Background = transparent
    Classes 1–4 = segmentation regions
    """

    image_slice = np.asarray(
        image_slice,
        dtype=np.float32
    )

    prediction_slice = np.asarray(
        prediction_slice,
        dtype=np.uint8
    )

    if image_slice.shape != prediction_slice.shape:
        raise ValueError(
            "MRI slice and prediction slice "
            "must have the same shape."
        )

    # Normalize MRI for display
    image_min = image_slice.min()
    image_max = image_slice.max()

    if image_max > image_min:

        normalized = (
            image_slice - image_min
        ) / (
            image_max - image_min
        )

    else:

        normalized = np.zeros_like(
            image_slice
        )

    # Create RGB MRI
    rgb_image = np.stack(
        [
            normalized,
            normalized,
            normalized
        ],
        axis=-1
    )

    # Organ display colors
    organ_colors = {
        1: np.array([1.0, 0.0, 0.0]),   # Liver
        2: np.array([0.0, 1.0, 0.0]),   # Right Kidney
        3: np.array([0.0, 0.0, 1.0]),   # Left Kidney
        4: np.array([1.0, 1.0, 0.0])    # Spleen
    }

    overlay = rgb_image.copy()

    for label, color in organ_colors.items():

        mask = (
            prediction_slice == label
        )

        if np.any(mask):

            overlay[mask] = (
                (1 - alpha)
                * rgb_image[mask]
                + alpha
                * color
            )

    return overlay


# ============================================================
# CREATE VISUALIZATION
# ============================================================

def create_visualization(
    image,
    prediction,
    slice_index=None
):
    """
    Create three-panel visualization:

    1. Original MRI
    2. Segmentation mask
    3. MRI + segmentation overlay
    """

    if image.ndim != 3:
        raise ValueError(
            "MRI volume must be 3D."
        )

    if prediction.ndim != 3:
        raise ValueError(
            "Prediction must be 3D."
        )

    if image.shape != prediction.shape:
        raise ValueError(
            "MRI volume and prediction "
            "must have the same shape."
        )

    if slice_index is None:

        slice_index = image.shape[0] // 2

    image_slice = get_slice(
        image,
        slice_index
    )

    prediction_slice = get_slice(
        prediction,
        slice_index
    )

    overlay = create_overlay(
        image_slice,
        prediction_slice
    )

    # --------------------------------------------------------
    # FIGURE
    # --------------------------------------------------------

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5)
    )

    # --------------------------------------------------------
    # ORIGINAL MRI
    # --------------------------------------------------------

    axes[0].imshow(
        image_slice,
        cmap="gray"
    )

    axes[0].set_title(
        "Original T2-SPIR MRI"
    )

    axes[0].axis("off")

    # --------------------------------------------------------
    # SEGMENTATION
    # --------------------------------------------------------

    axes[1].imshow(
        prediction_slice,
        vmin=0,
        vmax=4
    )

    axes[1].set_title(
        "3D Swin UNETR Segmentation"
    )

    axes[1].axis("off")

    # --------------------------------------------------------
    # OVERLAY
    # --------------------------------------------------------

    axes[2].imshow(
        overlay
    )

    axes[2].set_title(
        "MRI + Segmentation Overlay"
    )

    axes[2].axis("off")

    figure.suptitle(
        f"Slice {slice_index + 1} / {image.shape[0]}",
        fontsize=14
    )

    figure.tight_layout()

    return figure


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    from pathlib import Path

    PROJECT_ROOT = (
        Path(__file__).resolve().parent.parent
    )

    IMAGE_PATH = (
        PROJECT_ROOT
        / "outputs"
        / "MR"
        / "Case_1"
        / "T2SPIR"
        / "t2spir.npy"
    )

    PREDICTION_PATH = (
        PROJECT_ROOT
        / "outputs"
        / "baseline"
        / "swin_mr"
        / "validation"
        / "Case_1"
        / "end_to_end_prediction.npy"
    )

    OUTPUT_PATH = (
        PROJECT_ROOT
        / "outputs"
        / "baseline"
        / "evaluation"
        / "ui_visualization_test.png"
    )

    print("=" * 70)
    print("VISUALIZATION TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD MRI
    # --------------------------------------------------------

    image = np.load(
        IMAGE_PATH
    )

    print("\nMRI volume")
    print("-" * 50)
    print("Shape :", image.shape)
    print("Dtype :", image.dtype)

    # --------------------------------------------------------
    # LOAD PREDICTION
    # --------------------------------------------------------

    prediction = np.load(
        PREDICTION_PATH
    )

    print("\nPrediction")
    print("-" * 50)
    print("Shape :", prediction.shape)
    print("Dtype :", prediction.dtype)
    print(
        "Labels:",
        np.unique(prediction)
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # The original MRI is 36 slices while the prediction
    # is 96 slices.
    #
    # For this standalone visualization test, use the
    # preprocessed 96³ MRI instead.
    # --------------------------------------------------------

    from preprocessing import preprocess_volume

    processed_image = preprocess_volume(
        image
    )

    print("\nProcessed MRI")
    print("-" * 50)
    print(
        "Shape :",
        processed_image.shape
    )

    # --------------------------------------------------------
    # CREATE FIGURE
    # --------------------------------------------------------

    figure = create_visualization(
        processed_image,
        prediction
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    figure.savefig(
        OUTPUT_PATH,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(
        figure
    )

    print("\nVisualization saved to:")
    print(OUTPUT_PATH)

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    assert processed_image.shape == (
        96,
        96,
        96
    )

    assert prediction.shape == (
        96,
        96,
        96
    )

    assert set(
        np.unique(prediction)
    ).issubset({
        0, 1, 2, 3, 4
    })

    print("\n" + "=" * 70)
    print("✅ VISUALIZATION TEST PASSED")
    print("=" * 70)