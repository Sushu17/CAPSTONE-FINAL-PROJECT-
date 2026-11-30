import numpy as np
import cv2


# ============================================================
# CONFIGURATION
# ============================================================

TARGET_SIZE = 96


# ============================================================
# PREPROCESS T2-SPIR VOLUME
# ============================================================

def preprocess_volume(image):
    """
    Convert a T2-SPIR MRI volume into the
    96 × 96 × 96 format expected by Swin UNETR.

    Input:
        3D numpy array
        Shape: (Depth, Height, Width)

    Output:
        3D numpy array
        Shape: (96, 96, 96)
        Dtype: float32
    """

    # --------------------------------------------------------
    # VALIDATE INPUT
    # --------------------------------------------------------

    if not isinstance(image, np.ndarray):
        raise TypeError(
            "Input must be a NumPy array."
        )

    if image.ndim != 3:
        raise ValueError(
            f"Expected a 3D MRI volume, got shape {image.shape}"
        )

    # --------------------------------------------------------
    # CONVERT TO FLOAT32
    # --------------------------------------------------------

    image = image.astype(
        np.float32
    )

    # --------------------------------------------------------
    # NORMALIZE IF NECESSARY
    #
    # Training data is already normalized to 0–1.
    # If uploaded data is outside this range,
    # normalize it safely.
    # --------------------------------------------------------

    min_value = image.min()
    max_value = image.max()

    if max_value > min_value:

        if min_value < 0.0 or max_value > 1.0:

            image = (
                image - min_value
            ) / (
                max_value - min_value
            )

    else:

        image = np.zeros_like(
            image,
            dtype=np.float32
        )

    # --------------------------------------------------------
    # RESIZE EACH 2D SLICE
    #
    # 256 × 256 → 96 × 96
    # --------------------------------------------------------

    resized_slices = []

    for slice_image in image:

        resized = cv2.resize(
            slice_image,
            (TARGET_SIZE, TARGET_SIZE),
            interpolation=cv2.INTER_LINEAR
        )

        resized_slices.append(
            resized
        )

    image_resized = np.stack(
        resized_slices,
        axis=0
    )

    # --------------------------------------------------------
    # RESAMPLE DEPTH
    #
    # Original depth → 96
    # --------------------------------------------------------

    old_depth = image_resized.shape[0]

    if old_depth == TARGET_SIZE:

        output = image_resized

    else:

        depth_indices = np.linspace(
            0,
            old_depth - 1,
            TARGET_SIZE
        )

        depth_resampled = []

        for index in depth_indices:

            lower = int(
                np.floor(index)
            )

            upper = int(
                np.ceil(index)
            )

            if lower == upper:

                slice_image = (
                    image_resized[lower]
                )

            else:

                weight = (
                    index - lower
                )

                slice_image = (
                    image_resized[lower]
                    * (1 - weight)
                    +
                    image_resized[upper]
                    * weight
                )

            depth_resampled.append(
                slice_image
            )

        output = np.stack(
            depth_resampled,
            axis=0
        )

    # --------------------------------------------------------
    # FINAL FORMAT
    # --------------------------------------------------------

    output = output.astype(
        np.float32
    )

    return output


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    from pathlib import Path

    PROJECT_ROOT = (
        Path(__file__).resolve().parent.parent
    )

    TEST_IMAGE_PATH = (
        PROJECT_ROOT
        / "outputs"
        / "MR"
        / "Case_1"
        / "T2SPIR"
        / "t2spir.npy"
    )

    print("=" * 70)
    print("T2-SPIR PREPROCESSING TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD TEST VOLUME
    # --------------------------------------------------------

    if not TEST_IMAGE_PATH.exists():

        raise FileNotFoundError(
            f"Test MRI volume not found:\n"
            f"{TEST_IMAGE_PATH}"
        )

    image = np.load(
        TEST_IMAGE_PATH
    )

    print("\nOriginal volume")
    print("-" * 50)
    print("Shape :", image.shape)
    print("Dtype :", image.dtype)
    print("Min   :", image.min())
    print("Max   :", image.max())

    # --------------------------------------------------------
    # PREPROCESS
    # --------------------------------------------------------

    processed = preprocess_volume(
        image
    )

    print("\nProcessed volume")
    print("-" * 50)
    print("Shape :", processed.shape)
    print("Dtype :", processed.dtype)
    print("Min   :", processed.min())
    print("Max   :", processed.max())

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    assert processed.shape == (
        96,
        96,
        96
    )

    assert processed.dtype == np.float32

    assert np.isfinite(
        processed
    ).all()

    assert processed.min() >= 0.0

    assert processed.max() <= 1.0

    print("\n" + "=" * 70)
    print("✅ PREPROCESSING TEST PASSED")
    print("=" * 70)