import numpy as np
import torch

from model import load_model
from preprocessing import preprocess_volume


# ============================================================
# CONFIGURATION
# ============================================================

ORGAN_NAMES = {
    0: "Background",
    1: "Liver",
    2: "Right Kidney",
    3: "Left Kidney",
    4: "Spleen"
}


# ============================================================
# RUN SEGMENTATION
# ============================================================

def run_segmentation(image):
    """
    Run 3D Swin UNETR segmentation on a T2-SPIR MRI volume.

    Input:
        3D NumPy array

    Output:
        prediction: 3D NumPy array
        Shape: (96, 96, 96)
        Classes: 0–4
    """

    # --------------------------------------------------------
    # PREPROCESS
    # --------------------------------------------------------

    processed_volume = preprocess_volume(
        image
    )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # CREATE MODEL INPUT
    #
    # [Depth, Height, Width]
    #          ↓
    # [Batch, Channel, Depth, Height, Width]
    # --------------------------------------------------------

    input_tensor = torch.from_numpy(
        processed_volume
    )

    input_tensor = (
        input_tensor
        .unsqueeze(0)
        .unsqueeze(0)
    )

    # --------------------------------------------------------
    # GET DEVICE FROM MODEL
    # --------------------------------------------------------

    device = next(
        model.parameters()
    ).device

    input_tensor = input_tensor.to(
        device
    )

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(
            input_tensor
        )

        prediction = torch.argmax(
            output,
            dim=1
        )

    # --------------------------------------------------------
    # CONVERT TO NUMPY
    # --------------------------------------------------------

    prediction = (
        prediction
        .squeeze(0)
        .cpu()
        .numpy()
        .astype(np.uint8)
    )

    return prediction


# ============================================================
# GET DETECTED ORGANS
# ============================================================

def get_detected_organs(prediction):
    """
    Return the organs present in the prediction.
    """

    detected_organs = []

    labels = np.unique(
        prediction
    )

    for label in labels:

        label = int(label)

        if label == 0:
            continue

        if label in ORGAN_NAMES:

            detected_organs.append(
                ORGAN_NAMES[label]
            )

    return detected_organs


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
    print("3D SWIN UNETR INFERENCE TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD TEST MRI
    # --------------------------------------------------------

    if not TEST_IMAGE_PATH.exists():

        raise FileNotFoundError(
            f"MRI volume not found:\n"
            f"{TEST_IMAGE_PATH}"
        )

    image = np.load(
        TEST_IMAGE_PATH
    )

    print("\nInput MRI")
    print("-" * 50)
    print("Shape :", image.shape)
    print("Dtype :", image.dtype)

    # --------------------------------------------------------
    # RUN SEGMENTATION
    # --------------------------------------------------------

    prediction = run_segmentation(
        image
    )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print("\nPrediction")
    print("-" * 50)
    print("Shape :", prediction.shape)
    print("Dtype :", prediction.dtype)
    print(
        "Labels:",
        np.unique(prediction)
    )

    # --------------------------------------------------------
    # DETECTED ORGANS
    # --------------------------------------------------------

    detected_organs = (
        get_detected_organs(
            prediction
        )
    )

    print("\nDetected organs")
    print("-" * 50)

    if detected_organs:

        for organ in detected_organs:

            print("✓", organ)

    else:

        print("No organs detected")

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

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
    print("✅ INFERENCE TEST PASSED")
    print("=" * 70)