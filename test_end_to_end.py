import numpy as np
import torch
from pathlib import Path
from monai.networks.nets import SwinUNETR
import cv2


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

IMAGE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "MR"
    / "Case_1"
    / "T2SPIR"
    / "t2spir.npy"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "baseline"
    / "best_model.pth"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "baseline"
    / "swin_mr"
    / "validation"
    / "Case_1"
    / "end_to_end_prediction.npy"
)


# ============================================================
# CONFIGURATION
# ============================================================

TARGET_SIZE = 96

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("3D SWIN UNETR END-TO-END INFERENCE TEST")
print("=" * 70)

print("\nDevice:", device)


# ============================================================
# CHECK INPUT FILE
# ============================================================

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"\nMRI image not found:\n{IMAGE_PATH}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"\nModel not found:\n{MODEL_PATH}"
    )


# ============================================================
# LOAD ORIGINAL T2-SPIR VOLUME
# ============================================================

image = np.load(IMAGE_PATH)

print("\nOriginal T2-SPIR volume")
print("-" * 50)
print("Shape:", image.shape)
print("Dtype:", image.dtype)
print("Min:", image.min())
print("Max:", image.max())


# ============================================================
# VALIDATE ORIGINAL INPUT
# ============================================================

if image.ndim != 3:
    raise ValueError(
        f"Expected 3D MRI volume, got shape: {image.shape}"
    )

if image.dtype != np.float32:
    image = image.astype(np.float32)


# ============================================================
# RESIZE EACH 2D SLICE
#
# Same logic used in prepare_swin_data.py
# ============================================================

resized_slices = []

for slice_image in image:

    resized = cv2.resize(
        slice_image,
        (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    resized_slices.append(resized)


image_96 = np.stack(
    resized_slices,
    axis=0
)


# ============================================================
# RESAMPLE DEPTH TO 96
# ============================================================

old_depth = image_96.shape[0]

depth_indices = np.linspace(
    0,
    old_depth - 1,
    TARGET_SIZE
)

depth_resampled = []

for index in depth_indices:

    lower = int(np.floor(index))
    upper = int(np.ceil(index))

    if lower == upper:

        slice_image = image_96[lower]

    else:

        weight = index - lower

        slice_image = (
            image_96[lower] * (1 - weight)
            + image_96[upper] * weight
        )

    depth_resampled.append(slice_image)


image_96 = np.stack(
    depth_resampled,
    axis=0
).astype(np.float32)


# ============================================================
# PREPROCESSED INPUT INFORMATION
# ============================================================

print("\nAfter preprocessing")
print("-" * 50)
print("Shape:", image_96.shape)
print("Dtype:", image_96.dtype)
print("Min:", image_96.min())
print("Max:", image_96.max())


# ============================================================
# VALIDATE PREPROCESSED INPUT
# ============================================================

if image_96.shape != (96, 96, 96):

    raise ValueError(
        f"Expected (96, 96, 96), got {image_96.shape}"
    )


# ============================================================
# CREATE 3D SWIN UNETR
# ============================================================

model = SwinUNETR(
    in_channels=1,
    out_channels=5,
    feature_size=24,
    use_checkpoint=False,
    spatial_dims=3
)


# ============================================================
# LOAD TRAINED CHECKPOINT
# ============================================================

print("\nLoading trained model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)


# ============================================================
# HANDLE TRAINING CHECKPOINT
# ============================================================

if isinstance(checkpoint, dict):

    if "model_state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        print("\nCheckpoint information")
        print("-" * 50)
        print(
            "Saved epoch:",
            checkpoint.get("epoch")
        )
        print(
            "Validation Dice:",
            checkpoint.get("val_dice")
        )

    elif "state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint["state_dict"]
        )

        print("\nModel state_dict loaded")

    else:

        model.load_state_dict(checkpoint)

        print("\nDirect model state_dict loaded")

else:

    model.load_state_dict(checkpoint)

    print("\nDirect model state_dict loaded")


# ============================================================
# MOVE MODEL TO DEVICE
# ============================================================

model = model.to(device)

model.eval()

print("\n✅ Trained Swin UNETR model loaded")


# ============================================================
# PREPARE MODEL INPUT
#
# Shape:
# [Batch, Channel, Depth, Height, Width]
# [1, 1, 96, 96, 96]
# ============================================================

input_tensor = torch.from_numpy(
    image_96
).unsqueeze(0).unsqueeze(0)

input_tensor = input_tensor.to(device)


print("\nModel input shape:")
print(input_tensor.shape)


# ============================================================
# RUN INFERENCE
# ============================================================

print("\nRunning inference...")

with torch.no_grad():

    output = model(input_tensor)

    prediction = torch.argmax(
        output,
        dim=1
    )


# ============================================================
# CONVERT PREDICTION TO NUMPY
# ============================================================

prediction = (
    prediction
    .squeeze(0)
    .cpu()
    .numpy()
    .astype(np.uint8)
)


# ============================================================
# OUTPUT INFORMATION
# ============================================================

print("\nModel output shape:")
print(output.shape)

print("\nPrediction shape:")
print(prediction.shape)

print("\nPrediction dtype:")
print(prediction.dtype)

print("\nPredicted labels:")
print(np.unique(prediction))


# ============================================================
# COUNT EACH PREDICTED CLASS
# ============================================================

print("\nPredicted voxel counts")
print("-" * 50)

for class_id in range(5):

    count = np.sum(
        prediction == class_id
    )

    print(
        f"Class {class_id}: {count}"
    )


# ============================================================
# SAVE PREDICTION
# ============================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

np.save(
    OUTPUT_PATH,
    prediction
)


print("\nPrediction saved to:")
print(OUTPUT_PATH)


# ============================================================
# FINAL VALIDATION
# ============================================================

assert prediction.shape == (
    96,
    96,
    96
)

predicted_labels = set(
    np.unique(prediction)
)

if not predicted_labels.issubset(
    {0, 1, 2, 3, 4}
):

    raise ValueError(
        f"Invalid prediction labels: {predicted_labels}"
    )


# ============================================================
# ORGAN LABELS
# ============================================================

organ_names = {
    0: "Background",
    1: "Liver",
    2: "Right Kidney",
    3: "Left Kidney",
    4: "Spleen"
}


print("\nPredicted classes")
print("-" * 50)

for class_id in sorted(predicted_labels):

    print(
        f"Class {class_id}: "
        f"{organ_names[class_id]}"
    )


# ============================================================
# SUCCESS
# ============================================================

print("\n" + "=" * 70)
print("✅ END-TO-END INFERENCE TEST PASSED")
print("=" * 70)

print("\nPipeline verified:")

print("Original T2-SPIR")
print("      ↓")
print("36 × 256 × 256")
print("      ↓")
print("Preprocessing")
print("      ↓")
print("96 × 96 × 96")
print("      ↓")
print("3D Swin UNETR")
print("      ↓")
print("5-Class Prediction")
print("      ↓")
print("Prediction saved successfully")

print("=" * 70)