import torch
import numpy as np
from pathlib import Path
from monai.networks.nets import SwinUNETR


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "outputs" / "baseline" / "best_model.pth"

TEST_IMAGE = (
    PROJECT_ROOT
    / "outputs"
    / "baseline"
    / "swin_mr"
    / "validation"
    / "Case_1"
    / "image.npy"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "baseline"
    / "swin_mr"
    / "validation"
    / "Case_1"
    / "prediction.npy"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("3D SWIN UNETR INFERENCE TEST")
print("=" * 60)

print("Device:", device)


# ============================================================
# CHECK FILES
# ============================================================

print("\nModel path:")
print(MODEL_PATH)

print("\nTest image:")
print(TEST_IMAGE)

if not MODEL_PATH.exists():
    print("\n❌ Model file not found!")
    raise SystemExit

if not TEST_IMAGE.exists():
    print("\n❌ Test image not found!")
    raise SystemExit


# ============================================================
# LOAD MODEL
# ============================================================

model = SwinUNETR(
    in_channels=1,
    out_channels=5,
    feature_size=24,
    use_checkpoint=False,
    spatial_dims=3
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model = model.to(device)
model.eval()

print("\n✅ Model loaded successfully")


# ============================================================
# LOAD IMAGE
# ============================================================

image = np.load(TEST_IMAGE).astype(np.float32)

print("\nInput image shape:", image.shape)
print("Input image dtype:", image.dtype)
print("Input image min:", image.min())
print("Input image max:", image.max())


# ============================================================
# CONVERT TO TORCH
# ============================================================

image_tensor = torch.from_numpy(image)

image_tensor = image_tensor.unsqueeze(0)
image_tensor = image_tensor.unsqueeze(0)

image_tensor = image_tensor.to(device)

print("\nModel input shape:", image_tensor.shape)


# ============================================================
# INFERENCE
# ============================================================

with torch.no_grad():
    output = model(image_tensor)

print("\nRaw model output shape:", output.shape)


# ============================================================
# PREDICT CLASS
# ============================================================

prediction = torch.argmax(output, dim=1)

prediction = prediction.squeeze(0).cpu().numpy().astype(np.uint8)

print("Prediction shape:", prediction.shape)
print("Prediction dtype:", prediction.dtype)
print("Predicted labels:", np.unique(prediction))


# ============================================================
# SAVE PREDICTION
# ============================================================

np.save(OUTPUT_PATH, prediction)

print("\nPrediction saved to:")
print(OUTPUT_PATH)


# ============================================================
# FINAL CHECK
# ============================================================

expected_shape = (96, 96, 96)

if prediction.shape == expected_shape:
    print("\n✅ INFERENCE TEST PASSED")
else:
    print("\n❌ SHAPE MISMATCH")

if set(np.unique(prediction)).issubset({0, 1, 2, 3, 4}):
    print("✅ Prediction contains valid classes 0-4")
else:
    print("❌ Invalid class detected")

print("=" * 60)