import torch
from monai.networks.nets import SwinUNETR
from pathlib import Path


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "outputs"
    / "baseline"
    / "best_model.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# CREATE MODEL
# ============================================================

def create_model():

    model = SwinUNETR(
        in_channels=1,
        out_channels=5,
        feature_size=24,
        use_checkpoint=False,
        spatial_dims=3
    )

    return model


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found:\n{MODEL_PATH}"
        )

    model = create_model()

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

        elif "state_dict" in checkpoint:

            model.load_state_dict(
                checkpoint["state_dict"]
            )

        else:

            model.load_state_dict(checkpoint)

    else:

        model.load_state_dict(checkpoint)

    model = model.to(DEVICE)

    model.eval()

    return model


# ============================================================
# MODEL INFORMATION
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("SWIN UNETR MODEL TEST")
    print("=" * 60)

    print("\nModel path:")
    print(MODEL_PATH)

    print("\nDevice:")
    print(DEVICE)

    model = load_model()

    print("\n✅ Swin UNETR loaded successfully")
    print("Input channels : 1")
    print("Output classes : 5")
    print("Input volume   : 96 × 96 × 96")

    print("=" * 60)