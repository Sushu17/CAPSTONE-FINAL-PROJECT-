import torch
import numpy as np
from pathlib import Path
from monai.networks.nets import SwinUNETR


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "baseline"
    / "best_model.pth"
)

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
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


print("=" * 70)
print("3D SWIN UNETR - COMPLETE MODEL EVALUATION")
print("=" * 70)

print("Device:", device)
print("Model:", MODEL_PATH)
print("Validation cases:", len(VALIDATION_CASES))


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
# METRIC FUNCTIONS
# ============================================================

def calculate_dice(pred, target, class_id):
    pred_class = pred == class_id
    target_class = target == class_id

    intersection = np.logical_and(
        pred_class,
        target_class
    ).sum()

    pred_sum = pred_class.sum()
    target_sum = target_class.sum()

    if pred_sum == 0 and target_sum == 0:
        return 1.0

    dice = (
        2.0 * intersection
        / (pred_sum + target_sum + 1e-8)
    )

    return dice


def calculate_iou(pred, target, class_id):
    pred_class = pred == class_id
    target_class = target == class_id

    intersection = np.logical_and(
        pred_class,
        target_class
    ).sum()

    union = np.logical_or(
        pred_class,
        target_class
    ).sum()

    if union == 0:
        return 1.0

    iou = intersection / (union + 1e-8)

    return iou


# ============================================================
# STORAGE
# ============================================================

all_case_results = []

all_class_dice = {
    1: [],
    2: [],
    3: [],
    4: []
}

all_class_iou = {
    1: [],
    2: [],
    3: [],
    4: []
}

all_mean_dice = []
all_mean_iou = []


# ============================================================
# EVALUATE EACH CASE
# ============================================================

for case_name in VALIDATION_CASES:

    print("\n" + "-" * 70)
    print("Evaluating:", case_name)
    print("-" * 70)

    case_dir = VALIDATION_DIR / case_name

    image_path = case_dir / "image.npy"
    mask_path = case_dir / "mask.npy"
    prediction_path = case_dir / "prediction.npy"

    image = np.load(image_path).astype(np.float32)
    ground_truth = np.load(mask_path).astype(np.uint8)

    print("Image shape:", image.shape)
    print("Ground truth shape:", ground_truth.shape)

    # --------------------------------------------------------
    # CREATE MODEL INPUT
    # --------------------------------------------------------

    image_tensor = torch.from_numpy(image)

    image_tensor = image_tensor.unsqueeze(0)
    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(device)

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    with torch.no_grad():
        output = model(image_tensor)

    prediction = torch.argmax(
        output,
        dim=1
    )

    prediction = (
        prediction
        .squeeze(0)
        .cpu()
        .numpy()
        .astype(np.uint8)
    )

    # --------------------------------------------------------
    # SAVE PREDICTION
    # --------------------------------------------------------

    np.save(
        prediction_path,
        prediction
    )

    print("Prediction shape:", prediction.shape)
    print("Prediction labels:", np.unique(prediction))

    # --------------------------------------------------------
    # CLASS-WISE METRICS
    # --------------------------------------------------------

    case_dice = []
    case_iou = []

    print("\nClass-wise results:")

    for class_id in range(1, 5):

        dice = calculate_dice(
            prediction,
            ground_truth,
            class_id
        )

        iou = calculate_iou(
            prediction,
            ground_truth,
            class_id
        )

        case_dice.append(dice)
        case_iou.append(iou)

        all_class_dice[class_id].append(dice)
        all_class_iou[class_id].append(iou)

        print(
            f"Class {class_id}: "
            f"Dice = {dice:.4f}, "
            f"IoU = {iou:.4f}"
        )

    # --------------------------------------------------------
    # MEAN METRICS FOR CASE
    # --------------------------------------------------------

    mean_dice = np.mean(case_dice)
    mean_iou = np.mean(case_iou)

    all_mean_dice.append(mean_dice)
    all_mean_iou.append(mean_iou)

    print(
        f"\nMean Dice: {mean_dice:.4f}"
    )

    print(
        f"Mean IoU : {mean_iou:.4f}"
    )

    all_case_results.append(
        [
            case_name,
            mean_dice,
            mean_iou
        ]
    )


# ============================================================
# OVERALL RESULTS
# ============================================================

overall_mean_dice = np.mean(all_mean_dice)
overall_mean_iou = np.mean(all_mean_iou)


print("\n")
print("=" * 70)
print("FINAL EVALUATION RESULTS")
print("=" * 70)

print("\nCase-wise Results")
print("-" * 70)

print(
    f"{'Case':<15}"
    f"{'Mean Dice':<20}"
    f"{'Mean IoU':<20}"
)

print("-" * 70)

for result in all_case_results:

    case_name = result[0]
    dice = result[1]
    iou = result[2]

    print(
        f"{case_name:<15}"
        f"{dice:<20.4f}"
        f"{iou:<20.4f}"
    )


print("-" * 70)

print(
    f"{'OVERALL':<15}"
    f"{overall_mean_dice:<20.4f}"
    f"{overall_mean_iou:<20.4f}"
)


# ============================================================
# OVERALL CLASS-WISE RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("OVERALL CLASS-WISE RESULTS")
print("=" * 70)

print(
    f"{'Class':<15}"
    f"{'Mean Dice':<20}"
    f"{'Mean IoU':<20}"
)

print("-" * 70)

for class_id in range(1, 5):

    class_mean_dice = np.mean(
        all_class_dice[class_id]
    )

    class_mean_iou = np.mean(
        all_class_iou[class_id]
    )

    print(
        f"{class_id:<15}"
        f"{class_mean_dice:<20.4f}"
        f"{class_mean_iou:<20.4f}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

results_file = OUTPUT_DIR / "evaluation_results.txt"

with open(results_file, "w") as file:

    file.write(
        "3D SWIN UNETR EVALUATION RESULTS\n"
    )

    file.write("=" * 60 + "\n\n")

    file.write(
        f"Overall Mean Dice: "
        f"{overall_mean_dice:.6f}\n"
    )

    file.write(
        f"Overall Mean IoU: "
        f"{overall_mean_iou:.6f}\n\n"
    )

    file.write(
        "Case-wise Results\n"
    )

    file.write("-" * 60 + "\n")

    for result in all_case_results:

        file.write(
            f"{result[0]} | "
            f"Dice: {result[1]:.6f} | "
            f"IoU: {result[2]:.6f}\n"
        )

    file.write("\nClass-wise Results\n")
    file.write("-" * 60 + "\n")

    for class_id in range(1, 5):

        class_mean_dice = np.mean(
            all_class_dice[class_id]
        )

        class_mean_iou = np.mean(
            all_class_iou[class_id]
        )

        file.write(
            f"Class {class_id} | "
            f"Dice: {class_mean_dice:.6f} | "
            f"IoU: {class_mean_iou:.6f}\n"
        )


print("\nResults saved to:")
print(results_file)

print("\n")
print("=" * 70)
print("✅ COMPLETE EVALUATION FINISHED")
print("=" * 70)