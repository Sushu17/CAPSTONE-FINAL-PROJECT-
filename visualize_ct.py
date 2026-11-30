import numpy as np
import matplotlib.pyplot as plt
from config import CT_OUTPUT, CT_TRAIN_CASES

print("=" * 60)
print("CHAOS CT VISUALIZATION - ALL CASES")
print("=" * 60)

success_count = 0
failed_count = 0

for case_number in CT_TRAIN_CASES:

    try:
        case_folder = CT_OUTPUT / f"Case_{case_number}"

        ct_path = case_folder / "ct.npy"
        mask_path = case_folder / "mask.npy"

        if not ct_path.exists() or not mask_path.exists():
            print(f"Case {case_number}: FILES NOT FOUND")
            failed_count += 1
            continue

        ct = np.load(ct_path)
        mask = np.load(mask_path)

        slice_number = ct.shape[0] // 2

        image = ct[slice_number]
        ground_truth = mask[slice_number]

        output_path = case_folder / "visualization.png"

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.imshow(image, cmap="gray")
        plt.title(f"CT Image - Case {case_number}")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(image, cmap="gray")
        plt.imshow(ground_truth, alpha=0.5)
        plt.title(f"Ground Truth Mask - Case {case_number}")
        plt.axis("off")

        plt.tight_layout()

        plt.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close()

        print(
            f"Case {case_number:2d} | "
            f"Shape: {ct.shape} | "
            f"Saved: visualization.png"
        )

        success_count += 1

    except Exception as e:
        print(f"Case {case_number}: ERROR - {e}")
        failed_count += 1

print("=" * 60)
print("VISUALIZATION COMPLETE")
print("=" * 60)
print("Successful cases:", success_count)
print("Failed cases:", failed_count)
print()
print("Visualization files are saved inside:")
print(CT_OUTPUT)
print("=" * 60)