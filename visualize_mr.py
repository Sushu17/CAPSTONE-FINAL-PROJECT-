import numpy as np
import matplotlib.pyplot as plt

from config import MR_OUTPUT, MR_TRAIN_CASES


print("=" * 70)
print("CHAOS MRI VISUALIZATION - ALL CASES")
print("=" * 70)

successful_cases = 0
failed_cases = 0


for case_number in MR_TRAIN_CASES:

    print()
    print("-" * 60)
    print(f"Processing MR Case {case_number}")
    print("-" * 60)

    try:

        case_root = MR_OUTPUT / f"Case_{case_number}"

        sequences = [
            ("T1DUAL", "inphase"),
            ("T1DUAL", "outphase"),
            ("T2SPIR", "t2spir")
        ]

        for sequence_folder, image_name in sequences:

            image_path = (
                case_root /
                sequence_folder /
                f"{image_name}.npy"
            )

            mask_path = (
                case_root /
                sequence_folder /
                "mask.npy"
            )

            if not image_path.exists():
                print(f"Image not found: {image_path}")
                continue

            if not mask_path.exists():
                print(f"Mask not found: {mask_path}")
                continue

            image = np.load(image_path)
            mask = np.load(mask_path)

            slice_number = image.shape[0] // 2

            image_slice = image[slice_number]
            mask_slice = mask[slice_number]

            output_path = (
                case_root /
                sequence_folder /
                f"{image_name}_visualization.png"
            )

            plt.figure(figsize=(15, 5))

            plt.subplot(1, 3, 1)

            plt.imshow(
                image_slice,
                cmap="gray"
            )

            plt.title(
                f"{image_name.upper()} - Case {case_number}"
            )

            plt.axis("off")


            plt.subplot(1, 3, 2)

            plt.imshow(
                mask_slice,
                cmap="nipy_spectral",
                vmin=0,
                vmax=4
            )

            plt.title(
                "Ground Truth Mask"
            )

            plt.axis("off")


            plt.subplot(1, 3, 3)

            plt.imshow(
                image_slice,
                cmap="gray"
            )

            plt.imshow(
                mask_slice,
                cmap="nipy_spectral",
                alpha=0.5,
                vmin=0,
                vmax=4
            )

            plt.title(
                "MRI + Ground Truth Overlay"
            )

            plt.axis("off")

            plt.tight_layout()

            plt.savefig(
                output_path,
                dpi=150,
                bbox_inches="tight"
            )

            plt.close()

            print(
                f"{sequence_folder}/{image_name} | "
                f"Shape: {image.shape} | "
                f"Slice: {slice_number} | "
                f"Labels: {np.unique(mask)} | "
                f"Saved: {output_path.name}"
            )


        successful_cases += 1

    except Exception as e:

        failed_cases += 1

        print(
            f"Case {case_number}: FAILED"
        )

        print(
            f"Error: {e}"
        )


print()
print("=" * 70)
print("MRI VISUALIZATION COMPLETE")
print("=" * 70)

print(
    "Successful cases:",
    successful_cases
)

print(
    "Failed cases:",
    failed_cases
)

print()
print(
    "Visualization files are saved inside:"
)

print(
    MR_OUTPUT
)

print("=" * 70)