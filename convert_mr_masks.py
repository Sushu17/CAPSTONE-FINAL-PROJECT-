import numpy as np

from config import MR_OUTPUT, MR_TRAIN_CASES


LABEL_MAP = {
    0: 0,
    63: 1,
    126: 2,
    189: 3,
    252: 4
}


print("=" * 70)
print("CHAOS MRI MASK LABEL CONVERSION")
print("=" * 70)

successful_cases = 0
failed_cases = 0

for case_number in MR_TRAIN_CASES:

    print()
    print("-" * 60)
    print(f"Processing MR Case {case_number}")
    print("-" * 60)

    try:

        case_root = (
            MR_OUTPUT /
            f"Case_{case_number}"
        )

        sequence_folders = [
            case_root / "T1DUAL",
            case_root / "T2SPIR"
        ]

        for sequence_folder in sequence_folders:

            mask_path = sequence_folder / "mask.npy"

            if not mask_path.exists():
                print(
                    f"Mask not found: {mask_path}"
                )
                continue

            mask = np.load(mask_path)

            original_labels = np.unique(mask)

            converted_mask = np.zeros_like(
                mask,
                dtype=np.uint8
            )

            for old_label, new_label in LABEL_MAP.items():

                converted_mask[
                    mask == old_label
                ] = new_label

            new_labels = np.unique(
                converted_mask
            )

            np.save(
                mask_path,
                converted_mask
            )

            print(
                f"{sequence_folder.name:8s} | "
                f"Original: {original_labels} | "
                f"Converted: {new_labels} | "
                f"Shape: {converted_mask.shape}"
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
print("MRI MASK CONVERSION COMPLETE")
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
    "Required class labels:"
)

print(
    "[0, 1, 2, 3, 4]"
)

print("=" * 70)