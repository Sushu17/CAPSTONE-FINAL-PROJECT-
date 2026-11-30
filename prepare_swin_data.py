import json
import numpy as np
import cv2

from config import MR_OUTPUT, BASELINE_OUTPUT


TARGET_DEPTH = 96
TARGET_HEIGHT = 96
TARGET_WIDTH = 96

INPUT_SIZE = (TARGET_HEIGHT, TARGET_WIDTH)


def resize_slice(image):
    return cv2.resize(
        image,
        INPUT_SIZE,
        interpolation=cv2.INTER_LINEAR
    )


def resize_mask(mask):
    return cv2.resize(
        mask,
        INPUT_SIZE,
        interpolation=cv2.INTER_NEAREST
    )


def resize_volume(volume, is_mask=False):

    resized_slices = []

    for slice_image in volume:

        if is_mask:
            resized = resize_mask(slice_image)
        else:
            resized = resize_slice(slice_image)

        resized_slices.append(resized)

    return np.stack(
        resized_slices,
        axis=0
    )


def resize_depth(volume, target_depth, is_mask=False):

    current_depth = volume.shape[0]

    if current_depth == target_depth:
        return volume

    depth_indices = np.linspace(
        0,
        current_depth - 1,
        target_depth
    )

    output = []

    for index in depth_indices:

        lower = int(np.floor(index))
        upper = int(np.ceil(index))

        if lower == upper:
            slice_image = volume[lower]

        else:

            alpha = index - lower

            if is_mask:

                if alpha < 0.5:
                    slice_image = volume[lower]
                else:
                    slice_image = volume[upper]

            else:

                slice_image = (
                    (1 - alpha) * volume[lower]
                    +
                    alpha * volume[upper]
                )

        output.append(slice_image)

    return np.stack(
        output,
        axis=0
    )


def prepare_volume(image, mask):

    image = resize_volume(
        image,
        is_mask=False
    )

    mask = resize_volume(
        mask,
        is_mask=True
    )

    image = resize_depth(
        image,
        TARGET_DEPTH,
        is_mask=False
    )

    mask = resize_depth(
        mask,
        TARGET_DEPTH,
        is_mask=True
    )

    mask = np.rint(mask).astype(
        np.uint8
    )

    return image.astype(
        np.float32
    ), mask


print("=" * 70)
print("PREPARING 3D SWIN UNETR DATA")
print("=" * 70)

with open(
    BASELINE_OUTPUT / "split.json",
    "r"
) as file:

    split_data = json.load(file)


train_cases = split_data["MRI"]["train"]
validation_cases = split_data["MRI"]["validation"]


print()
print("Training cases:")
print(train_cases)

print()
print("Validation cases:")
print(validation_cases)

print()
print("Target volume:")
print(
    f"({TARGET_DEPTH}, "
    f"{TARGET_HEIGHT}, "
    f"{TARGET_WIDTH})"
)


prepared_root = BASELINE_OUTPUT / "swin_mr"

train_output = prepared_root / "train"
validation_output = prepared_root / "validation"

train_output.mkdir(
    parents=True,
    exist_ok=True
)

validation_output.mkdir(
    parents=True,
    exist_ok=True
)


def process_cases(cases, output_root, split_name):

    successful = 0
    failed = 0

    print()
    print("=" * 60)
    print(f"Preparing {split_name.upper()} DATA")
    print("=" * 60)

    for case_number in cases:

        try:

            source_folder = (
                MR_OUTPUT
                / f"Case_{case_number}"
                / "T2SPIR"
            )

            image_path = (
                source_folder
                / "t2spir.npy"
            )

            mask_path = (
                source_folder
                / "mask.npy"
            )

            image = np.load(
                image_path
            )

            mask = np.load(
                mask_path
            )

            if image.shape != mask.shape:

                raise RuntimeError(
                    f"Image shape {image.shape} "
                    f"!= mask shape {mask.shape}"
                )

            original_shape = image.shape

            image, mask = prepare_volume(
                image,
                mask
            )

            output_folder = (
                output_root
                / f"Case_{case_number}"
            )

            output_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            np.save(
                output_folder / "image.npy",
                image
            )

            np.save(
                output_folder / "mask.npy",
                mask
            )

            print(
                f"Case {case_number:2d} | "
                f"Original: {original_shape} | "
                f"Prepared: {image.shape} | "
                f"Labels: {np.unique(mask)}"
            )

            successful += 1

        except Exception as e:

            failed += 1

            print(
                f"Case {case_number}: FAILED"
            )

            print(
                f"Error: {e}"
            )

    return successful, failed


train_success, train_failed = process_cases(
    train_cases,
    train_output,
    "training"
)

validation_success, validation_failed = process_cases(
    validation_cases,
    validation_output,
    "validation"
)


print()
print("=" * 70)
print("3D SWIN UNETR DATA PREPARATION COMPLETE")
print("=" * 70)

print()
print("Training successful:", train_success)
print("Training failed:", train_failed)

print()
print("Validation successful:", validation_success)
print("Validation failed:", validation_failed)

print()
print("Prepared dataset:")
print(prepared_root)

print("=" * 70)