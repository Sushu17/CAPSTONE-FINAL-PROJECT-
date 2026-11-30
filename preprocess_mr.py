import numpy as np
import cv2
import pydicom
from pathlib import Path

from config import (
    DATA_ROOT,
    MR_OUTPUT,
    MR_TRAIN_CASES,
    IMAGE_SIZE
)


def read_dicom_series(folder):
    files = []

    folder = Path(folder)

    for file in folder.iterdir():

        if not file.is_file():
            continue

        try:
            ds = pydicom.dcmread(
                str(file),
                stop_before_pixels=False
            )

            if hasattr(ds, "PixelData"):
                files.append((ds, file))

        except Exception:
            pass

    files.sort(
        key=lambda x: int(
            getattr(x[0], "InstanceNumber", 0)
        )
    )

    images = []

    for ds, file in files:

        image = ds.pixel_array.astype(
            np.float32
        )

        images.append(image)

    if len(images) == 0:
        raise RuntimeError(
            f"No DICOM images found in {folder}"
        )

    return np.stack(images, axis=0)


def normalize_volume(volume):

    volume = volume.astype(
        np.float32
    )

    minimum = volume.min()
    maximum = volume.max()

    if maximum > minimum:

        volume = (
            volume - minimum
        ) / (
            maximum - minimum
        )

    else:

        volume = np.zeros_like(
            volume,
            dtype=np.float32
        )

    return volume


def resize_volume(volume):

    resized = []

    for image in volume:

        image = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_LINEAR
        )

        resized.append(image)

    return np.stack(
        resized,
        axis=0
    ).astype(np.float32)


def read_ground_masks(folder):

    folder = Path(folder)

    mask_files = []

    for file in folder.iterdir():

        if file.suffix.lower() == ".png":
            mask_files.append(file)

    mask_files.sort(
        key=lambda x: int(x.stem)
        if x.stem.isdigit()
        else x.stem
    )

    if len(mask_files) == 0:
        raise RuntimeError(
            f"No ground masks found in {folder}"
        )

    masks = []

    for file in mask_files:

        mask = cv2.imread(
            str(file),
            cv2.IMREAD_UNCHANGED
        )

        if mask is None:
            raise RuntimeError(
                f"Could not read mask: {file}"
            )

        if len(mask.shape) == 3:
            mask = mask[:, :, 0]

        mask = cv2.resize(
            mask,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        masks.append(mask)

    return np.stack(
        masks,
        axis=0
    ).astype(np.uint8)


def process_sequence(
    case_number,
    sequence_name,
    dicom_folder,
    ground_folder,
    output_folder
):

    print()
    print(
        f"  Processing {sequence_name}..."
    )

    volume = read_dicom_series(
        dicom_folder
    )

    masks = read_ground_masks(
        ground_folder
    )

    if volume.shape[0] != masks.shape[0]:

        raise RuntimeError(
            f"Image slices = {volume.shape[0]}, "
            f"Mask slices = {masks.shape[0]}"
        )

    volume = normalize_volume(
        volume
    )

    volume = resize_volume(
        volume
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    image_output = (
        output_folder /
        f"{sequence_name}.npy"
    )

    mask_output = (
        output_folder /
        "mask.npy"
    )

    np.save(
        image_output,
        volume
    )

    np.save(
        mask_output,
        masks
    )

    labels = np.unique(
        masks
    )

    print(
        f"    Image shape: {volume.shape}"
    )

    print(
        f"    Mask shape: {masks.shape}"
    )

    print(
        f"    Image range: "
        f"{volume.min():.3f} - "
        f"{volume.max():.3f}"
    )

    print(
        f"    Mask labels: {labels}"
    )

    print(
        f"    Saved: {image_output}"
    )


print("=" * 70)
print("CHAOS MRI PREPROCESSING")
print("=" * 70)

successful_cases = 0
failed_cases = 0

for case_number in MR_TRAIN_CASES:

    print()
    print(
        "=" * 60
    )

    print(
        f"Processing MR Case {case_number}"
    )

    print(
        "=" * 60
    )

    try:

        case_root = (
            DATA_ROOT /
            "MR" /
            str(case_number)
        )

        output_root = (
            MR_OUTPUT /
            f"Case_{case_number}"
        )

        # --------------------------------------------------
        # T1 DUAL - IN PHASE
        # --------------------------------------------------

        process_sequence(
            case_number,
            "inphase",
            case_root /
            "T1DUAL" /
            "DICOM_anon" /
            "InPhase",

            case_root /
            "T1DUAL" /
            "Ground",

            output_root /
            "T1DUAL"
        )

        # --------------------------------------------------
        # T1 DUAL - OUT PHASE
        # --------------------------------------------------

        process_sequence(
            case_number,
            "outphase",
            case_root /
            "T1DUAL" /
            "DICOM_anon" /
            "OutPhase",

            case_root /
            "T1DUAL" /
            "Ground",

            output_root /
            "T1DUAL"
        )

        # --------------------------------------------------
        # T2 SPIR
        # --------------------------------------------------

        process_sequence(
            case_number,
            "t2spir",
            case_root /
            "T2SPIR" /
            "DICOM_anon",

            case_root /
            "T2SPIR" /
            "Ground",

            output_root /
            "T2SPIR"
        )

        successful_cases += 1

        print(
            f"\nCase {case_number}: SUCCESS"
        )

    except Exception as e:

        failed_cases += 1

        print(
            f"\nCase {case_number}: FAILED"
        )

        print(
            f"Error: {e}"
        )


print()
print("=" * 70)
print("CHAOS MRI PREPROCESSING COMPLETE")
print("=" * 70)

print(
    f"Successful cases: {successful_cases}"
)

print(
    f"Failed cases: {failed_cases}"
)

print("=" * 70)