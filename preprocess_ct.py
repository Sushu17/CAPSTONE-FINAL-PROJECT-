import numpy as np
import cv2
import pydicom
from pathlib import Path

from config import (
    DATA_ROOT,
    CT_OUTPUT,
    CT_TRAIN_CASES,
    CT_MIN_HU,
    CT_MAX_HU,
    IMAGE_SIZE
)


def get_dicom_files(folder):
    files = []

    for file in Path(folder).iterdir():
        if file.is_file():
            try:
                ds = pydicom.dcmread(str(file), stop_before_pixels=False)

                if hasattr(ds, "PixelData"):
                    files.append((ds, file))

            except Exception:
                pass

    files.sort(
        key=lambda x: int(getattr(x[0], "InstanceNumber", 0))
    )

    return files


def get_mask_files(folder):
    files = []

    for file in Path(folder).iterdir():
        if file.suffix.lower() == ".png":
            files.append(file)

    files.sort(
        key=lambda x: int(x.stem)
        if x.stem.isdigit()
        else x.stem
    )

    return files


print("=" * 70)
print("CHAOS CT PREPROCESSING - MULTI-CLASS MASKS")
print("=" * 70)

success_count = 0
failed_count = 0

for case_number in CT_TRAIN_CASES:

    try:
        print()
        print(f"Processing Case {case_number}...")

        dicom_folder = (
            DATA_ROOT
            / "CT"
            / str(case_number)
            / "DICOM_anon"
        )

        ground_folder = (
            DATA_ROOT
            / "CT"
            / str(case_number)
            / "Ground"
        )

        output_folder = CT_OUTPUT / f"Case_{case_number}"
        output_folder.mkdir(parents=True, exist_ok=True)

        # --------------------------------------------------
        # READ CT DICOM
        # --------------------------------------------------

        dicom_files = get_dicom_files(dicom_folder)

        if len(dicom_files) == 0:
            raise RuntimeError("No CT DICOM files found")

        ct_slices = []

        for ds, file in dicom_files:

            image = ds.pixel_array.astype(np.float32)

            slope = float(getattr(ds, "RescaleSlope", 1))
            intercept = float(getattr(ds, "RescaleIntercept", 0))

            image = image * slope + intercept

            ct_slices.append(image)

        ct_volume = np.stack(ct_slices, axis=0)

        # --------------------------------------------------
        # HU WINDOWING + NORMALIZATION
        # --------------------------------------------------

        ct_volume = np.clip(
            ct_volume,
            CT_MIN_HU,
            CT_MAX_HU
        )

        ct_volume = (
            ct_volume - CT_MIN_HU
        ) / (
            CT_MAX_HU - CT_MIN_HU
        )

        # --------------------------------------------------
        # RESIZE CT
        # --------------------------------------------------

        resized_ct = []

        for image in ct_volume:

            image = cv2.resize(
                image,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_LINEAR
            )

            resized_ct.append(image)

        resized_ct = np.stack(resized_ct, axis=0).astype(
            np.float32
        )

        # --------------------------------------------------
        # READ GROUND TRUTH MASK
        # --------------------------------------------------

        mask_files = get_mask_files(ground_folder)

        if len(mask_files) == 0:
            raise RuntimeError("No ground-truth PNG files found")

        if len(mask_files) != len(dicom_files):
            raise RuntimeError(
                f"CT slices = {len(dicom_files)}, "
                f"Mask slices = {len(mask_files)}"
            )

        resized_masks = []

        for mask_file in mask_files:

            mask = cv2.imread(
                str(mask_file),
                cv2.IMREAD_UNCHANGED
            )

            if mask is None:
                raise RuntimeError(
                    f"Could not read mask: {mask_file}"
                )

            # IMPORTANT:
            # Preserve original organ labels.
            # DO NOT convert mask to binary.

            if len(mask.shape) == 3:
                mask = mask[:, :, 0]

            mask = cv2.resize(
                mask,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_NEAREST
            )

            resized_masks.append(mask)

        resized_masks = np.stack(
            resized_masks,
            axis=0
        ).astype(np.uint8)

        # --------------------------------------------------
        # SAVE
        # --------------------------------------------------

        ct_output_path = output_folder / "ct.npy"
        mask_output_path = output_folder / "mask.npy"

        np.save(
            ct_output_path,
            resized_ct
        )

        np.save(
            mask_output_path,
            resized_masks
        )

        unique_labels = np.unique(resized_masks)

        print(
            f"Case {case_number}: SUCCESS"
        )

        print(
            f"  CT shape: {resized_ct.shape}"
        )

        print(
            f"  Mask shape: {resized_masks.shape}"
        )

        print(
            f"  CT dtype: {resized_ct.dtype}"
        )

        print(
            f"  Mask dtype: {resized_masks.dtype}"
        )

        print(
            f"  CT range: "
            f"{resized_ct.min():.3f} - "
            f"{resized_ct.max():.3f}"
        )

        print(
            f"  Mask labels: {unique_labels}"
        )

        success_count += 1

    except Exception as e:

        print(
            f"Case {case_number}: FAILED"
        )

        print(
            f"  Error: {e}"
        )

        failed_count += 1


print()
print("=" * 70)
print("CT PREPROCESSING COMPLETE")
print("=" * 70)

print(
    f"Successful cases: {success_count}"
)

print(
    f"Failed cases: {failed_count}"
)

print("=" * 70)