from pathlib import Path

import numpy as np
import pydicom
import nibabel as nib


# ============================================================
# PATHS
# ============================================================

DICOM_FOLDER = Path(
    r"C:\Users\dell\Downloads\CHAOS_Train_Sets\Train_Sets\MR\1\T2SPIR\DICOM_anon"
)

OUTPUT_FOLDER = Path(
    r"C:\Users\dell\PycharmProjects\capstone project\outputs\MR\Case_1\T2SPIR"
)

OUTPUT_FILE = (
    OUTPUT_FOLDER / "Case_1_T2SPIR.nii.gz"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("CHAOS T2-SPIR DICOM -> NIFTI")
print("=" * 70)

print()
print("DICOM folder:")
print(DICOM_FOLDER)

print()
print("Output:")
print(OUTPUT_FILE)


# ============================================================
# CHECK FOLDER
# ============================================================

if not DICOM_FOLDER.exists():

    raise FileNotFoundError(
        f"DICOM folder not found:\n{DICOM_FOLDER}"
    )


# ============================================================
# READ DICOM FILES
# ============================================================

print()
print("Reading DICOM files...")

dicom_files = []

for file_path in DICOM_FOLDER.iterdir():

    if not file_path.is_file():
        continue

    try:

        dataset = pydicom.dcmread(
            str(file_path),
            force=True
        )

        if hasattr(dataset, "PixelData"):
            dicom_files.append(
                (file_path, dataset)
            )

    except Exception:

        continue


if not dicom_files:

    raise RuntimeError(
        "No readable DICOM image files were found."
    )


print()
print(
    "DICOM image files found:",
    len(dicom_files)
)


# ============================================================
# SORT SLICES
# ============================================================

def get_slice_position(item):

    file_path, dataset = item

    if hasattr(
        dataset,
        "ImagePositionPatient"
    ):

        try:

            return float(
                dataset.ImagePositionPatient[2]
            )

        except Exception:
            pass


    if hasattr(
        dataset,
        "InstanceNumber"
    ):

        try:

            return float(
                dataset.InstanceNumber
            )

        except Exception:
            pass


    return 0.0


dicom_files.sort(
    key=get_slice_position
)


# ============================================================
# READ PIXELS
# ============================================================

print()
print("Building 3D volume...")


first_dataset = (
    dicom_files[0][1]
)


rows = int(
    first_dataset.Rows
)

columns = int(
    first_dataset.Columns
)

num_slices = (
    len(dicom_files)
)


volume = np.zeros(
    (
        num_slices,
        rows,
        columns
    ),
    dtype=np.float32
)


for index, (
    file_path,
    dataset
) in enumerate(dicom_files):

    pixels = (
        dataset.pixel_array
        .astype(np.float32)
    )


    # Apply DICOM rescale parameters
    slope = float(
        getattr(
            dataset,
            "RescaleSlope",
            1.0
        )
    )

    intercept = float(
        getattr(
            dataset,
            "RescaleIntercept",
            0.0
        )
    )


    pixels = (
        pixels * slope
        + intercept
    )


    volume[index] = pixels


# ============================================================
# CHECK VOLUME
# ============================================================

print()
print("Volume information")
print("-" * 50)

print(
    "Shape:",
    volume.shape
)

print(
    "Dtype:",
    volume.dtype
)

print(
    "Min:",
    float(volume.min())
)

print(
    "Max:",
    float(volume.max())
)


# ============================================================
# NORMALIZE
# ============================================================

volume_min = volume.min()

volume_max = volume.max()


if volume_max > volume_min:

    volume = (
        volume - volume_min
    ) / (
        volume_max - volume_min
    )

else:

    volume = np.zeros_like(
        volume,
        dtype=np.float32
    )


volume = volume.astype(
    np.float32
)


print()
print("After normalization")

print(
    "Min:",
    float(volume.min())
)

print(
    "Max:",
    float(volume.max())
)


# ============================================================
# NIFTI ORIENTATION
# ============================================================

# DICOM volume is currently:
#
#     Slice × Rows × Columns
#
# NIfTI expects:
#
#     X × Y × Z
#
# Therefore transpose:
#
#     Rows × Columns × Slice

nifti_volume = np.transpose(
    volume,
    (2, 1, 0)
)


nifti_volume = np.ascontiguousarray(
    nifti_volume,
    dtype=np.float32
)


print()
print(
    "NIfTI volume shape:",
    nifti_volume.shape
)


# ============================================================
# SPACING
# ============================================================

try:

    pixel_spacing = (
        first_dataset.PixelSpacing
    )

    spacing_y = float(
        pixel_spacing[0]
    )

    spacing_x = float(
        pixel_spacing[1]
    )

except Exception:

    spacing_x = 1.0
    spacing_y = 1.0


try:

    if len(dicom_files) > 1:

        ds1 = dicom_files[0][1]
        ds2 = dicom_files[1][1]

        if (
            hasattr(
                ds1,
                "ImagePositionPatient"
            )
            and
            hasattr(
                ds2,
                "ImagePositionPatient"
            )
        ):

            p1 = np.array(
                ds1.ImagePositionPatient,
                dtype=float
            )

            p2 = np.array(
                ds2.ImagePositionPatient,
                dtype=float
            )

            spacing_z = float(
                np.linalg.norm(
                    p2 - p1
                )
            )

        else:

            spacing_z = float(
                getattr(
                    ds1,
                    "SliceThickness",
                    1.0
                )
            )

    else:

        spacing_z = float(
            getattr(
                first_dataset,
                "SliceThickness",
                1.0
            )
        )

except Exception:

    spacing_z = 1.0


print()
print("Voxel spacing:")

print(
    "X:",
    spacing_x
)

print(
    "Y:",
    spacing_y
)

print(
    "Z:",
    spacing_z
)


# ============================================================
# CREATE NIFTI
# ============================================================

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


affine = np.array(
    [
        [spacing_x, 0, 0, 0],
        [0, spacing_y, 0, 0],
        [0, 0, spacing_z, 0],
        [0, 0, 0, 1]
    ],
    dtype=np.float32
)


nifti_image = nib.Nifti1Image(
    nifti_volume,
    affine
)


# ============================================================
# SAVE
# ============================================================

print()
print("Saving NIfTI...")


nib.save(
    nifti_image,
    str(OUTPUT_FILE)
)


# ============================================================
# VERIFY
# ============================================================

if not OUTPUT_FILE.exists():

    raise RuntimeError(
        "NIfTI file was not created."
    )


print()
print("=" * 70)

print(
    "CONVERSION SUCCESSFUL"
)

print("=" * 70)

print()
print(
    "NIfTI file:"
)

print(
    OUTPUT_FILE
)

print()
print(
    "File size:",
    round(
        OUTPUT_FILE.stat().st_size
        / (1024 * 1024),
        2
    ),
    "MB"
)

print()
print(
    "NIfTI shape:",
    nifti_volume.shape
)

print()
print(
    "You can now use this file for UI testing."
)

print("=" * 70)