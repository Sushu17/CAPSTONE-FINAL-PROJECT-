from pathlib import Path

import numpy as np
import nibabel as nib

from ui.preprocessing import preprocess_volume


# ============================================================
# PATH
# ============================================================

NIFTI_FILE = Path(
    r"C:\Users\dell\PycharmProjects\capstone project\outputs\MR\Case_1\T2SPIR\Case_1_T2SPIR.nii.gz"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("CHAOS T2-SPIR NIFTI VERIFICATION")
print("=" * 70)


print()
print("NIfTI file:")
print(NIFTI_FILE)


if not NIFTI_FILE.exists():

    raise FileNotFoundError(
        f"NIfTI file not found:\n{NIFTI_FILE}"
    )


# ============================================================
# LOAD NIFTI
# ============================================================

print()
print("Loading NIfTI...")

nii = nib.load(
    str(NIFTI_FILE)
)


volume = nii.get_fdata(
    dtype=np.float32
)


# ============================================================
# ORIGINAL NIFTI INFORMATION
# ============================================================

print()
print("NIfTI information")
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
# VALIDATION
# ============================================================

if volume.ndim != 3:

    raise RuntimeError(
        "ERROR: NIfTI is not a 3D volume."
    )


if min(volume.shape) <= 1:

    raise RuntimeError(
        "ERROR: Invalid NIfTI dimensions."
    )


if not np.isfinite(volume).all():

    raise RuntimeError(
        "ERROR: NIfTI contains NaN or Inf values."
    )


print()
print("3D NIfTI validation: PASSED")


# ============================================================
# PREPROCESS
# ============================================================

print()
print("Running project preprocessing...")

processed = preprocess_volume(
    volume
)


# ============================================================
# PROCESSED INFORMATION
# ============================================================

print()
print("After project preprocessing")
print("-" * 50)

print(
    "Shape:",
    processed.shape
)

print(
    "Dtype:",
    processed.dtype
)

print(
    "Min:",
    float(processed.min())
)

print(
    "Max:",
    float(processed.max())
)


# ============================================================
# CHECK MODEL INPUT
# ============================================================

expected_shape = (
    96,
    96,
    96
)


if processed.shape != expected_shape:

    raise RuntimeError(
        f"ERROR: Expected {expected_shape}, "
        f"but received {processed.shape}"
    )


if processed.dtype != np.float32:

    raise RuntimeError(
        "ERROR: Processed volume must be float32."
    )


if not np.isfinite(processed).all():

    raise RuntimeError(
        "ERROR: Processed volume contains NaN or Inf."
    )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)

print(
    "NIFTI VERIFICATION SUCCESSFUL"
)

print("=" * 70)

print()
print(
    "NIfTI input:",
    volume.shape
)

print(
    "Model input:",
    processed.shape
)

print()
print(
    "Pipeline:"
)

print(
    "T2-SPIR DICOM"
)

print(
    "      ↓"
)

print(
    "NIfTI (.nii.gz)"
)

print(
    "      ↓"
)

print(
    "Preprocessing"
)

print(
    "      ↓"
)

print(
    "96 × 96 × 96"
)

print(
    "      ↓"
)

print(
    "3D Swin UNETR"
)

print()
print(
    "✅ READY FOR UI TEST"
)

print("=" * 70)