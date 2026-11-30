import numpy as np
from pathlib import Path

from config import MR_OUTPUT


# ============================================================
# TEST REAL T2-SPIR MRI INPUT
# ============================================================

CASE_NUMBER = 1

case_dir = MR_OUTPUT / f"Case_{CASE_NUMBER}" / "T2SPIR"

image_path = case_dir / "t2spir.npy"
mask_path = case_dir / "mask.npy"


print("=" * 70)
print("REAL T2-SPIR MRI INPUT TEST")
print("=" * 70)

print("\nImage path:")
print(image_path)

print("\nMask path:")
print(mask_path)


# ============================================================
# CHECK FILES
# ============================================================

if not image_path.exists():
    raise FileNotFoundError(
        f"T2-SPIR image not found:\n{image_path}"
    )

if not mask_path.exists():
    raise FileNotFoundError(
        f"T2-SPIR mask not found:\n{mask_path}"
    )


# ============================================================
# LOAD VOLUME
# ============================================================

image = np.load(image_path)
mask = np.load(mask_path)


print("\nImage information")
print("-" * 50)
print("Shape :", image.shape)
print("Dtype :", image.dtype)
print("Min   :", image.min())
print("Max   :", image.max())


print("\nMask information")
print("-" * 50)
print("Shape :", mask.shape)
print("Dtype :", mask.dtype)
print("Labels:", np.unique(mask))


# ============================================================
# BASIC VALIDATION
# ============================================================

assert image.ndim == 3
assert mask.ndim == 3
assert image.shape == mask.shape

assert image.dtype == np.float32
assert set(np.unique(mask)).issubset({0, 1, 2, 3, 4})


print("\n" + "=" * 70)
print("✅ REAL T2-SPIR INPUT TEST PASSED")
print("=" * 70)