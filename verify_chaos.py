from config import (
    DATA_ROOT,
    CT_TRAIN_CASES,
    MR_TRAIN_CASES
)


# ============================================================
# HELPER FUNCTION
# ============================================================

def count_files(folder, extension):

    if not folder.exists():
        return 0

    return len(
        list(
            folder.rglob(f"*{extension}")
        )
    )


# ============================================================
# START
# ============================================================

print("=" * 70)
print("CHAOS DATASET VERIFICATION")
print("=" * 70)


# ============================================================
# CHECK DATASET ROOT
# ============================================================

print("\nDataset path:")
print(DATA_ROOT)


if not DATA_ROOT.exists():

    print("\nERROR: DATASET NOT FOUND")

    print("Check DATA_ROOT in config.py")

    exit()


print("\nDataset found successfully.")


# ============================================================
# CT DATASET
# ============================================================

print("\n" + "=" * 70)
print("CT DATASET")
print("=" * 70)


ct_root = DATA_ROOT / "CT"


if not ct_root.exists():

    print("ERROR: CT folder not found.")

    exit()


print("CT folder found.\n")


for case_number in CT_TRAIN_CASES:

    case_root = ct_root / str(case_number)

    dicom_folder = (
        case_root /
        "DICOM_anon"
    )

    ground_folder = (
        case_root /
        "Ground"
    )


    dicom_count = count_files(
        dicom_folder,
        ".dcm"
    )


    png_count = count_files(
        ground_folder,
        ".png"
    )


    print(
        f"Case {case_number:02d} | "
        f"DICOM = {dicom_count:3d} | "
        f"Ground Truth PNG = {png_count:3d}"
    )


# ============================================================
# MRI DATASET
# ============================================================

print("\n" + "=" * 70)
print("MRI DATASET")
print("=" * 70)


mr_root = DATA_ROOT / "MR"


if not mr_root.exists():

    print("ERROR: MR folder not found.")

    exit()


print("MR folder found.\n")


for case_number in MR_TRAIN_CASES:

    case_root = mr_root / str(case_number)


    t1_folder = (
        case_root /
        "T1DUAL"
    )


    t2_folder = (
        case_root /
        "T2SPIR"
    )


    print(
        f"Case {case_number:02d} | "
        f"T1DUAL = {t1_folder.exists()} | "
        f"T2SPIR = {t2_folder.exists()}"
    )


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 70)
print("DATASET VERIFICATION COMPLETE")
print("=" * 70)