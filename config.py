from pathlib import Path


# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent


# ============================================================
# ACTUAL CHAOS DATASET PATH
# ============================================================

DATA_ROOT = Path(
    r"C:\Users\dell\Downloads\CHAOS_Train_Sets\Train_Sets"
)


# ============================================================
# OUTPUT PATHS
# ============================================================

OUTPUT_ROOT = PROJECT_ROOT / "outputs"

CT_OUTPUT = OUTPUT_ROOT / "CT"

MR_OUTPUT = OUTPUT_ROOT / "MR"

BASELINE_OUTPUT = OUTPUT_ROOT / "baseline"


# ============================================================
# CT TRAINING CASES
# ============================================================

CT_TRAIN_CASES = [
    1, 2, 5, 6, 8,
    10, 14, 16, 18, 19,
    21, 22, 23, 24, 25,
    26, 27, 28, 29, 30
]


# ============================================================
# MR TRAINING CASES
# ============================================================

MR_TRAIN_CASES = [
    1, 2, 3, 5, 8,
    10, 13, 15, 19, 20,
    21, 22, 31, 32, 33,
    34, 36, 37, 38, 39
]


# ============================================================
# IMAGE SIZE
# ============================================================

IMAGE_SIZE = 256


# ============================================================
# CT WINDOW
# ============================================================

CT_MIN_HU = -200

CT_MAX_HU = 300


# ============================================================
# TRAINING SETTINGS
# ============================================================

RANDOM_SEED = 42

BATCH_SIZE = 4

EPOCHS = 10

LEARNING_RATE = 0.001


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

CT_OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

MR_OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

BASELINE_OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# DISPLAY
# ============================================================

print("=" * 60)

print("CHAOS PROJECT CONFIGURATION")

print("=" * 60)

print("Dataset path:")
print(DATA_ROOT)

print()

print("CT training cases:")
print(CT_TRAIN_CASES)

print()

print("MR training cases:")
print(MR_TRAIN_CASES)

print()

print("Number of CT cases:")
print(len(CT_TRAIN_CASES))

print()

print("Number of MR cases:")
print(len(MR_TRAIN_CASES))

print("=" * 60)