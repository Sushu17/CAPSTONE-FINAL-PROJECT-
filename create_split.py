import json
import random

from config import MR_TRAIN_CASES, CT_TRAIN_CASES, BASELINE_OUTPUT, RANDOM_SEED


random.seed(RANDOM_SEED)


def create_case_split(cases, train_ratio=0.8):

    cases = cases.copy()

    random.shuffle(cases)

    train_count = int(len(cases) * train_ratio)

    train_cases = sorted(cases[:train_count])
    validation_cases = sorted(cases[train_count:])

    return train_cases, validation_cases


print("=" * 70)
print("CHAOS CASE-LEVEL TRAIN / VALIDATION SPLIT")
print("=" * 70)

print()
print("Random seed:", RANDOM_SEED)
print("Split ratio: 80% Training / 20% Validation")

# ---------------------------------------------------------
# MRI SPLIT
# ---------------------------------------------------------

mr_train, mr_validation = create_case_split(
    MR_TRAIN_CASES
)

# ---------------------------------------------------------
# CT SPLIT
# ---------------------------------------------------------

ct_train, ct_validation = create_case_split(
    CT_TRAIN_CASES
)

# ---------------------------------------------------------
# DISPLAY MRI SPLIT
# ---------------------------------------------------------

print()
print("-" * 60)
print("MRI CASE SPLIT")
print("-" * 60)

print()
print("MRI Training cases:")
print(mr_train)

print()
print("MRI Validation cases:")
print(mr_validation)
print()
print("MRI Training count:", len(mr_train))
print("MRI Validation count:", len(mr_validation))

# ---------------------------------------------------------
# DISPLAY CT SPLIT
# ---------------------------------------------------------
print()
print("-" * 60)
print("CT CASE SPLIT")
print("-" * 60)

print()
print("CT Training cases:")
print(ct_train)

print()
print("CT Validation cases:")
print(ct_validation)

print()
print("CT Training count:", len(ct_train))
print("CT Validation count:", len(ct_validation))

# ---------------------------------------------------------
# SAVE SPLIT
# ---------------------------------------------------------

split_data = {
    "random_seed": RANDOM_SEED,
    "train_ratio": 0.8,

    "MRI": {
        "train": mr_train,
        "validation": mr_validation
    },

    "CT": {
        "train": ct_train,
        "validation": ct_validation
    }
}
output_path = BASELINE_OUTPUT / "split.json"


with open(
    output_path,
    "w"
) as file:

    json.dump(
        split_data,
        file,
        indent=4
    )


print()
print("=" * 70)
print("SPLIT CREATION COMPLETE")
print("=" * 70)

print()
print("Split file saved to:")
print(output_path)

print()
print("Case-level splitting prevents slice-level data leakage.")

print("=" * 70)