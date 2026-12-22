"""Shared configuration for Assignment 3: Pneumonia classification + XAI.

Dataset: chest X-ray images (Kermany et al., 2018) distributed on Kaggle as
paultimothymooney/chest-xray-pneumonia.
"""
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Raw data. `data/chest_xray` is a junction to D:/datasets/xai-assignment3/chest_xray
# on the authoring machine; set XAI3_DATA to override.
DATA_ROOT = Path(os.environ.get("XAI3_DATA", PROJECT_ROOT / "data" / "chest_xray"))

OUT_ROOT = PROJECT_ROOT / "outputs"
FIG_ROOT = OUT_ROOT / "figures"
RES_ROOT = OUT_ROOT / "results"
XAI_ROOT = OUT_ROOT / "xai"
for _d in (FIG_ROOT, RES_ROOT, XAI_ROOT):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Ordered class directories as supplied by the dataset.
CLASSES = ("NORMAL", "PNEUMONIA")  # NORMAL = 0, PNEUMONIA = 1 (positive class)
CLASS_TO_LABEL = {c: i for i, c in enumerate(CLASSES)}
LABEL_TO_CLASS = {i: c for c, i in CLASS_TO_LABEL.items()}

# Folder names on disk are uppercase (NORMAL / PNEUMONIA).
SPLITS_RAW = ("train", "val", "test")

# Fraction of the deduplicated train+val pool assigned to training.
TRAIN_FRAC = 0.85
