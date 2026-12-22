# Assignment 3 – Pneumonia classification and XAI (code)

Chest X-ray pneumonia classification with three models (HOG+SVM, VGG16+LogReg,
VGG16+MLP), followed by two explanation methods (Grad-CAM and RISE) applied to
the selected model on four test cases (TN / TP / FP / FN).

## Notebook

`XAI_Assignment_3.ipynb` runs the whole pipeline in one Jupyter or Colab session.
Run the setup cells first: they write `src/config.py` and `src/xai_common.py` to
disk so the task cells import exactly the modules the scripts use. Then point the
dataset cell at the archive and run the task cells in order. The scripts below are
the same code split into separately executable stages; the notebook is generated
from them by `build_notebook.py`.

## Run order

Run the scripts in numeric order from the project root. All paths are resolved
relative to the project directory in `config.py`.

| Step | Script | Purpose |
|------|--------|---------|
| 1 | `01_prepare_data.py` | Decode all images, hash them, remove within-pool duplicates, check train/test leakage, build the 85:15 stratified split (seed 42), write `manifest.csv`, `data_audit.json`, `split_audit.json` |
| 2 | `02_extract_features.py` | HOG (8,100-d) and VGG16 fc7 (4,096-d) features for every split |
| 3 | `03_train_models.py` | Fit M1 (RBF-SVM), M2 (logistic regression), M3 (MLP head); tune the F1 threshold on validation; evaluate once on test |
| 4 | `04_select_cases.py` | Pick the four explanation cases (most confident TN, TP, FP, FN) |
| 5 | `05_gradcam.py` | Grad-CAM on `features[29]` of the frozen VGG16 backbone |
| 6 | `06_rise.py` | RISE with 2,000 random 8x8 masks |
| 7 | `07_compare_xai.py` | Agreement, border-reliance, noise/split-half stability, deletion/insertion checks; comparison tables and figures |
| 8 | `build_report.py` | Rebuild the Word report from the saved JSON/CSV results |

## Environment

Python 3.11, PyTorch 2.15 (CPU build), torchvision, scikit-learn 1.9,
scikit-image, NumPy, pandas, Matplotlib, Pillow, python-docx. No GPU required.

```
pip install torch torchvision scikit-learn scikit-image numpy pandas matplotlib pillow python-docx joblib
```

## Data

Download `chest_xray` from Kaggle (`paultimothymooney/chest-xray-pneumonia`) and
unpack it to `data/chest_xray`, so that `data/chest_xray/train`, `val` and `test`
exist. The `val` folder ships with only 16 images; the pipeline merges it into
the training pool and re-splits, keeping the official test folder untouched.

## Outputs

- `outputs/results/` – metrics, predictions, splits, XAI comparison tables
- `outputs/xai/` – per-case Grad-CAM and RISE maps
- `outputs/figures/` – report figures
