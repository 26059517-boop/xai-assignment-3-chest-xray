"""Build the final Assignment 3 report (Word) from the existing results.

Reads the audit/metrics/case/XAI JSON+CSV artefacts produced by
src/01..07 and writes a fully-populated report following the lecturer's
template structure (Study overview, Tasks 1-6, Conclusion, References,
Appendix A).  Student name / ID are left as clearly marked placeholders.
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from docx.oxml.ns import qn

ROOT = Path(r"C:\Users\12150\Downloads\xai-assignment3")
RES = ROOT / "outputs" / "results"
FIG = ROOT / "outputs" / "figures"
TEMPLATE = Path(r"C:\Users\12150\Downloads\Explainable_AI_Assignment_3_Report_Template.docx")
OUT = ROOT / "XAI_Assignment_3_Report.docx"

# --------------------------------------------------------------------------- #
# load artefacts
# --------------------------------------------------------------------------- #
metrics = json.loads((RES / "metrics.json").read_text(encoding="utf-8"))
split_audit = json.loads((RES / "split_audit.json").read_text(encoding="utf-8"))
data_audit = json.loads((RES / "data_audit.json").read_text(encoding="utf-8"))
xai = json.loads((RES / "xai_comparison.json").read_text(encoding="utf-8"))
cases = json.loads((ROOT / "outputs" / "xai" / "cases.json").read_text(encoding="utf-8"))

M = metrics["M1"], metrics["M2"], metrics["M3"]
SEL = metrics["selection"]["selected"]  # "M3"
sel = metrics[SEL]


def f3(x):
    return f"{x:.3f}"


# --------------------------------------------------------------------------- #
# document setup (reuse template styles / page setup)
# --------------------------------------------------------------------------- #
doc = Document(str(TEMPLATE))

body = doc.element.body
sectPr = body.find(qn("w:sectPr"))
for child in list(body):
    if child is sectPr:
        continue
    body.remove(child)

# keep a reference to a usable normal style
styles = doc.styles


def para(text="", style=None, bold=False, italic=False, size=None, align=None,
         space_after=6, space_before=0):
    p = doc.add_paragraph(style=style)
    if text:
        r = p.add_run(text)
        r.bold = bold
        r.italic = italic
        if size:
            r.font.size = Pt(size)
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    return p


def h1(text):
    return para(text, style="Heading 1", space_before=12, space_after=6)


def h2(text):
    return para(text, style="Heading 2", space_before=8, space_after=4)


def h3(text):
    return para(text, style="Heading 3", space_before=6, space_after=3)


def bullet(text):
    p = doc.add_paragraph(text, style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    return p


def table(headers, rows, caption=None, widths=None):
    if caption:
        para(caption, bold=True, size=10, space_before=6, space_after=2)
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, htext in enumerate(headers):
        hdr[i].text = ""
        r = hdr[i].paragraphs[0].add_run(htext)
        r.bold = True
        r.font.size = Pt(9)
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(val))
            r.font.size = Pt(9)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Inches(w)
    return t


def figure(path, caption, width=6.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width))
    para(caption, italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER,
         space_after=8, space_before=2)


# =========================================================================== #
# COVER
# =========================================================================== #
para("Assignment 3 - Report", bold=True, size=24, align=WD_ALIGN_PARAGRAPH.CENTER,
     space_before=0, space_after=4)
para("Pneumonia classification and explanation of chest X-ray predictions",
     size=14, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=18)

for label, value in [
    ("Student name", "[Full name]"),
    ("Student ID", "[Student ID]"),
    ("Submission date", "22 December 2026"),
    ("Notebook or code reference", "src/01_prepare_data.py - src/07_compare_xai.py (Python, see Appendix A)"),
    ("Assessment", "30 marks, contributing 20% of the course grade"),
]:
    p = para("", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    r = p.add_run(f"{label}: ")
    r.bold = True
    p.add_run(value)

doc.add_page_break()

# =========================================================================== #
# STUDY OVERVIEW
# =========================================================================== #
h1("Study overview")
para(
    "Pneumonia is an acute respiratory infection, caused by bacteria, viruses or fungi, in which "
    "the air sacs of the lungs fill with pus or fluid. It typically presents with cough, fever, chills "
    "and difficulty breathing, and it can be life-threatening, particularly for infants, young children "
    "and the elderly; around 2.5 million people died from pneumonia worldwide in 2019 [8]. Chest "
    "radiography is the most common imaging examination used to confirm suspected pneumonia, but "
    "interpreting radiographs reliably requires scarce specialist time. Automated classification can "
    "therefore help by flagging abnormal films for prioritised review."
)
para(
    "A hospital can only deploy such a system with confidence if its decisions are based on the lungs "
    "themselves rather than on image borders, laterality markers or other artefacts. This study builds "
    "and compares three classifiers on the Kaggle chest X-ray dataset of Kermany et al. [1, 2] - a "
    "VGG16 transfer-learning model and two classical baselines - evaluates them with binary F1, and then "
    "uses two complementary explanation methods (Grad-CAM and RISE) to inspect how the selected model "
    "reaches its verdicts."
)
para(
    "Three questions are tested: (1) whether the deep VGG16 model outperforms the hand-crafted-feature "
    "baselines; (2) which image regions drive correct and incorrect predictions; and (3) whether the "
    "observed decision logic is reasonable enough to support the proposed hospital use. Section Task 1 "
    "describes data preparation, Task 2 the model comparison, and Tasks 3-6 the two explanation methods "
    "and their interpretation."
)

# =========================================================================== #
# TASK 1
# =========================================================================== #
h1("Task 1 - Data preparation and preprocessing")

h2("1A Dataset source and image loading")
para(
    "The dataset is the 'Chest X-Ray Images (Pneumonia)' collection of Kermany et al. (2018), retrieved "
    "from Kaggle [2]. It distributes grayscale chest radiographs in three folders (train/val/test) with "
    "two class folders each (NORMAL, PNEUMONIA). The brief states 5,864 images; the archive we loaded "
    "contains 5,856 JPEG files, which matches the 5,216 train + 624 test + 16 val total published on the "
    "dataset page - the 8-image difference is noted but does not affect the analysis. All 5,856 images "
    "decoded successfully with Pillow (none unreadable). Original sizes vary widely (width 384-2,916 px, "
    "median 1,281 px; height 127-2,713 px, median 888 px); 5,573 files are single-channel (mode L) and "
    "283 are RGB, so images are converted to a common format before modelling."
)

h2("1B Input and target definition")
table(
    ["Item", "Implementation"],
    [
        ["Input X", "VGG16 models: 224 x 224 x 3 tensors (grayscale replicated to 3 channels, "
         "ImageNet normalised). Classical baseline: 8,100-d HOG descriptor of a 128 x 128 grayscale image."],
        ["Target y", "Binary label: NORMAL = 0, PNEUMONIA = 1 (positive class). Verified in the loader "
         "from the folder name."],
        ["Image dimensions / channels", "Original: variable size, 1 or 3 channels. Model input: "
         "224 x 224 x 3 (VGG16) or 128 x 128 grayscale (HOG)."],
        ["Data checks", "SHA-256 hashes of file bytes and decoded pixels recorded for every image; used "
         "for duplicate and leakage checks in 1D."],
    ],
    caption="Task 1B - input and target definition"
)

h2("1C Libraries and environment")
para(
    "Libraries used: PyTorch 2.15 (CPU) / torchvision (VGG16 backbone and MLP head), scikit-learn (SVM, "
    "logistic regression, metrics), scikit-image (HOG), NumPy, pandas, Matplotlib, Pillow. Versions and "
    "the execution environment are recorded in Appendix A."
)

h2("1D Training, validation and test sets")
para(
    "The supplied 'val' folder holds only 16 images, which is too small for reliable model selection, so "
    "it was merged with the 'train' folder into a single pool (5,232 images) and re-split 85:15 "
    "stratified by class with seed 42. The official 'test' folder (624 images) was kept intact as the "
    "held-out test set and was never used for model or threshold selection. Before splitting, 26 pool "
    "images whose decoded pixels were exact duplicates of another pool image were removed; no pool image "
    "matched a test image (no leakage). Patient identifiers are not provided in the dataset, so a "
    "patient-level split could not be performed; this is recorded as a limitation."
)
table(
    ["Split", "NORMAL", "PNEUMONIA", "Total", "Purpose"],
    [
        ["Training", "1,146", "3,279", "4,425", "Fit model"],
        ["Validation", "202", "579", "781", "Select settings / threshold"],
        ["Test", "234", "390", "624", "Final evaluation"],
        ["Total", "1,582", "4,248", "5,830", "Unique images"],
    ],
    caption="Table 1 - final dataset split after exclusions"
)

h2("1E Image preprocessing and class balance")
table(
    ["Step", "Training data", "Validation and test", "Reason"],
    [
        ["Resize and channels", "224 x 224 x 3 (VGG16); 128 x 128 grayscale (HOG)",
         "Same as training", "Fixed model input; grayscale replicated for VGG16"],
        ["Scaling / model preprocessing", "ImageNet mean/std normalisation (VGG16); StandardScaler fit "
         "on training features", "Same scaler/normalisation reused", "Matches VGG16 pretraining; scaler "
         "fit on train only to avoid leakage"],
        ["Augmentation", "None", "None", "Kept minimal for a clean, reproducible comparison"],
        ["Class imbalance", "Balanced class weights (SVM/LogReg); pos_weight = n_neg/n_pos (MLP)",
         "None", "Training set is 74.1% PNEUMONIA; weighting keeps F1 meaningful"],
    ],
    caption="Table 2 - preprocessing record"
)
para(
    "The training split is imbalanced (3,279 PNEUMONIA vs 1,146 NORMAL, 74.1% positive), so accuracy "
    "alone is misleading; binary F1 for PNEUMONIA is used throughout. The same preprocessing and the same "
    "three-way split are applied to all models so the comparison is fair."
)

h2("1F Reproducible preparation")
para(
    "Random seed 42 is fixed for splitting, the MLP and the RISE masks. All exclusions, hashes and the "
    "final manifest are saved to outputs/results/manifest.csv, data_audit.json, split_audit.json and "
    "removed_duplicates.csv. The preparation script is src/01_prepare_data.py."
)
figure(FIG / "fig1_class_examples.png",
       "Figure 1 - representative NORMAL (y=0) and PNEUMONIA (y=1) training images, shown with their "
       "original pixel sizes.", width=6.6)

# =========================================================================== #
# TASK 2
# =========================================================================== #
h1("Task 2 - Model training and comparison")

h2("2A Model choices")
para(
    "Three models are compared on the same splits. M1 is a classical baseline on hand-crafted HOG "
    "features with an RBF-kernel SVM. M2 and M3 both use a frozen ImageNet-pretrained VGG16 as a feature "
    "extractor (the 4,096-d fc7 representation); M2 fits a linear logistic-regression probe, while M3 "
    "adds a two-layer MLP head - this is the transfer-learning model whose convolutional feature maps are "
    "later explained with Grad-CAM."
)
table(
    ["ID", "Model and input", "Weights and trainable layers", "Reason for choice"],
    [
        ["M1", "HOG (8,100-d) + RBF-SVM", "No pretraining; all features hand-crafted",
         "Classical ML baseline"],
        ["M2", "VGG16 fc7 (4,096-d) + logistic regression", "VGG16 frozen; linear head trained",
         "Linear probe on deep features"],
        ["M3", "VGG16 fc7 (4,096-d) + 2-layer MLP", "VGG16 frozen; MLP head trained",
         "Transfer-learned deep head; exposes conv maps for Grad-CAM"],
    ],
    caption="Table 3 - models included in the comparison"
)

h2("2B Training configuration")
table(
    ["Setting", "M1 (HOG + SVM)", "M2 (VGG16 + LogReg)", "M3 (VGG16 + MLP)"],
    [
        ["Input size / features", "8,100-d HOG", "4,096-d fc7", "4,096-d fc7"],
        ["Output and loss", "SVC with probability", "Logistic (L2, lbfgs)", "1 logit, weighted BCE"],
        ["Optimizer and lr", "SMO (libsvm)", "LBFGS", "AdamW, lr = 1e-3, cosine schedule"],
        ["Regularisation / class weights", "C = 10, class_weight = balanced", "C selected in "
         "{0.001..0.3}, class_weight = balanced", "weight decay 1e-2, dropout 0.4, pos_weight"],
        ["Batch / epochs", "-", "-", "batch 64, up to 120 epochs, early stop patience 15"],
        ["Early stopping / checkpoint", "-", "-", "best validation ROC-AUC (epoch 2)"],
    ],
    caption="Table 4 - configuration used for each model"
)

h2("2C Training procedure and fair comparison")
para(
    "All three models were fitted on the training split only; hyperparameters (SVM C, logistic C, MLP "
    "checkpoint) and the PNEUMONIA decision threshold were chosen on the validation split by maximising "
    "binary F1. The test set was used exactly once for the final evaluation. Training costs were small: "
    "52.0 s for M1, 0.1 s for M2 and 0.2 s for M3 on CPU (the VGG16 features were precomputed once)."
)

h2("2D F1 score and evaluation protocol")
para(
    "PNEUMONIA is the positive class. F1 is the binary F1 for PNEUMONIA. The decision threshold is "
    "selected on the validation split (maximising F1, ties broken toward 0.5) and then frozen for the "
    "test evaluation. Test-set F1 is reported with a 95% bootstrap confidence interval."
)
table(
    ["Model", "Precision", "Recall", "F1 score", "Accuracy", "ROC-AUC", "Test n"],
    [
        ["M1 HOG + RBF-SVM", f3(M[0]["test"]["precision"]), f3(M[0]["test"]["recall"]),
         f3(M[0]["test"]["f1"]), f3(M[0]["test"]["accuracy"]), f3(M[0]["test"]["roc_auc"]), "624"],
        ["M2 VGG16 + LogReg", f3(M[1]["test"]["precision"]), f3(M[1]["test"]["recall"]),
         f3(M[1]["test"]["f1"]), f3(M[1]["test"]["accuracy"]), f3(M[1]["test"]["roc_auc"]), "624"],
        ["M3 VGG16 + MLP", f3(M[2]["test"]["precision"]), f3(M[2]["test"]["recall"]),
         f3(M[2]["test"]["f1"]), f3(M[2]["test"]["accuracy"]), f3(M[2]["test"]["roc_auc"]), "624"],
    ],
    caption="Table 5 - performance on the held-out test set (thresholds tuned on validation)"
)
cm = sel["test"]
table(
    ["True class", "Predicted NORMAL (0)", "Predicted PNEUMONIA (1)"],
    [
        ["NORMAL (0)", f"{cm['tn']} (TN)", f"{cm['fp']} (FP)"],
        ["PNEUMONIA (1)", f"{cm['fn']} (FN)", f"{cm['tp']} (TP)"],
    ],
    caption="Table 6 - confusion matrix for M3 (VGG16 + MLP), the model selected for explanation"
)
figure(FIG / "fig2_training_eval.png",
       "Figure 2 - (a) M3 MLP-head learning curves (best epoch 2); (b) held-out test ROC curves for the "
       "three models, with the validation-selected threshold marked on each curve.", width=6.6)

h2("2E Comparison and model selected for XAI")
para(
    f"On the held-out test set M3 (VGG16 + MLP) achieves the highest F1 ({f3(sel['test']['f1'])}) "
    f"followed closely by M1 ({f3(M[0]['test']['f1'])}) and M2 ({f3(M[1]['test']['f1'])}). All three "
    "models show high recall but only moderate precision (0.77-0.79), because every model still produces "
    "a substantial number of false positives (97-115) - i.e. normal films flagged as pneumonia. This "
    "reflects the class imbalance and the difficulty of the test set. M3 was selected for explanation "
    "because it has the highest validation F1 among the two VGG16-based models (0.980) and, unlike the "
    "HOG/SVM baseline, exposes convolutional feature maps required by Grad-CAM."
)

# =========================================================================== #
# TASK 3
# =========================================================================== #
h1("Task 3 - First XAI method implementation (Grad-CAM)")

h2("3A Method choice and configuration")
para(
    "Grad-CAM (Selvaraju et al., 2017) is used first because it is gradient-based, localises evidence "
    "directly in the convolutional feature maps of the selected VGG16 model, and produces a "
    "class-discriminative heatmap [4]. It is implemented on the last convolutional layer of the frozen "
    "VGG16 backbone (torchvision features[29], the 512 x 14 x 14 post-ReLU map). The weight of each "
    "channel is the mean gradient of the explained-class logit with respect to that channel; the "
    "weighted sum is passed through ReLU, bilinearly upsampled to 224 x 224 and divided by its maximum "
    "for display."
)
para(
    "The explained class is the model's predicted class: PNEUMONIA when the model says pneumonia (logit "
    "+z), NORMAL when it says normal (logit -z). Configurations: target layer features[29]; target score "
    "= explained-class logit; gradients via autograd through the frozen backbone; heatmap normalised per "
    "image and blended with the grayscale radiograph (jet colormap, 62% strength)."
)

h2("3B Images selected for explanation")
para(
    "Four test cases were selected with the most confident model outcome of each type, using M3's "
    "predictions: C1 = true negative (most normal-looking NORMAL), C2 = true positive (most confident "
    "PNEUMONIA), C3 = false positive (NORMAL flagged PNEUMONIA with highest confidence), C4 = false "
    "negative (PNEUMONIA missed). Test images whose pixels duplicate another test image were excluded. "
    "The same four cases are reused for both methods."
)
table(
    ["Case / image ID", "True label", "Predicted label", "P(PNEUMONIA)", "Outcome"],
    [
        [f"C1 {cases[0]['image_id']}", "NORMAL (0)", "NORMAL (0)",
         f"{cases[0]['prob_pneumonia']:.5f}", "TN"],
        [f"C2 {cases[1]['image_id']}", "PNEUMONIA (1)", "PNEUMONIA (1)",
         f"{cases[1]['prob_pneumonia']:.5f}", "TP"],
        [f"C3 {cases[2]['image_id']}", "NORMAL (0)", "PNEUMONIA (1)",
         f"{cases[2]['prob_pneumonia']:.5f}", "FP"],
        [f"C4 {cases[3]['image_id']}", "PNEUMONIA (1)", "NORMAL (0)",
         f"{cases[3]['prob_pneumonia']:.5f}", "FN"],
    ],
    caption="Table 7 - case register reused for both explanation methods"
)

h2("3C Visual explanations")
figure(FIG / "fig3_gradcam.png",
       "Figure 3 - Grad-CAM applied to the four cases. Left: input X-ray; right: Grad-CAM overlay. The "
       "colour bar gives relative evidence (per-image maximum = 1; 0 = transparent).", width=5.2)

# =========================================================================== #
# TASK 4
# =========================================================================== #
h1("Task 4 - Written explanation of the first method (Grad-CAM)")

h2("4A Interpretation of individual cases")
for c, x in zip(cases, xai["cases"].values()):
    oid = c["outcome"]
    h3(f"Case {c['case']} ({oid}) - {c['image_id']}")
    para(
        f"True label {c['true_label']}, predicted {c['pred_label']}, P(PNEUMONIA) = "
        f"{c['prob_pneumonia']:.5f}. The explained class is "
        f"{'PNEUMONIA' if c['explained_class'] == 1 else 'NORMAL'} (the model's decision)."
    )
    if oid == "TN":
        para(
            "Observation: the heatmap is weak and diffuse, with the maximum activation near the upper "
            "edge of the field rather than inside the lungs. Interpretation: the model has little "
            "pneumonia evidence to point to, consistent with its near-zero pneumonia probability; what it "
            "does attend to is peripheral. Reliability: plausible for a normal film, but the peripheral "
            "focus is a warning that edge structure contributes to the 'normal' decision."
        )
    elif oid == "TP":
        para(
            "Observation: the strongest activation covers the mid-to-lower lung fields where pneumonia "
            "opacities typically appear. Interpretation: this is the most clinically plausible of the "
            "four cases - the model grounds its confident pneumonia prediction in lung parenchyma. "
            "Reliability: encouraging, but a single case cannot prove the model always looks at "
            "consolidation; the per-image normalisation also hides how strong the raw evidence is."
        )
    elif oid == "FP":
        para(
            "Observation: a confident pneumonia prediction (P = 1.00) is supported by a strong but "
            "peripherally located highlight that does not clearly correspond to a visible opacity in the "
            "radiograph. Interpretation: the model over-interprets normal or artefactual appearance as "
            "pneumonia. Reliability: this is the key failure mode - the explanation shows the model is "
            "confident for reasons that are hard to justify anatomically, which lowers deployment "
            "confidence."
        )
    else:  # FN
        para(
            "Observation: the model predicts NORMAL (P = 0.001) for a true pneumonia, and the explained "
            "'NORMAL' class draws attention to the peripheral/upper field while the infected region "
            "receives little weight. Interpretation: the model misses this pneumonia, so the explanation "
            "reveals what it used to conclude 'normal' rather than the pathology it failed to see. "
            "Reliability: a false negative is the more dangerous error clinically; this case shows the "
            "explanation alone cannot recover the missed finding."
        )

h2("4B Patterns across the selected images")
para(
    "Across the four cases a recurring pattern emerges: the strongest Grad-CAM activation is frequently "
    "located at or near the image border rather than centred on the lungs. Quantitatively, 34.2% of the "
    "top-20% most relevant pixels fall within a 16-pixel border ring on average, and the argmax of the "
    "map lies on an edge in several cases (C1 and C4). Correct cases (C1, C2) show more anatomically "
    "sensible localisation than incorrect cases (C3, C4), but the border reliance is present throughout. "
    "This is case-based evidence from four images and is indicative rather than a full dataset-wide "
    "characterisation."
)

h2("4C Reasoned judgement about reliability")
para(
    "What increases confidence: for the true positive the model grounds a confident pneumonia prediction "
    "in the lung fields, and the near-zero normal prediction in C1 is not spuriously 'hot'. What reduces "
    "confidence: substantial border attention (34% of top pixels), the diffuse/edge-localised maps on the "
    "errors, and the fact that Grad-CAM normalises per image so the magnitude of evidence is not "
    "comparable across cases. The observed logic is only partly reasonable: the model is strongly "
    "discriminative (AUC 0.926) but its explanations suggest it may partly rely on non-anatomical image "
    "cues. Before a hospital deployment decision, the border-reliance hypothesis should be tested on "
    "independent data and the highlighted regions reviewed by a radiologist; a convincing heatmap alone "
    "is not proof of clinical correctness."
)

# =========================================================================== #
# TASK 5
# =========================================================================== #
h1("Task 5 - Second XAI method implementation (RISE)")

h2("5A Method choice and comparison setup")
para(
    "RISE (Randomized Input Sampling for Explanation; Petsiuk et al., 2018) is chosen as the second "
    "method because it is model-agnostic and perturbation-based - a fundamentally different mechanism "
    "from the gradient-based Grad-CAM [5]. It works by masking random regions and averaging the model's "
    "explained-class probability over the masks, so it does not require gradients and provides an "
    "independent check on where the model looks. The same M3 checkpoint, the same four cases, the same "
    "predicted (explained) class and the same input preprocessing are reused so the two sets of "
    "explanations are directly comparable."
)

h2("5B Implementation settings")
table(
    ["Parameter", "Value used", "Reason or role"],
    [
        ["Number of masks", "2,000", "Trade-off between stability and cost"],
        ["Mask grid / probability", "8 x 8 grid, Bernoulli p = 0.5", "Standard RISE cell size; "
         "p = 0.5 keeps expected coverage balanced"],
        ["Masking baseline", "zero in ImageNet-normalised input (the mean colour)", "Neutral replacement "
         "for removed pixels"],
        ["Score aggregation", "q-weighted average of masks, normalised by max", "Saliency estimate for "
         "the explained class"],
        ["Seed", "42 (same masks for all cases)", "Reproducibility"],
    ],
    caption="Table 8 - configuration of the second XAI method (RISE)"
)
para(
    "Each of the 2,000 masks is fed through the full VGG16 + MLP model; the saliency map is the "
    "probability-weighted average of the masks. Two disjoint halves (odd/even masks) are kept to measure "
    "sampling stability. The 2,000 evaluations take roughly 3-4 minutes per case on CPU."
)

h2("5C Visual outputs")
figure(FIG / "fig4_rise.png",
       "Figure 4 - RISE applied to the same four cases in the same order as Figure 3. Left: input X-ray; "
       "right: RISE overlay (relative evidence, per-image maximum = 1).", width=5.2)

h2("5D Suitability relative to the first method")
para(
    "RISE is fully black-box: it needs only model forward passes, so it applies unchanged to any "
    "architecture, whereas Grad-CAM requires differentiable convolutional feature maps. Grad-CAM "
    "produces a smooth, high-resolution gradient map cheaply (one backward pass); RISE trades speed for "
    "a sampling-based estimate whose noise can be controlled by the mask count. RISE's 8 x 8 masks give "
    "coarser spatial structure but avoid the gradient-saturation and ReLU-suppression issues that can "
    "affect Grad-CAM. They are complementary: agreement where they overlap strengthens a finding, "
    "disagreement flags uncertainty."
)

# =========================================================================== #
# TASK 6
# =========================================================================== #
h1("Task 6 - Interpretation and comparison of XAI methods")

h2("6A Interpretation of the second method")
for c, x in zip(cases, xai["cases"].values()):
    h3(f"Case {c['case']} ({c['outcome']}) - {c['image_id']}")
    para(
        f"RISE highlights the regions whose masking most changes the explained-class probability "
        f"({'PNEUMONIA' if c['explained_class'] == 1 else 'NORMAL'}). The map is broader than Grad-CAM "
        f"and its maximum again tends to sit near the field edge in several cases. For the true positive "
        f"(C2) it emphasises the lower lung fields, consistent with Grad-CAM; for the false positive "
        f"(C3) it is diffuse with little anatomically specific structure; for the false negative (C4) it "
        f"points mostly at the periphery, echoing Grad-CAM's failure to centre on the pathology."
    )

h2("6B Comparison on the same predictions")
table(
    ["Aspect", "Grad-CAM (Task 3)", "RISE (Task 5)"],
    [
        ["Influential regions", "Sharp, localised; argmax often on lung fields (C2) or edges (C1, C4)",
         "Broader, smoother; emphasises lower lungs on C2, edges elsewhere"],
        ["Lung regions and artefacts", "34.2% of top-20% pixels on border ring",
         "50.2% of top-20% pixels on border ring"],
        ["Correct vs incorrect cases", "More anatomical on correct cases", "Similar tendency, less clear"],
        ["Clarity and resolution", "High resolution (224 x 224), crisp", "Coarser (8 x 8 masks)"],
        ["Sensitivity / stability", "Noise robustness Spearman r = 0.592",
         "Split-half Spearman r = 0.073"],
        ["Computation cost", "One backward pass (seconds)", "2,000 forward passes (3-4 min/case)"],
    ],
    caption="Table 9 - evidence-based comparison of the two explanation methods"
)
para(
    "The two methods agree only weakly on a pixel level: the mean Spearman rank correlation between the "
    "maps is 0.158 and the overlap of their top-20% most relevant pixels is 0.185. They agree on the "
    "broad picture for the clear true positive (both point to the lower lungs) but diverge on the "
    "border-dominated cases. This low agreement means the two explanations cannot be treated as "
    "independent confirmation of each other; rather, the shared finding - that both methods put a large "
    "share of attention on image borders - is itself the most important result."
)

h2("6C Trustworthiness and the hospital question")
para(
    "Taken together, the model results and the two explanations do not yet support confident hospital "
    "deployment. The strongest supporting evidence is that the deep model is discriminative "
    "(ROC-AUC 0.926, F1 0.871) and that, on the clearest positive case, both explanations centre on the "
    "lungs. The most consequential concern is the consistent border reliance - roughly a third to a half "
    "of the model's attention falls within 16 pixels of the image edge - which suggests it may be using "
    "laterality markers, image borders or other non-clinical cues rather than pulmonary pathology. "
    "Combined with a false-positive rate of 15.5% (97/624) and one missed pneumonia among the four "
    "examined cases, the present model is best treated as a screening aid rather than a diagnostic "
    "decision-maker. Before any deployment, the following are needed: evaluation on an independent "
    "external dataset, radiologist review of the highlighted regions, and an explicit test that the "
    "model does not rely on border/label artefacts (for example, by masking them)."
)

# =========================================================================== #
# CONCLUSION
# =========================================================================== #
h1("Conclusion")
para(
    f"Three models were trained on the same prepared splits and evaluated with binary F1. The VGG16 + MLP "
    f"transfer-learning model achieved the highest test F1 ({f3(sel['test']['f1'])}, ROC-AUC "
    f"{f3(sel['test']['roc_auc'])}), ahead of the HOG + SVM baseline ({f3(M[0]['test']['f1'])}) and the "
    f"VGG16 + logistic-regression probe ({f3(M[1]['test']['f1'])}). Grad-CAM and RISE were then applied "
    "to the selected model on four cases (TN, TP, FP, FN). Both methods localise the clear pneumonia "
    "correctly but also reveal substantial attention to image borders and only weak mutual agreement "
    "(Spearman 0.158). The decision logic is therefore only partly reasonable, and the main limitation is "
    "that the explanations indicate possible reliance on non-anatomical cues; further external validation "
    "and artefact checks are required before clinical use."
)

# =========================================================================== #
# REFERENCES
# =========================================================================== #
h1("References")
refs = [
    "Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). Identifying Medical Diagnoses and Treatable "
    "Diseases by Image-Based Deep Learning. Cell, 172(5), 1122-1131.",
    "Mooney, P. (2018). Chest X-Ray Images (Pneumonia). Kaggle. "
    "https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia",
    "Simonyan, K., & Zisserman, A. (2015). Very Deep Convolutional Networks for Large-Scale Image "
    "Recognition. ICLR.",
    "Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: "
    "Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV, 618-626.",
    "Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized Input Sampling for Explanation of "
    "Black-box Models. BMVC.",
    "Dalal, N., & Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. CVPR, 886-893.",
    "Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273-297.",
    "Our World in Data (2021). Pneumonia. https://ourworldindata.org/pneumonia",
    "Franquet, T. (2001). Imaging of pneumonia: trends and algorithms. European Respiratory Journal, "
    "18(1), 196-208.",
]
for i, r in enumerate(refs, 1):
    para(f"[{i}] {r}", size=10, space_after=2)

# =========================================================================== #
# APPENDIX A
# =========================================================================== #
h1("Appendix A - Reproducibility record")
table(
    ["Record", "Details"],
    [
        ["Code / notebook", "src/01_prepare_data.py ... src/07_compare_xai.py (Python). Scripts run in "
         "numeric order."],
        ["Environment and libraries", "Python 3.11; PyTorch 2.15 (CPU), torchvision, scikit-learn 1.9, "
         "scikit-image, NumPy, pandas, Matplotlib, Pillow; CPU only."],
        ["Data and seeds", "chest_xray.zip (2.46 GB); seed 42; 26 pool duplicates removed; test kept "
         "intact; manifest in outputs/results/manifest.csv."],
        ["Saved artefacts", "features_hog.npy, features_vgg16.pt, model_m1_hog_svm.joblib, "
         "model_m2_vgg_logreg.joblib, model_m3_vgg_mlp.pt, predictions.csv, metrics.json, "
         "gradcam_maps.npz, rise_maps.npz, xai_comparison.json."],
        ["Reproduction steps", "Run 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07; figures are written to "
         "outputs/figures and results to outputs/results."],
    ],
    caption="Reproducibility record for the implementation"
)

doc.save(str(OUT))
print("Saved report:", OUT)
