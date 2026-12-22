"""Assemble XAI_Assignment_3.ipynb from the pipeline scripts in src/.

Each script becomes a markdown header plus code cells, split at the module level
`# ===` separators. `config.py` and `xai_common.py` are written to src/ with
%%writefile so that the notebook imports exactly the same modules the scripts
use, and so that `config.PROJECT_ROOT` resolves to the working directory.

Run:  python src/build_notebook.py
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

SEPARATOR = re.compile(r"^#\s*[=\-]{5,}[\s#]*$")
TOPLEVEL = re.compile(r"^(def |class |@|if __name__)")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUT = ROOT / "XAI_Assignment_3.ipynb"

AUTHOR = "CHEN ZEKAI"
STUDENT_ID = "26059517"
DATE = "22 December 2026"
REPO = "https://github.com/26059517-boop/xai-assignment-3-chest-xray"

SCRIPTS = [
    ("01_prepare_data.py", "Task 1 - dataset audit, duplicate and leakage checks, split"),
    ("02_extract_features.py", "Task 1 and 2 - HOG and VGG16 fc7 features for every split"),
    ("03_train_models.py", "Task 2 - train and compare M1, M2 and M3 with binary F1"),
    ("04_select_cases.py", "Task 3 - select the four explanation cases"),
    ("05_gradcam.py", "Task 3 - Grad-CAM explanations for M3"),
    ("06_rise.py", "Task 5 - RISE explanations for the same cases"),
    ("07_compare_xai.py", "Task 5 and 6 - agreement, border reliance, stability, faithfulness"),
]

NOTE_AFTER = {
    "05_gradcam.py": (
        "Task 4 - written explanation",
        "The four Grad-CAM maps produced above are interpreted case by case in the "
        "accompanying report: section 4A covers the observation, the interpretation and the "
        "reliability of each case, 4B the pattern that runs across all four, and 4C the "
        "judgement about whether the model logic is acceptable for a hospital. Appendix B "
        "of the report adds the stability and faithfulness measurements computed by 07_compare_xai.py.",
    ),
    "07_compare_xai.py": (
        "Task 6 - comparison and trustworthiness",
        "Sections 6A to 6C of the report interpret the RISE outputs and set them against "
        "Grad-CAM using Table 9, which reports the quantitative comparison printed by this "
        "script. The conclusion drawn there is that neither method localises pathology "
        "reliably on these four cases and that the model should not be used as a diagnostic "
        "decision maker on this evidence.",
    ),
}


def cell_md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def cell_code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def strip_docstring(source: str) -> tuple[str, str]:
    """Return (docstring, source without the module docstring)."""
    tree = ast.parse(source)
    doc = ast.get_docstring(tree) or ""
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant):
        node = tree.body[0]
        lines = source.splitlines()
        lines = lines[: node.lineno - 1] + lines[node.end_lineno :]
        source = "\n".join(lines)
    return doc, source.lstrip("\n")


def has_code(chunk: list[str]) -> bool:
    return any(line.strip() and not line.strip().startswith("#") for line in chunk)


def split_code(source: str) -> list[str]:
    """Split at module level separators, decorators, defs, classes and the main guard."""
    chunks: list[list[str]] = [[]]
    for line in source.splitlines():
        starts_block = bool(TOPLEVEL.match(line))
        if starts_block:
            previous = next((ln for ln in reversed(chunks[-1]) if ln.strip()), "")
            if previous.startswith("@") and line.startswith(("def ", "class ")):
                starts_block = False
            if not has_code(chunks[-1]):
                starts_block = False
        if (SEPARATOR.match(line) and has_code(chunks[-1])) or (starts_block and chunks[-1]):
            chunks.append([line])
        else:
            chunks[-1].append(line)
    out = []
    for chunk in chunks:
        text = "\n".join(chunk).strip("\n")
        if text.strip():
            out.append(text)
    return out


def fmt(value: float, nd: int = 3) -> str:
    return f"{value:.{nd}f}"


def results_markdown() -> str:
    metrics = json.loads((ROOT / "outputs" / "results" / "metrics.json").read_text())
    xai = json.loads((ROOT / "outputs" / "results" / "xai_comparison.json").read_text())
    s = xai["summary_mean"]
    ring = 1 - ((224 - 32) / 224) ** 2

    display = {
        "M1": "M1 HOG + RBF-SVM",
        "M2": "M2 VGG16 fc7 + logistic regression",
        "M3": "M3 VGG16 fc7 + MLP head",
    }
    rows = [
        "| Model | F1 | Precision | Recall | ROC-AUC | Validation-tuned threshold |",
        "|---|---|---|---|---|---|",
    ]
    for key in ("M1", "M2", "M3"):
        t = metrics[key]["test"]
        rows.append(
            f"| {display[key]} | {fmt(t['f1'])} | {fmt(t['precision'])} | {fmt(t['recall'])} | "
            f"{fmt(t['roc_auc'])} | {fmt(metrics[key]['threshold'], 3)} |"
        )

    table = "\n".join(rows)
    return f"""## Results obtained in the run reported here

Held-out test set, 624 images, PNEUMONIA as the positive class, decision threshold
chosen on the validation split by maximising binary F1. The values below are read
from `outputs/results/metrics.json` when this notebook is built, so they match the
figures and tables in the report.

{table}

Explanation agreement and faithfulness over the same four cases (mean of the four):

| Check | Value | Reference point |
|---|---|---|
| Rank correlation between Grad-CAM and RISE | {fmt(s['spearman'])} | 1.0 = identical ranking |
| Overlap of the top 20% of pixels (IoU) | {fmt(s['top20_iou'])} | 1.0 = identical selection |
| Grad-CAM top-20% pixels inside the 16 px border ring | {fmt(s['gradcam_border_fraction'])} | {fmt(ring)} = random ranking |
| RISE top-20% pixels inside the 16 px border ring | {fmt(s['rise_border_fraction'])} | {fmt(ring)} = random ranking |
| Deletion AUC, Grad-CAM | {fmt(s['deletion_auc_gradcam'])} | 0 = faithful |
| Deletion AUC, RISE | {fmt(s['deletion_auc_rise'])} | 0 = faithful |
| Insertion AUC, Grad-CAM | {fmt(s['insertion_auc_gradcam'])} | 1 = faithful |
| Insertion AUC, RISE | {fmt(s['insertion_auc_rise'])} | 1 = faithful |
| Grad-CAM ranking stability under input noise (5 seeds) | {fmt(s['gradcam_noise_spearman_mean'])} | 1.0 = stable |
| RISE stability, two independent mask sets | {fmt(s['rise_split_half_spearman'])} | 1.0 = stable |

The border ring is the 16-pixel frame of a 224 x 224 image, which is
{ring:.1%} of the area; 26.5% of a randomly ranked map would fall inside it.
"""


def main() -> None:
    cells: list[dict] = []

    cells.append(cell_md(
        f"""# Assignment 3 - Pneumonia classification and explanation of chest X-ray predictions

**Student:** {AUTHOR}  
**Student ID:** {STUDENT_ID}  
**Date:** {DATE}  
**Code repository:** {REPO}

This notebook reproduces the pipeline reported in `XAI_Assignment_3_Report.docx`.
It covers the six assessed tasks in order: data preparation (Task 1), three model
comparison with F1 (Task 2), Grad-CAM (Task 3 and 4), RISE (Task 5) and the
comparison of the two explanation methods (Task 6).

Dataset: Chest X-Ray Images (Pneumonia), Kermany et al. (2018), distributed on
Kaggle as `paultimothymooney/chest-xray-pneumonia`."""
    ))

    cells.append(cell_md(
        """## How to run

**In Colab.** Run the two setup cells below, then provide the dataset. The simplest
route is to upload a `kaggle.json` API token and let the notebook download the
archive into `data/chest_xray`.

**Locally.** Install the requirements, put the archive in `data/chest_xray`, and
run the cells in order. Set the environment variable `XAI3_DATA` to point at a
different location. Everything runs on CPU; a GPU is not required.

Runtime is dominated by `02_extract_features.py`, which pushes 5,830 images through
VGG16 once (about 20 minutes on a laptop CPU), and by `06_rise.py`, which evaluates
2,000 masks per case. The scripts write their outputs to `outputs/results/`,
`outputs/xai/` and `outputs/figures/`, and each stage can be re-run on its own
because every stage reads the artefacts saved by the previous one."""
    ))

    cells.append(cell_code(
        """import subprocess, sys

if "google.colab" in sys.modules:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "torch", "torchvision",
         "scikit-learn", "scikit-image", "pandas", "matplotlib", "pillow", "joblib"],
        check=True,
    )
    print("Colab dependencies installed")
else:
    print("Local environment - using the installed packages")"""
    ))

    cells.append(cell_code(
        """import os, sys
from pathlib import Path

# config.py resolves the project root as the parent of its own directory, so the
# two module files written below must live in ./src and the cwd must be the root.
os.makedirs("src", exist_ok=True)
os.makedirs("data", exist_ok=True)
if "src" not in sys.path:
    sys.path.insert(0, "src")
print("Working directory:", Path.cwd())"""
    ))

    for module in ("config.py", "xai_common.py"):
        text = (SRC / module).read_text(encoding="utf-8")
        cells.append(cell_md(f"### Support module `src/{module}`\n\nWritten to disk so that the task cells import it exactly as the scripts do."))
        cells.append(cell_code(f"%%writefile src/{module}\n{text}"))

    cells.append(cell_md(
        """### Dataset

The archive holds a `train`, a `val` and a `test` folder, each with `NORMAL` and
`PNEUMONIA` subfolders. The supplied `val` folder has only 16 images, so the
pipeline merges it into the training pool and re-splits 85:15 with seed 42, leaving
the official test folder untouched as the held-out set.

Uncomment the Kaggle route in Colab; locally just place the folders under
`data/chest_xray`."""
    ))

    cells.append(cell_code(
        """# Colab: upload kaggle.json first, then uncomment the two lines below.
# !mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
# !kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data --unzip

import os
from pathlib import Path

data_root = Path(os.environ.get("XAI3_DATA", "data/chest_xray"))
print("Data root:", data_root.resolve(), "| exists:", data_root.exists())
if data_root.exists():
    for split in ("train", "val", "test"):
        folder = data_root / split
        if folder.exists():
            counts = {c.name: len(list(c.glob("*.jpeg"))) + len(list(c.glob("*.jpg"))) + len(list(c.glob("*.png")))
                      for c in folder.iterdir() if c.is_dir()}
            print(f"  {split}: {counts}")"""
    ))

    for i, (name, title) in enumerate(SCRIPTS, start=1):
        source = (SRC / name).read_text(encoding="utf-8")
        doc, body = strip_docstring(source)
        quoted = "\n".join("> " + line if line.strip() else ">" for line in doc.splitlines())
        cells.append(cell_md(f"## {title}\n\n`src/{name}`\n\n{quoted}"))
        for chunk in split_code(body):
            cells.append(cell_code(chunk))
        if name in NOTE_AFTER:
            heading, text = NOTE_AFTER[name]
            cells.append(cell_md(f"### {heading}\n\n{text}"))

    cells.append(cell_md(results_markdown()))

    cells.append(cell_code(
        """# Show the figures the pipeline wrote, if they are present.
import json
from pathlib import Path
from IPython.display import Image, Markdown, display

fig_dir = Path("outputs/figures")
order = ["fig1_class_examples.png", "fig2_training_eval.png", "fig3_gradcam.png",
         "fig4_rise.png", "figB1_xai_checks.png"]
for name in order:
    path = fig_dir / name
    if path.exists():
        display(Markdown(f"**{name}**"))
        display(Image(filename=str(path)))
    else:
        print("not found (run the pipeline first):", path)

scores = Path("outputs/results/metrics.json")
if scores.exists():
    display(Markdown("**outputs/results/metrics.json**"))
    print(json.dumps(json.loads(scores.read_text()), indent=2)[:2000])"""
    ))

    cells.append(cell_md(
        """## Supporting files in the repository

`build_report.py` regenerates the Word report from the saved JSON and CSV results,
`build_notebook.py` regenerates this notebook from the scripts, and `README.md`
lists the run order and the dependencies. The report itself is submitted alongside
this notebook and is not produced by the cells above."""
    ))

    notebook = {
        "cells": [dict(cell, id=f"c{index:03d}") for index, cell in enumerate(cells)],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {"provenance": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Saved notebook: {OUT}")
    print(f"cells: {len(cells)} (code {sum(1 for c in cells if c['cell_type']=='code')})")


if __name__ == "__main__":
    main()
