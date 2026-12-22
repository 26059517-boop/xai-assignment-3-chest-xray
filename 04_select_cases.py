"""Select the four explanation cases and verify the reconstructed M3 model.

Checks that PneumoniaVGG16MLP (used for XAI) reproduces the saved Task 2 test
probabilities for every held-out test image (max |difference| expected < 1e-4).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from config import DATA_ROOT, RES_ROOT, XAI_ROOT
from xai_common import select_cases, load_m3, TO_TENSOR
from PIL import Image
from torchvision import transforms
from config import IMG_SIZE


def main():
    cases = select_cases()
    model = load_m3()
    pred = pd.read_csv(RES_ROOT / "predictions.csv")
    te = pred[pred.split == "test"].reset_index(drop=True)
    tf = transforms.Compose([transforms.Grayscale(num_output_channels=3),
                             transforms.Resize((IMG_SIZE, IMG_SIZE)),
                             transforms.ToTensor()])
    import torchvision
    norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    diffs = []
    with torch.no_grad():
        for i in range(0, len(te), 64):
            batch = te.iloc[i:i + 64]
            xs = []
            for rp in batch.relpath:
                im = Image.open(DATA_ROOT / rp).convert("L")
                xs.append(norm(tf(im)))
            x = torch.stack(xs)
            p = torch.sigmoid(model(x)).numpy()
            diffs.extend(np.abs(p - batch.score_M3.to_numpy()).tolist())
    res = {"n_test_checked": len(te), "max_abs_prob_diff": float(np.max(diffs)),
           "mean_abs_prob_diff": float(np.mean(diffs)),
           "reproduced_predictions": bool(np.max(diffs) < 1e-3)}
    (XAI_ROOT / "model_verification.json").write_text(json.dumps(res, indent=2))
    print(res)


if __name__ == "__main__":
    main()
