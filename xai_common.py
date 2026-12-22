"""Shared model / image helpers for the XAI tasks (Grad-CAM and RISE).

Selected model: M3 = frozen VGG16 (conv blocks + fc6/fc7) with the trained MLP
head on the 4096-d fc7 features.  The exact checkpoint and input pipeline of
Task 2 are reused so every explanation refers to the same predictions.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from config import (DATA_ROOT, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, RES_ROOT,
                    XAI_ROOT)

DEVICE = torch.device("cpu")


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class MLPHead(nn.Module):
    def __init__(self, in_dim=4096, hidden=512, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 128), nn.ReLU(), nn.Dropout(dropout / 2),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


class PneumoniaVGG16MLP(nn.Module):
    """Full M3 network: VGG16 conv trunk -> fc6/fc7 -> z-score -> MLP head."""

    def __init__(self, ckpt_path=None):
        super().__init__()
        ck = torch.load(ckpt_path or (RES_ROOT / "model_m3_vgg_mlp.pt"), weights_only=False)
        # Backbone = the same frozen ImageNet VGG16 used for feature extraction.
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        self.features = vgg.features
        self.avgpool = vgg.avgpool
        self.fc = nn.Sequential(*list(vgg.classifier[:6]))  # fc6-relu-drop-fc7-relu-drop
        self.head = MLPHead(ck["in_dim"], ck["hidden"], ck["dropout"])
        self.head.load_state_dict(ck["state_dict"])
        self.register_buffer("scaler_mean", torch.tensor(np.asarray(ck["scaler_mean"]), dtype=torch.float32))
        self.register_buffer("scaler_scale", torch.tensor(np.asarray(ck["scaler_scale"]), dtype=torch.float32))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    # -- pieces ---------------------------------------------------------------
    def features_to_fc(self, x):
        """x -> (last-conv feature map, 4096-d fc7+ReLU features)."""
        fmap = self.features(x)               # after ReLU at index 29 + pool at 30
        # Recompute the pre-pool map for Grad-CAM separately when needed.
        flat = torch.flatten(self.avgpool(fmap), 1)
        feat = self.fc(flat)
        return fmap, feat

    def head_logit(self, feat):
        z = (feat - self.scaler_mean) / self.scaler_scale
        return self.head(z)

    def forward(self, x):
        _, feat = self.features_to_fc(x)
        return self.head_logit(feat)

    # -- Grad-CAM path ---------------------------------------------------------
    def conv_activation(self, x):
        """Return the post-ReLU activation of the last conv layer (index 29)."""
        a = x
        for i, layer in enumerate(self.features):
            a = layer(a)
            if i == 29:
                return a
        return a

    def logit_from_conv(self, act):
        pooled = self.avgpool(self.features[30](act))
        feat = self.fc(torch.flatten(pooled, 1))
        return self.head_logit(feat)


def load_m3():
    torch.set_num_threads(16)
    m = PneumoniaVGG16MLP()
    m.eval()
    return m


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
TO_TENSOR = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_xray(relpath):
    """Return (normalized model input 1x3x224x224, display grayscale 224x224 in [0,1])."""
    img = Image.open(DATA_ROOT / relpath).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    disp = np.asarray(img, dtype=np.float32) / 255.0
    x = TO_TENSOR(img).unsqueeze(0)
    return x, disp


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# --------------------------------------------------------------------------- #
# Overlay helper
# --------------------------------------------------------------------------- #
def make_overlay(display, heat, cmap="jet", strength=0.62, gamma=0.75):
    """Blend a [0,1] heatmap over a grayscale image; zero heat leaves the image unchanged."""
    display = np.clip(display, 0, 1)
    base = np.repeat(display[..., None], 3, axis=-1)
    h = np.clip(heat, 0, 1) ** gamma
    alpha = strength * h
    col = plt.get_cmap(cmap)(h)[..., :3]
    return np.clip(base * (1 - alpha[..., None]) + col * alpha[..., None], 0, 1)


def overlay_colorbar_axis(fig, cax, label="Relative evidence (per-image max = 1)"):
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(label, fontsize=7.5)
    cb.set_ticks([0, 0.5, 1.0]); cb.ax.tick_params(labelsize=7)
    return cb


# --------------------------------------------------------------------------- #
# Case register
# --------------------------------------------------------------------------- #
CASE_RULES = {
    "C1": ("TN", "smallest P(PNEUMONIA) among correct NORMAL predictions"),
    "C2": ("TP", "largest P(PNEUMONIA) among correct PNEUMONIA predictions"),
    "C3": ("FP", "largest P(PNEUMONIA) among NORMAL images predicted PNEUMONIA"),
    "C4": ("FN", "smallest P(PNEUMONIA) among PNEUMONIA images predicted NORMAL"),
}


def select_cases():
    """Most confident test example of each outcome (TN, TP, FP, FN) for M3.

    Test images whose decoded pixels are duplicated within the test folder are
    excluded from selection (6 records) so each case is a distinct radiograph.
    """
    pred = pd.read_csv(RES_ROOT / "predictions.csv")
    man = pd.read_csv(RES_ROOT / "manifest.csv")[["uid", "sha256_pixels"]]
    pred = pred.merge(man, on="uid", how="left")
    te = pred[pred.split == "test"].copy()
    dups = te.duplicated("sha256_pixels", keep=False)
    te = te[~dups].copy()
    score = te["score_M3"]
    cases = []
    idx = {
        "C1": te[(te.label == 0) & (te.pred_M3 == 0)].sort_values(["score_M3", "image_id"], kind="mergesort").index[0],
        "C2": te[(te.label == 1) & (te.pred_M3 == 1)].sort_values(["score_M3", "image_id"], ascending=[False, True], kind="mergesort").index[0],
        "C3": te[(te.label == 0) & (te.pred_M3 == 1)].sort_values(["score_M3", "image_id"], ascending=[False, True], kind="mergesort").index[0],
        "C4": te[(te.label == 1) & (te.pred_M3 == 0)].sort_values(["score_M3", "image_id"], kind="mergesort").index[0],
    }
    m = json.loads((RES_ROOT / "metrics.json").read_text())
    thr = m["M3"]["threshold"]
    for cid, i in idx.items():
        r = te.loc[i]
        outcome, rule = CASE_RULES[cid]
        assert outcome == ("TN" if r.label == 0 and r.pred_M3 == 0 else
                           "TP" if r.label == 1 and r.pred_M3 == 1 else
                           "FP" if r.label == 0 and r.pred_M3 == 1 else "FN")
        cases.append({
            "case": cid, "uid": r.uid, "image_id": r.image_id, "relpath": r.relpath,
            "true_label": int(r.label), "pred_label": int(r.pred_M3),
            "prob_pneumonia": float(r.score_M3),
            "prob_m1": float(r.score_M1), "prob_m2": float(r.score_M2),
            "outcome": outcome, "selection_rule": rule,
            "explained_class": int(r.pred_M3),
            "threshold": float(thr),
        })
    (XAI_ROOT / "cases.json").write_text(json.dumps(cases, indent=2))
    pd.DataFrame(cases).to_csv(RES_ROOT / "case_register.csv", index=False)
    for c in cases:
        print(f"{c['case']} {c['outcome']} | {c['image_id']} | true={c['true_label']} "
              f"pred={c['pred_label']} | P(PN)={c['prob_pneumonia']:.6f}")
    return cases


def load_cases():
    p = XAI_ROOT / "cases.json"
    if not p.exists():
        return select_cases()
    return json.loads(p.read_text())
