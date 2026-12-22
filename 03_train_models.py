"""Task 2 - train and compare three models on the same prepared splits.

M1  HOG (8100-d handcrafted) + RBF-kernel SVM            [classical ML baseline]
M2  frozen VGG16 fc7 features + L2 logistic regression  [linear probe / ML]
M3  frozen VGG16 fc7 features + 2-layer MLP head          [transfer-learned DL head]

Protocol
* Fit on `train`, choose hyperparameters/checkpoint and the PNEUMONIA decision
  threshold on `val` (maximising binary F1), evaluate once on `test`.
* Class imbalance (~74% PNEUMONIA in train) is handled with balanced class
  weights / positive-class weights.
* Positive class = PNEUMONIA (label 1). F1 is binary F1 for PNEUMONIA.

Run:  python src/03_train_models.py
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from config import FIG_ROOT, RES_ROOT, SEED

torch.manual_seed(SEED)
np.random.seed(SEED)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def best_threshold(y_true, score, lo=0.01, hi=0.99):
    """Threshold that maximises binary F1 for PNEUMONIA on the given split."""
    grid = np.unique(np.concatenate([
        np.linspace(lo, hi, 197),
        np.quantile(score, np.linspace(0.005, 0.995, 199)),
    ]))
    f1s = np.array([f1_score(y_true, (score >= t).astype(int), zero_division=0) for t in grid])
    best = f1s.max()
    # among ties choose the threshold closest to 0.5
    cand = grid[np.isclose(f1s, best)]
    return float(cand[np.argmin(np.abs(cand - 0.5))]), float(best)


def binary_metrics(y_true, score, thr):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = {
        "threshold": float(thr),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, score)),
        "pr_auc": float(average_precision_score(y_true, score)),
        "n": int(len(y_true)),
    }
    return out


def bootstrap_f1_ci(y_true, pred, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(f1_score(y_true[idx], pred[idx], zero_division=0))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# --------------------------------------------------------------------------- #
# M3: MLP head on frozen VGG16 features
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


def train_mlp(Xtr, ytr, Xva, yva, Xte, epochs=120, batch=64, lr=1e-3, wd=1e-2,
              hidden=512, dropout=0.4, patience=15):
    torch.manual_seed(SEED)
    # scaler fitted on training data only
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = torch.tensor(scaler.transform(Xtr), dtype=torch.float32)
    Xva_s = torch.tensor(scaler.transform(Xva), dtype=torch.float32)
    Xte_s = torch.tensor(scaler.transform(Xte), dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    yva_np = np.asarray(yva)

    ds = TensorDataset(Xtr_s, ytr_t)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    model = MLPHead(Xtr.shape[1], hidden, dropout)
    n_pos = float(ytr.sum()); n_neg = float(len(ytr) - n_pos)
    pos_weight = torch.tensor(n_neg / n_pos)          # <1 because PNEUMONIA is the majority
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = []
    best_auc, best_state, best_epoch = -1.0, None, -1
    for ep in range(1, epochs + 1):
        model.train(); run_loss = 0.0; nb = 0
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward(); opt.step()
            run_loss += float(loss.item()) * len(xb); nb += len(xb)
        sched.step()
        model.eval()
        with torch.no_grad():
            va_logit = model(Xva_s).numpy()
            va_prob = 1.0 / (1.0 + np.exp(-va_logit))
            va_loss = float(nn.functional.binary_cross_entropy_with_logits(
                model(Xva_s), torch.tensor(yva_np, dtype=torch.float32), pos_weight=pos_weight).item())
        auc = roc_auc_score(yva_np, va_prob)
        thr, vf1 = best_threshold(yva_np, va_prob)
        f1_05 = f1_score(yva_np, (va_prob >= 0.5).astype(int), zero_division=0)
        history.append({"epoch": ep, "train_loss": run_loss / nb, "val_loss": va_loss,
                        "val_roc_auc": float(auc), "val_f1_tuned": float(vf1),
                        "val_f1_0.5": float(f1_05), "lr": float(opt.param_groups[0]["lr"])})
        if auc > best_auc:
            best_auc, best_epoch = float(auc), ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep - best_epoch >= patience:
            break
        if ep % 10 == 0 or ep == 1:
            print(f"    epoch {ep:3d} | train loss {run_loss / nb:.4f} | val loss {va_loss:.4f} "
                  f"| val AUC {auc:.4f} | val F1 {vf1:.4f} (best ep {best_epoch})")
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        def prob(Xs):
            return (1.0 / (1.0 + torch.exp(-model(Xs)))).numpy()
        p_tr, p_va, p_te = prob(Xtr_s), prob(Xva_s), prob(Xte_s)
    return model, scaler, history, {"p_train": p_tr, "p_val": p_va, "p_test": p_te,
                                    "best_epoch": best_epoch, "best_val_auc": best_auc,
                                    "pos_weight": float(pos_weight.item())}


# --------------------------------------------------------------------------- #
def main():
    manifest = pd.read_csv(RES_ROOT / "manifest.csv")
    y = manifest["label"].to_numpy()
    split = manifest["split"].to_numpy()
    tr, va, te = split == "train", split == "val", split == "test"
    print(f"train {tr.sum()} | val {va.sum()} | test {te.sum()}")

    Fvgg = torch.load(RES_ROOT / "features_vgg16.pt")["features"].numpy().astype(np.float32)
    Fhog = np.load(RES_ROOT / "features_hog.npy").astype(np.float32)
    assert len(Fvgg) == len(Fhog) == len(manifest)

    metrics = {"protocol": {
        "positive_class": "PNEUMONIA (label 1)", "f1_mode": "binary F1 for PNEUMONIA",
        "threshold_rule": "maximise binary F1 on validation split; then frozen for test",
        "train_n": int(tr.sum()), "val_n": int(va.sum()), "test_n": int(te.sum()),
        "seed": SEED}}
    scores = {}
    timings = {}

    # ------------------------------ M1: HOG + RBF-SVM -----------------------
    print("\n[M1] HOG + RBF-SVM")
    t0 = time.time()
    m1_path = RES_ROOT / "model_m1_hog_svm.joblib"
    if m1_path.exists():
        m1 = joblib.load(m1_path)
    else:
        m1 = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(C=10.0, gamma="scale", kernel="rbf", class_weight="balanced",
                        probability=True, random_state=SEED, cache_size=3000)),
        ])
        m1.fit(Fhog[tr], y[tr])
        joblib.dump(m1, m1_path)
    scores["M1"] = {"train": m1.predict_proba(Fhog[tr])[:, 1],
                    "val": m1.predict_proba(Fhog[va])[:, 1],
                    "test": m1.predict_proba(Fhog[te])[:, 1]}
    timings["M1"] = time.time() - t0
    print(f"  fit/predict time {timings['M1']:.1f}s")

    # ------------------------------ M2: VGG16 + LogisticRegression ----------
    print("\n[M2] VGG16 features + L2 logistic regression")
    t0 = time.time()
    m2_path = RES_ROOT / "model_m2_vgg_logreg.joblib"
    if m2_path.exists():
        m2 = joblib.load(m2_path)
    else:
        best = None
        for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]:
            pipe = Pipeline([("scaler", StandardScaler()),
                             ("clf", LogisticRegression(C=C, class_weight="balanced",
                                                        max_iter=3000, solver="lbfgs"))])
            pipe.fit(Fvgg[tr], y[tr])
            pv = pipe.predict_proba(Fvgg[va])[:, 1]
            auc = roc_auc_score(y[va], pv)
            thr, vf1 = best_threshold(y[va], pv)
            print(f"  C={C:<6} val AUC={auc:.4f} val F1={vf1:.4f} (thr={thr:.3f})")
            if best is None or (vf1, auc) > (best[0], best[1]):
                best = (vf1, auc, C, pipe)
        m2 = best[3]
        print(f"  selected C={best[2]}")
        joblib.dump({"model": m2, "C": best[2]}, m2_path)
    if isinstance(m2, dict):
        m2 = m2["model"]
    scores["M2"] = {"train": m2.predict_proba(Fvgg[tr])[:, 1],
                    "val": m2.predict_proba(Fvgg[va])[:, 1],
                    "test": m2.predict_proba(Fvgg[te])[:, 1]}
    timings["M2"] = time.time() - t0
    print(f"  elapsed {timings['M2']:.1f}s")

    # ------------------------------ M3: VGG16 + MLP head ---------------------
    print("\n[M3] VGG16 features + MLP head")
    t0 = time.time()
    ck_path = RES_ROOT / "model_m3_vgg_mlp.pt"
    if ck_path.exists():
        ck = torch.load(ck_path, weights_only=False)
        scaler = StandardScaler()
        scaler.mean_ = ck["scaler_mean"]; scaler.scale_ = ck["scaler_scale"]
        model = MLPHead(4096, ck["hidden"], ck["dropout"])
        model.load_state_dict(ck["state_dict"]); model.eval()
        with torch.no_grad():
            def _p(X):
                Xs = torch.tensor(scaler.transform(X), dtype=torch.float32)
                return torch.sigmoid(model(Xs)).numpy()
            p_tr, p_va, p_te = _p(Fvgg[tr]), _p(Fvgg[va]), _p(Fvgg[te])
        history = ck["history"]; best_epoch = ck["best_epoch"]
        pos_weight = ck["pos_weight"]
    else:
        model, scaler, history, info = train_mlp(Fvgg[tr], y[tr], Fvgg[va], y[va], Fvgg[te])
        p_tr, p_va, p_te = info["p_train"], info["p_val"], info["p_test"]
        best_epoch, pos_weight = info["best_epoch"], info["pos_weight"]
        torch.save({"state_dict": model.state_dict(), "hidden": 512, "dropout": 0.4,
                    "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_,
                    "history": history, "best_epoch": best_epoch,
                    "pos_weight": pos_weight, "in_dim": 4096}, ck_path)
    scores["M3"] = {"train": p_tr, "val": p_va, "test": p_te}
    timings["M3"] = time.time() - t0
    print(f"  best epoch {best_epoch} (val ROC-AUC selection) | elapsed {timings['M3']:.1f}s")

    # ------------------------------ thresholds & metrics ---------------------
    pred_rows = manifest[["uid", "image_id", "relpath", "split", "class_name", "label"]].copy()
    for name in ("M1", "M2", "M3"):
        s_va, s_te = scores[name]["val"], scores[name]["test"]
        thr, vf1 = best_threshold(y[va], s_va)
        m_va = binary_metrics(y[va], s_va, thr)
        m_te = binary_metrics(y[te], s_te, thr)
        m_te["f1_ci95"] = bootstrap_f1_ci(y[te], (s_te >= thr).astype(int))
        m_tr = binary_metrics(y[tr], scores[name]["train"], thr)
        # default 0.5 for transparency
        m_te_05 = binary_metrics(y[te], s_te, 0.5)
        m_va_05 = binary_metrics(y[va], s_va, 0.5)
        metrics[name] = {"threshold": thr, "val": m_va, "test": m_te,
                         "train_at_threshold": m_tr, "val_at_0.5": m_va_05,
                         "test_at_0.5": m_te_05, "fit_seconds": timings[name]}
        # place scores in manifest order
        col = np.empty(len(manifest)); col[tr] = scores[name]["train"]
        col[va] = scores[name]["val"]; col[te] = scores[name]["test"]
        pred_rows[f"score_{name}"] = col
        pred_rows[f"pred_{name}"] = (col >= thr).astype(int)
        print(f"\n{name}: thr={thr:.3f} | val F1={m_va['f1']:.4f} (P={m_va['precision']:.4f} R={m_va['recall']:.4f})"
              f" | test F1={m_te['f1']:.4f} CI={m_te['f1_ci95']} "
              f"(P={m_te['precision']:.4f} R={m_te['recall']:.4f} acc={m_te['accuracy']:.4f} "
              f"AUC={m_te['roc_auc']:.4f}) | test@0.5 F1={m_te_05['f1']:.4f} | "
              f"cm TN={m_te['tn']} FP={m_te['fp']} FN={m_te['fn']} TP={m_te['tp']}")

    # Select the model for XAI *before looking at test performance*:
    # among the two VGG16-based (deep) models, take the one with the higher
    # validation binary F1.  M1 is a handcrafted-feature classical baseline and
    # has no convolutional feature maps for Grad-CAM; its validation F1 is
    # reported for the comparison but it is not a candidate for Grad-CAM.
    ranking = sorted(["M1", "M2", "M3"], key=lambda k: metrics[k]["val"]["f1"], reverse=True)
    deep_ranking = [k for k in ranking if k in ("M2", "M3")]
    metrics["selection"] = {
        "ranking_by_val_f1": ranking,
        "deep_models_ranking_by_val_f1": deep_ranking,
        "selected": deep_ranking[0],
        "reason": ("higher validation binary F1 for PNEUMONIA among the two VGG16-based "
                   "models (M2, M3), fixed before test evaluation; the selected model must "
                   "expose convolutional feature maps for Grad-CAM"),
    }
    print("\nValidation F1 ranking (all):", [(k, round(metrics[k]["val"]["f1"], 4)) for k in ranking])
    print("Deep-model validation ranking:", deep_ranking, "-> selected for XAI:", deep_ranking[0])

    pred_rows.to_csv(RES_ROOT / "predictions.csv", index=False)
    (RES_ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if ck_path.exists():
        ck = torch.load(ck_path, weights_only=False)
        if "history" in ck:
            pd.DataFrame(ck["history"]).to_csv(RES_ROOT / "mlp_history.csv", index=False)

    # ------------------------------ Figure 2: curves -------------------------
    make_fig2(manifest, scores, metrics, tr, va, te)


def make_fig2(manifest, scores, metrics, tr, va, te):
    y = manifest["label"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    # (a) MLP training curves
    hist_path = RES_ROOT / "mlp_history.csv"
    if hist_path.exists():
        h = pd.read_csv(hist_path)
        ax = axes[0]
        ax.plot(h["epoch"], h["train_loss"], label="Train loss (weighted BCE)", color="#1f77b4", lw=1.8)
        ax.plot(h["epoch"], h["val_loss"], label="Validation loss", color="#d62728", lw=1.8)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.set_title("(a) M3 MLP head learning curves", fontsize=10)
        ax2 = ax.twinx()
        ax2.plot(h["epoch"], h["val_roc_auc"], label="Validation ROC-AUC", color="#2ca02c", lw=1.8, ls="--")
        ax2.set_ylabel("Validation ROC-AUC"); ax2.set_ylim(0.9, 1.0)
        best_ep = int(h.loc[h["val_roc_auc"].idxmax(), "epoch"])
        ax.axvline(best_ep, color="#888888", ls=":", lw=1)
        ax.text(best_ep + 1, ax.get_ylim()[1] * 0.95, f"best epoch = {best_ep}", fontsize=7.5, color="#555555")
        lines, labels = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(lines + l2, labels + lb2, fontsize=7.5, loc="center right")
        ax.set_xlim(1, int(h["epoch"].max()))
    # (b) test ROC curves
    ax = axes[1]
    colors = {"M1": "#9467bd", "M2": "#ff7f0e", "M3": "#1f77b4"}
    names = {"M1": "M1 HOG + RBF-SVM", "M2": "M2 VGG16 + LogReg", "M3": "M3 VGG16 + MLP"}
    for k in ("M1", "M2", "M3"):
        s = scores[k]["test"]
        fpr, tpr, _ = roc_curve(y[te], s)
        auc = metrics[k]["test"]["roc_auc"]
        ax.plot(fpr, tpr, color=colors[k], lw=1.8,
                label=f"{names[k]} (AUC = {auc:.3f}, F1 = {metrics[k]['test']['f1']:.3f})")
        thr = metrics[k]["threshold"]
        pt_tpr = float(((s >= thr) & (y[te] == 1)).sum() / (y[te] == 1).sum())
        pt_fpr = float(((s >= thr) & (y[te] == 0)).sum() / (y[te] == 0).sum())
        ax.scatter([pt_fpr], [pt_tpr], color=colors[k], s=32, zorder=5, edgecolor="white")
    ax.plot([0, 1], [0, 1], color="#bbbbbb", ls="--", lw=1)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity / recall)")
    ax.set_title("(b) Held-out test ROC curves (dots = selected thresholds)", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right"); ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
    fig.tight_layout()
    out = FIG_ROOT / "fig2_training_eval.png"
    fig.savefig(out, dpi=220, bbox_inches="tight"); plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    main()
