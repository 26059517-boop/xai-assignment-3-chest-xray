"""Task 6 - quantitative comparison of Grad-CAM and RISE on the same cases.

Per case (same M3 model, same predicted class):
  * Spatial agreement: Spearman rank correlation and IoU / precision of the
    top-20% most relevant pixels.
  * Border reliance: share of the top-20% pixels lying within 16 px of an edge.
  * Stability: Grad-CAM under 5 Gaussian input-noise draws (sigma=0.05 in
    normalized input space); RISE split-half agreement (two disjoint sets of
    1000 masks).
  * Faithfulness: deletion and insertion curves. Pixels are ranked by the
    explanation map; at fractions k = 0..1 (21 steps) the top-k pixels are
    replaced by the neutral baseline (normalized 0 = ImageNet mean) for
    deletion, or revealed from the baseline for insertion. The score is the
    predicted probability of the explained class. Areas under the curves are
    reported (insertion high / deletion low = more faithful).

Outputs: outputs/results/xai_comparison.json, outputs/figures/figB1_xai_checks.png
Run:  python src/07_compare_xai.py
"""
from __future__ import annotations

import importlib.util
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from config import FIG_ROOT, PROJECT_ROOT, RES_ROOT, XAI_ROOT
from xai_common import load_cases, load_m3, load_xray, sigmoid

# import gradcam() from 05_gradcam.py (file name starts with a digit)
spec = importlib.util.spec_from_file_location("gradcam_mod", PROJECT_ROOT / "src" / "05_gradcam.py")
gmod = importlib.util.module_from_spec(spec); spec.loader.exec_module(gmod)
gradcam = gmod.gradcam

EDGE = 16          # px; 16/224 = 7.1% border ring
TOP_FRAC = 0.20
STEPS = np.linspace(0, 1, 21)
NOISE_SEEDS = (1, 2, 3, 4, 5)
NOISE_SIGMA = 0.05


def top_mask(a, frac=TOP_FRAC):
    k = int(round(a.size * frac))
    idx = np.argsort(-a.ravel(), kind="stable")[:k]
    m = np.zeros(a.size, dtype=bool); m[idx] = True
    return m.reshape(a.shape)


def border_fraction(a, frac=TOP_FRAC):
    m = top_mask(a, frac)
    yy, xx = np.mgrid[0:224, 0:224]
    border = (xx < EDGE) | (xx >= 224 - EDGE) | (yy < EDGE) | (yy >= 224 - EDGE)
    return float((m & border).sum() / m.sum())


def iou_precision(a, b, frac=TOP_FRAC):
    ma, mb = top_mask(a, frac).ravel(), top_mask(b, frac).ravel()
    inter = int((ma & mb).sum()); union = int((ma | mb).sum())
    return float(inter / union), float(inter / ma.sum())


@torch.no_grad()
def curve(model, x, k_frac, map_flat, target_class, mode):
    """Deletion or insertion curve; returns mean target-class prob over steps."""
    n = x.numel() // 3
    order = np.argsort(-map_flat, kind="stable")
    qs = []
    for k in STEPS:
        m = np.zeros(n, dtype=np.float32)
        nk = int(round(k * n))
        if mode == "insertion":
            m[order[:nk]] = 1.0          # start from baseline, reveal top-k
        else:
            m[:] = 1.0
            m[order[:nk]] = 0.0          # start from image, remove top-k
        mask = torch.from_numpy(m.reshape(1, 1, 224, 224))
        p = sigmoid(model(x * mask).item())
        qs.append(p if target_class == 1 else 1.0 - p)
    qs = np.array(qs)
    auc = float(np.trapezoid(qs, STEPS))    # mean score over the full 0..1 range
    return qs, auc


def main():
    torch.set_num_threads(16)
    cases = load_cases()
    model = load_m3()
    gc = np.load(XAI_ROOT / "gradcam_maps.npz")
    rs = np.load(XAI_ROOT / "rise_maps.npz")
    out = {"settings": {"top_fraction": TOP_FRAC, "border_px": EDGE,
                        "steps": STEPS.tolist(), "noise_sigma": NOISE_SIGMA,
                        "noise_seeds": list(NOISE_SEEDS),
                        "baseline": "zero in ImageNet-normalized input (= mean colour)"},
           "cases": {}}
    curves = {}
    for c in cases:
        cid = c["case"]
        target = int(c["explained_class"])
        x, disp = load_xray(c["relpath"])
        g = gc[f"{cid}_gradcam"].astype(np.float32)
        r = rs[f"{cid}_rise"].astype(np.float32)
        rho, pval = spearmanr(g.ravel(), r.ravel())
        iou, prec = iou_precision(g, r)
        # Grad-CAM noise stability
        rhos, ious = [], []
        for s in NOISE_SEEDS:
            gen = torch.Generator().manual_seed(1000 + s)
            xn = x + NOISE_SIGMA * torch.randn(x.shape, generator=gen)
            gn, _, _ = gradcam(model, xn, target)
            rhos.append(float(spearmanr(g.ravel(), gn.ravel())[0]))
            ious.append(iou_precision(g, gn)[0])
        # RISE split-half stability (two disjoint sets of 1000 masks)
        raw_even = rs[f"{cid}_rise_even"].astype(np.float32)
        raw_odd = rs[f"{cid}_rise_odd"].astype(np.float32)
        rho_split = float(spearmanr(raw_even.ravel(), raw_odd.ravel())[0])
        iou_split = iou_precision(raw_even, raw_odd)[0]
        # deletion / insertion
        d_g, d_g_auc = curve(model, x, STEPS, g.ravel(), target, "deletion")
        i_g, i_g_auc = curve(model, x, STEPS, g.ravel(), target, "insertion")
        d_r, d_r_auc = curve(model, x, STEPS, r.ravel(), target, "deletion")
        i_r, i_r_auc = curve(model, x, STEPS, r.ravel(), target, "insertion")
        curves[cid] = {"deletion_gradcam": d_g.tolist(), "insertion_gradcam": i_g.tolist(),
                       "deletion_rise": d_r.tolist(), "insertion_rise": i_r.tolist()}
        rec = {
            "outcome": c["outcome"], "image_id": c["image_id"],
            "explained_class": target, "prob_pneumonia": c["prob_pneumonia"],
            "spearman": float(rho), "top20_iou": iou, "top20_gradcam_in_rise": prec,
            "gradcam_border_fraction": border_fraction(g),
            "rise_border_fraction": border_fraction(r),
            "gradcam_argmax": [int(v) for v in np.unravel_index(np.argmax(g), g.shape)],
            "rise_argmax": [int(v) for v in np.unravel_index(np.argmax(r), r.shape)],
            "gradcam_noise_spearman_mean": float(np.mean(rhos)),
            "gradcam_noise_spearman_sd": float(np.std(rhos, ddof=1)),
            "gradcam_noise_top20_iou_mean": float(np.mean(ious)),
            "rise_split_half_spearman": rho_split,
            "rise_split_half_top20_iou": float(iou_split),
            "deletion_auc_gradcam": d_g_auc, "deletion_auc_rise": d_r_auc,
            "insertion_auc_gradcam": i_g_auc, "insertion_auc_rise": i_r_auc,
            "insertion_minus_deletion_gradcam": i_g_auc - d_g_auc,
            "insertion_minus_deletion_rise": i_r_auc - d_r_auc,
        }
        out["cases"][cid] = rec
        print(f"\n{cid} ({c['outcome']}): rho={rho:.3f} | top20 IoU={iou:.3f} | "
              f"border frac GC={rec['gradcam_border_fraction']:.2f} RISE={rec['rise_border_fraction']:.2f}")
        print(f"   GradCAM stability: rho={rec['gradcam_noise_spearman_mean']:.3f}+/-{rec['gradcam_noise_spearman_sd']:.3f} "
              f"IoU={rec['gradcam_noise_top20_iou_mean']:.3f} | RISE split-half rho={rho_split:.3f} IoU={iou_split:.3f}")
        print(f"   Del AUC GC={d_g_auc:.3f} RISE={d_r_auc:.3f} | Ins AUC GC={i_g_auc:.3f} RISE={i_r_auc:.3f}")

    keys = list(out["cases"]["C1"].keys())
    summary = {}
    for k in ["spearman", "top20_iou", "top20_gradcam_in_rise", "gradcam_border_fraction",
              "rise_border_fraction", "gradcam_noise_spearman_mean",
              "gradcam_noise_top20_iou_mean", "rise_split_half_spearman",
              "rise_split_half_top20_iou", "deletion_auc_gradcam", "deletion_auc_rise",
              "insertion_auc_gradcam", "insertion_auc_rise",
              "insertion_minus_deletion_gradcam", "insertion_minus_deletion_rise"]:
        vals = [out["cases"][cid][k] for cid in out["cases"]]
        summary[k] = float(np.mean(vals))
    out["summary_mean"] = summary
    out["curves"] = curves
    (RES_ROOT / "xai_comparison.json").write_text(json.dumps(out, indent=2))
    print("\nMeans:", {k: round(v, 3) for k, v in summary.items()})

    # --------------------- Figure B1 (appendix) -----------------------------
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.8), sharex=True, sharey=True)
    for ax, c in zip(axes.ravel(), cases):
        cid = c["case"]; cv = curves[cid]
        ax.plot(STEPS, cv["deletion_gradcam"], color="#1f77b4", lw=1.8, label="Grad-CAM deletion")
        ax.plot(STEPS, cv["insertion_gradcam"], color="#1f77b4", lw=1.8, ls="--", label="Grad-CAM insertion")
        ax.plot(STEPS, cv["deletion_rise"], color="#d62728", lw=1.8, label="RISE deletion")
        ax.plot(STEPS, cv["insertion_rise"], color="#d62728", lw=1.8, ls="--", label="RISE insertion")
        ax.set_title(f"{cid} ({c['outcome']})  target: {'PNEUMONIA' if c['explained_class'] else 'NORMAL'}",
                     fontsize=9)
        ax.set_ylim(-0.03, 1.05); ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Predicted probability of explained class")
    axes[1, 0].set_ylabel("Predicted probability of explained class")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.supxlabel("Fraction of pixels removed (deletion) or revealed (insertion), ranked by each explanation", fontsize=8.5, y=0.035)
    f = FIG_ROOT / "figB1_xai_checks.png"
    fig.savefig(f, dpi=220, bbox_inches="tight"); plt.close(fig)
    print("Saved", f)


if __name__ == "__main__":
    main()
