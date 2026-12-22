"""Task 5 - RISE explanations for the same model (M3) and same cases as Grad-CAM.

Randomized Input Sampling for Explanation (RISE; Petsiuk et al., 2018):
  1. Sample N binary masks: an 8 x 8 grid of independent Bernoulli(p=0.5)
     cells, bilinearly upsampled to 224 x 224 (mask 0 = all ones, "preseed").
  2. Feed x * mask to the model and record q_i, the probability of the
     explained class (predicted class: P(PNEUMONIA) for class 1, or
     1 - P(PNEUMONIA) for class 0).  The unmasked probability is q_0.
  3. Score aggregation.  The canonical RISE weighted average of masks with
     weights q_i is also computed and stored, but with this very confident
     model q_i is saturated near q_0 (mean q_i = 0.74-0.96), so the canonical
     map is nearly uniform (raw range ~0.46-0.52).  We therefore use the
     equivalent masking-impact (deletion) form of the RISE estimator:
         w_i = max(0, q_0 - q_i)                 (drop in class probability)
         S_j = sum_i w_i * (1 - M_ij) / sum_i w_i
     i.e. a pixel is salient when the random masks that hide it are the ones
     that most reduce the class probability.  S is min-max normalised for
     display.  Masks are split into two disjoint halves (odd/even) to measure
     sampling stability.

Masked-out pixels are zero in the ImageNet-normalised input (the mean colour).
Outputs: outputs/xai/rise_maps.npz, outputs/xai/rise_<case>.png,
         outputs/figures/fig4_rise.png, outputs/xai/rise_meta.json
Run:  python src/06_rise.py
"""
from __future__ import annotations

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from config import FIG_ROOT, XAI_ROOT
from xai_common import (load_cases, load_m3, load_xray, make_overlay,
                        overlay_colorbar_axis, sigmoid)

N_MASKS = 1200
GRID = 8
P_KEEP = 0.5
MASK_SEED = 42
BATCH = 32


def build_grid_masks(n=N_MASKS, grid=GRID, p=P_KEEP, seed=MASK_SEED):
    rng = np.random.default_rng(seed)
    g = (rng.random((n, 1, grid, grid)) < p).astype(np.float32)
    g[0] = 1.0  # preseed with the unmasked image
    return g


def upsample(g):
    return F.interpolate(g, size=(224, 224), mode="bilinear", align_corners=False).clamp(0, 1)


@torch.no_grad()
def rise(model, x, target_class, grid_masks, batch=BATCH):
    """Return masking-impact maps (all/even/odd) and the canonical RISE map."""
    n = grid_masks.shape[0]
    p0 = float(sigmoid(model(x).item()))
    q0 = p0 if target_class == 1 else 1.0 - p0
    acc = torch.zeros(1, 1, 224, 224); w_all = 0.0
    acc_e = torch.zeros(1, 1, 224, 224); w_e = 0.0
    acc_o = torch.zeros(1, 1, 224, 224); w_o = 0.0
    can = torch.zeros(1, 1, 224, 224); can_w = 0.0     # canonical RISE (q weights, +M)
    q_list, w_list = [], []
    t0 = time.time()
    for s in range(0, n, batch):
        g = torch.from_numpy(grid_masks[s:s + batch])
        masks = upsample(g)                         # B x 1 x 224 x 224
        masked = x * masks
        logits = model(masked)
        p = torch.sigmoid(logits)
        q = p if target_class == 1 else 1.0 - p
        w = torch.clamp(q0 - q, min=0.0)            # masking impact
        q_list.append(q.numpy()); w_list.append(w.numpy())
        inv = (1.0 - masks)
        ww = w.view(-1, 1, 1, 1)
        acc += (inv * ww).sum(dim=0, keepdim=True); w_all += float(w.sum().item())
        can += (masks * q.view(-1, 1, 1, 1)).sum(dim=0, keepdim=True); can_w += float(q.sum().item())
        idx = torch.arange(s, s + len(q)); ev = (idx % 2 == 0); od = ~ev
        if ev.any():
            acc_e += (inv[ev] * ww[ev]).sum(dim=0, keepdim=True); w_e += float(w[ev].sum().item())
        if od.any():
            acc_o += (inv[od] * ww[od]).sum(dim=0, keepdim=True); w_o += float(w[od].sum().item())
        if (s // batch) % 8 == 0:
            el = time.time() - t0
            print(f"    masks {s + len(q):4d}/{n} | {el:5.0f}s | {(s + len(q)) / max(el, 1e-6):.1f} masks/s")
    raw = (acc / max(w_all, 1e-12))[0, 0].numpy()
    raw_e = (acc_e / max(w_e, 1e-12))[0, 0].numpy()
    raw_o = (acc_o / max(w_o, 1e-12))[0, 0].numpy()
    canonical = (can / can_w)[0, 0].numpy()
    q_arr, w_arr = np.concatenate(q_list), np.concatenate(w_list)
    info = {"q0": q0, "weight_sum": w_all, "n_informative_masks": int((w_arr > 0).sum()),
            "mean_target_prob": float(q_arr.mean()), "std_target_prob": float(q_arr.std()),
            "min_target_prob": float(q_arr.min()), "max_target_prob": float(q_arr.max()),
            "impact_map_min": float(raw.min()), "impact_map_max": float(raw.max()),
            "canonical_map_min": float(canonical.min()), "canonical_map_max": float(canonical.max()),
            "canonical_rel_contrast": float((canonical.max() - canonical.min()) / canonical.mean()),
            "impact_rel_contrast": float((raw.max() - raw.min()) / raw.mean()),
            "seconds": time.time() - t0}
    return raw, raw_e, raw_o, canonical, info


def norm_minmax(a):
    lo, hi = float(a.min()), float(a.max())
    return ((a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)).astype(np.float32)


def main():
    cases = load_cases()
    model = load_m3()
    grid_masks = build_grid_masks()
    store, meta, rows = {}, {}, []
    for c in cases:
        x, disp = load_xray(c["relpath"])
        with torch.no_grad():
            p = float(sigmoid(model(x).item()))
        target = int(p >= c["threshold"])
        assert target == c["pred_label"]
        print(f"\n{c['case']} {c['outcome']} {c['image_id']} | P(PN)={p:.6f} target={target}")
        raw, raw_e, raw_o, canonical, info = rise(model, x, target, grid_masks)
        sal = norm_minmax(raw)
        sal_e = norm_minmax(raw_e)
        sal_o = norm_minmax(raw_o)
        can_disp = norm_minmax(canonical)
        overlay = make_overlay(disp, sal)
        store[f"{c['case']}_rise"] = sal
        store[f"{c['case']}_rise_raw"] = raw.astype(np.float32)
        store[f"{c['case']}_rise_even"] = sal_e
        store[f"{c['case']}_rise_odd"] = sal_o
        store[f"{c['case']}_rise_canonical"] = canonical.astype(np.float32)
        store[f"{c['case']}_display"] = disp.astype(np.float32)
        meta[c["case"]] = {**c, "rise": {**info, "target_class": target,
                                         "max_pos": [int(v) for v in np.unravel_index(np.argmax(sal), sal.shape)]}}
        rows.append((c, disp, sal, overlay))
        print(f"  done in {info['seconds']:.0f}s | q0={info['q0']:.4f} mean q={info['mean_target_prob']:.3f} "
              f"| informative masks {info['n_informative_masks']}/{N_MASKS} "
              f"| impact range [{info['impact_map_min']:.3f}, {info['impact_map_max']:.3f}] "
              f"| canonical range [{info['canonical_map_min']:.3f}, {info['canonical_map_max']:.3f}] "
              f"| argmax={meta[c['case']]['rise']['max_pos']}")

        # individual panel
        fig, ax = plt.subplots(1, 3, figsize=(9.2, 3.3))
        ax[0].imshow(disp, cmap="gray", vmin=0, vmax=1); ax[0].set_title("Input (224 x 224)", fontsize=9)
        ax[1].imshow(overlay); ax[1].set_title(f"RISE impact map - explained: {'PNEUMONIA' if target else 'NORMAL'}", fontsize=9)
        ax[2].imshow(make_overlay(disp, can_disp)); ax[2].set_title("Canonical RISE (q-weighted masks)", fontsize=9)
        for a in ax:
            a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"{c['case']} ({c['outcome']}) {c['image_id']} | true={c['true_label']} pred={c['pred_label']} "
                     f"P(PN)={p:.4f}", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(XAI_ROOT / f"rise_{c['case']}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    np.savez_compressed(XAI_ROOT / "rise_maps.npz", **store)
    (XAI_ROOT / "rise_meta.json").write_text(json.dumps(meta, indent=2))

    # ------------------------- Figure 4 (same order/layout as Figure 3) -----
    fig = plt.figure(figsize=(6.9, 10.6))
    gs = fig.add_gridspec(4, 3, width_ratios=[1, 1, 0.045], wspace=0.05, hspace=0.30,
                          left=0.015, right=0.905, top=0.925, bottom=0.02)
    for i, (c, disp, sal, overlay) in enumerate(rows):
        ax0 = fig.add_subplot(gs[i, 0]); ax1 = fig.add_subplot(gs[i, 1])
        tgt = "PNEUMONIA" if c["explained_class"] == 1 else "NORMAL"
        ax0.imshow(disp, cmap="gray", vmin=0, vmax=1)
        ax1.imshow(overlay)
        short = ("true NORMAL -> pred NORMAL" if c["outcome"] == "TN" else
                 "true PNEUMONIA -> pred PNEUMONIA" if c["outcome"] == "TP" else
                 "true NORMAL -> pred PNEUMONIA" if c["outcome"] == "FP" else
                 "true PNEUMONIA -> pred NORMAL")
        ax0.set_title(f"{c['case']} ({c['outcome']})  {short}\nP(PNEUMONIA) = {c['prob_pneumonia']:.5f}  |  "
                      f"explained class: {tgt}", fontsize=7.6, loc="left", pad=4)
        ax0.set_xticks([]); ax0.set_yticks([]); ax1.set_xticks([]); ax1.set_yticks([])
        for a in (ax0, ax1):
            for s in a.spines.values():
                s.set_color("#999999"); s.set_linewidth(0.6)
    fig.text(0.015, 0.952, "Input X-ray (resized to 224 x 224)", fontsize=9, fontweight="bold")
    fig.text(0.475, 0.952, "RISE overlay", fontsize=9, fontweight="bold")
    cax = fig.add_subplot(gs[:, 2])
    overlay_colorbar_axis(fig, cax, "Relative masking impact\n(per-image min-max = 0-1;\n0 = transparent)")
    out = FIG_ROOT / "fig4_rise.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    main()
