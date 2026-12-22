"""Task 3 - Grad-CAM explanations for the selected model (M3: VGG16 + MLP).

Grad-CAM (Selvaraju et al., 2017):
  alpha_k = (1/Z) * sum_{i,j} d y^c / d A^k_{ij}
  L^c_ij  = ReLU( sum_k alpha_k * A^k_{ij} )
where A is the post-ReLU activation map of the last convolutional layer
(torchvision VGG16 features[29], 512 x 14 x 14) and y^c is the logit of the
explained class c = predicted class (PNEUMONIA logit z, or NORMAL logit -z).
The 14x14 map is bilinearly upsampled to 224x224 and divided by its maximum
for within-image display; the raw map is stored before display scaling.

Outputs: outputs/xai/gradcam_maps.npz, outputs/xai/gradcam_<case>.png,
         outputs/figures/fig3_gradcam.png, outputs/xai/gradcam_meta.json
Run:  python src/05_gradcam.py
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from config import FIG_ROOT, XAI_ROOT
from xai_common import (load_cases, load_m3, load_xray, make_overlay,
                        overlay_colorbar_axis, sigmoid)


def gradcam(model, x, target_class):
    """Return (raw CAM 224x224 normalised by max, z, details)."""
    # Model parameters are frozen, so attach the autograd graph to the input
    # tensor; gradients with respect to the last-conv activations are then kept.
    x = x.clone().requires_grad_(True)
    act = model.conv_activation(x)
    act.retain_grad()
    logit = model.logit_from_conv(act)
    # logit of the explained class: PNEUMONIA -> +z, NORMAL -> -z
    cls_logit = logit if target_class == 1 else -logit
    model.zero_grad(set_to_none=True)
    cls_logit.backward()
    grad = act.grad.detach()                       # 1 x 512 x 14 x 14
    weights = grad.mean(dim=(2, 3), keepdim=True)  # 1 x 512 x 1 x 1
    cam = torch.relu((weights * act.detach()).sum(dim=1, keepdim=True))
    cam_up = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam_np = cam_up.numpy()
    raw_sum = float(cam.sum().item())
    raw_max = float(cam.max().item())
    norm = cam_np / raw_max if raw_max > 0 else cam_np
    details = {"logit": float(logit.item()), "class_logit": float(cls_logit.item()),
               "prob_pneumonia": float(sigmoid(logit.item())),
               "cam_pre_upsample_max": raw_max, "cam_raw_sum": raw_sum,
               "target_layer": "features[29] (ReLU, 512x14x14)"}
    return norm.astype(np.float32), float(logit.item()), details


def main():
    cases = load_cases()
    model = load_m3()
    store, meta = {}, {}
    rows = []
    for c in cases:
        x, disp = load_xray(c["relpath"])
        with torch.no_grad():
            p = float(sigmoid(model(x).item()))
        assert abs(p - c["prob_pneumonia"]) < 1e-4, (p, c["prob_pneumonia"])
        target = int(np.floor(p >= c["threshold"]))  # deployed threshold -> predicted class
        assert target == c["pred_label"]
        cam, logit, det = gradcam(model, x, target)
        overlay = make_overlay(disp, cam)
        store[f"{c['case']}_gradcam"] = cam
        store[f"{c['case']}_display"] = disp
        meta[c["case"]] = {**c, "gradcam": det,
                           "max_pos": [int(v) for v in np.unravel_index(np.argmax(cam), cam.shape)]}
        rows.append((c, disp, cam, overlay))
        # individual panel
        fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.3))
        ax[0].imshow(disp, cmap="gray", vmin=0, vmax=1); ax[0].set_title("Input (224 x 224)", fontsize=9)
        ax[1].imshow(overlay); ax[1].set_title(f"Grad-CAM - explained: {'PNEUMONIA' if target else 'NORMAL'}", fontsize=9)
        for a in ax:
            a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"{c['case']} ({c['outcome']}) {c['image_id']} | true={c['true_label']} pred={c['pred_label']} "
                     f"P(PN)={p:.4f}", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(XAI_ROOT / f"gradcam_{c['case']}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"{c['case']}: P(PN)={p:.6f}, explained class={target}, logit={logit:.3f}, "
              f"cam_raw_max={det['cam_pre_upsample_max']:.3f}, argmax={meta[c['case']]['max_pos']}")

    np.savez_compressed(XAI_ROOT / "gradcam_maps.npz", **store)

    # ------------------------- Figure 3 -------------------------------------
    fig = plt.figure(figsize=(6.9, 10.6))
    gs = fig.add_gridspec(4, 3, width_ratios=[1, 1, 0.045], wspace=0.05, hspace=0.30,
                          left=0.015, right=0.905, top=0.925, bottom=0.02)
    for i, (c, disp, cam, overlay) in enumerate(rows):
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
    fig.text(0.475, 0.952, "Grad-CAM overlay", fontsize=9, fontweight="bold")
    cax = fig.add_subplot(gs[:, 2])
    overlay_colorbar_axis(fig, cax, "Relative evidence\n(per-image max = 1;\n0 = transparent)")
    out = FIG_ROOT / "fig3_gradcam.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)
    (XAI_ROOT / "gradcam_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
