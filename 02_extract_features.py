"""Task 2 (representation step) - extract frozen VGG16 and HOG features.

For every image in the prepared manifest (order identical to manifest.csv):
  * VGG16 representation: ImageNet-pretrained VGG16, input 224x224 RGB (the
    grayscale X-ray is replicated to three channels), ImageNet mean/std
    normalisation, deterministic resize.  Output = 4096-d vector after fc7+ReLU.
  * HOG representation: 128x128 grayscale, 8x8 cells, 2x2-cell blocks,
    9 orientation bins, L2-Hys block normalisation -> 8100-d vector
    (classical ML baseline M1; skimage.feature.hog).

Nothing is trained here: ImageNet weights are frozen.
Run:  python src/02_extract_features.py
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import VGG16_Weights

from config import DATA_ROOT, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, RES_ROOT

torch.set_num_threads(min(16, os.cpu_count() or 4))

EVAL_TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class ManifestDataset(Dataset):
    def __init__(self, manifest, transform=None, grayscale_for_hog=False):
        self.rel = manifest["relpath"].tolist()
        self.transform = transform
        self.grayscale_for_hog = grayscale_for_hog

    def __len__(self):
        return len(self.rel)

    def __getitem__(self, i):
        from PIL import Image
        img = Image.open(DATA_ROOT / self.rel[i]).convert("L")
        if self.grayscale_for_hog:
            img = img.resize((128, 128), Image.BILINEAR)
            return i, np.asarray(img, dtype=np.uint8)
        return self.transform(img), i


class VGG16FeatureExtractor(nn.Module):
    """Frozen VGG16 trunk; returns the 4096-d fc7+ReLU representation."""

    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        vgg.eval()
        self.features = vgg.features
        self.avgpool = vgg.avgpool
        self.head = nn.Sequential(*list(vgg.classifier[:6]))  # fc6-relu-fc7-relu
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.head(x)


def main():
    manifest = pd.read_csv(RES_ROOT / "manifest.csv")
    n = len(manifest)
    print(f"Manifest: {n} images")

    # ---------------- VGG16 features -----------------------------------------
    out_vgg = RES_ROOT / "features_vgg16.pt"
    if out_vgg.exists():
        print("VGG16 features already cached:", out_vgg)
    else:
        ds = ManifestDataset(manifest, EVAL_TF)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4)
        model = VGG16FeatureExtractor()
        feats = torch.empty(n, 4096, dtype=torch.float32)
        t0 = time.time()
        with torch.no_grad():
            for bi, (x, idx) in enumerate(loader):
                f = model(x)
                feats[idx] = f
                if bi % 20 == 0:
                    el = time.time() - t0
                    print(f"  batch {bi:3d}/{len(loader)} | {el:6.0f}s | {(bi + 1) * 32 / max(el, 1e-6):.1f} img/s")
        torch.save({"features": feats, "relpath": manifest["relpath"].tolist()}, out_vgg)
        print(f"Saved {out_vgg} | shape {tuple(feats.shape)} | {time.time() - t0:.0f}s")
        print("  feature range:", float(feats.min()), float(feats.max()),
              "| mean:", float(feats.mean()))

    # ---------------- HOG features -------------------------------------------
    out_hog = RES_ROOT / "features_hog.npy"
    if out_hog.exists():
        print("HOG features already cached:", out_hog)
    else:
        from skimage.feature import hog as sk_hog
        ds = ManifestDataset(manifest, grayscale_for_hog=True)
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
        feat_list = [None] * n
        t0 = time.time()
        for idxs, imgs in loader:
            for j, im in zip(idxs.tolist(), imgs.numpy()):
                feat_list[j] = sk_hog(
                    np.ascontiguousarray(im), orientations=9,
                    pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                    block_norm="L2-Hys", feature_vector=True).astype(np.float32)
        H = np.stack(feat_list).astype(np.float32)
        np.save(out_hog, H)
        print(f"Saved {out_hog} | shape {H.shape} | {time.time() - t0:.0f}s")

    # dimensions sanity: HOG descriptor length
    H = np.load(out_hog, mmap_mode="r")
    print("HOG dim:", H.shape[1], "| VGG dim:", torch.load(out_vgg)["features"].shape[1])


if __name__ == "__main__":
    main()
