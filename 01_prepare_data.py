"""Task 1 - audit the chest X-ray dataset, check duplicates/leakage, build splits.

Steps
1. Enumerate every regular image in train/val/test x NORMAL/PNEUMONIA
   (AppleDouble `._*` resource-fork files and __MACOSX are ignored).
2. Decode each image with Pillow, record size/mode/format and SHA-256 hashes of
   the file bytes and of the decoded grayscale pixels.
3. Flag exact duplicate pixels within the train+val pool and matches between the
   pool and the official test folder.
4. Remove duplicate / test-leaking records from the train+val pool, then make a
   stratified 85:15 train/validation split (seed 42). The official test folder
   is kept intact as the held-out test set.
5. Save manifest.csv, audit JSONs and Figure 1 (class examples).

Run:  python src/01_prepare_data.py
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from config import (CLASSES, CLASS_TO_LABEL, DATA_ROOT, FIG_ROOT, IMG_SIZE,
                    LABEL_TO_CLASS, RES_ROOT, SEED, TRAIN_FRAC)

IMG_EXT = {".jpeg", ".jpg", ".png", ".bmp"}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pixel_hash(img: Image.Image) -> str:
    """Hash of decoded 8-bit grayscale pixels plus the original (w, h)."""
    g = img.convert("L")
    h = hashlib.sha256()
    h.update(f"{g.size[0]}x{g.size[1]}".encode())
    h.update(g.tobytes())
    return h.hexdigest()


def audit():
    rows, unreadable = [], []
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            d = DATA_ROOT / split / cls
            if not d.is_dir():
                raise FileNotFoundError(d)
            for p in sorted(d.iterdir()):
                if not p.is_file():
                    continue
                if p.name.startswith("._") or p.suffix.lower() not in IMG_EXT:
                    # macOS AppleDouble metadata files inside the archive
                    continue
                rel = p.relative_to(DATA_ROOT).as_posix()
                try:
                    with Image.open(p) as im:
                        im.load()
                        w, h = im.size
                        mode = im.mode
                        fmt = im.format
                        ph = pixel_hash(im)
                except Exception as e:  # corrupt / unreadable
                    unreadable.append({"relpath": rel, "error": repr(e)})
                    continue
                rows.append({
                    "image_id": p.name,
                    "relpath": rel,
                    "source_split": split,
                    "class_name": cls,
                    "label": CLASS_TO_LABEL[cls],
                    "filename": rel,
                    "width": w,
                    "height": h,
                    "mode": mode,
                    "format": fmt,
                    "sha256_file": sha256_bytes(p.read_bytes()),
                    "sha256_pixels": ph,
                })
    return pd.DataFrame(rows), unreadable


def main():
    df, unreadable = audit()
    print("Decoded images:", len(df), "| unreadable:", len(unreadable))

    # ---------- counts in the supplied folders --------------------------------
    counts = (df.groupby(["source_split", "class_name"]).size()
                .unstack(fill_value=0).reindex(index=["train", "val", "test"],
                                               columns=list(CLASSES), fill_value=0))
    counts["Total"] = counts.sum(axis=1)
    print(counts)

    dims = df[["width", "height"]]
    img_audit = {
        "data_root": str(DATA_ROOT),
        "archive": "chest_xray.zip",
        "archive_bytes": 2463365435,
        "archive_sha256": "computed-see-below",
        "n_images_decoded": int(len(df)),
        "n_unreadable": len(unreadable),
        "formats": df["format"].value_counts().to_dict(),
        "modes": df["mode"].value_counts().to_dict(),
        "width_min": int(dims.width.min()), "width_median": float(dims.width.median()),
        "width_max": int(dims.width.max()),
        "height_min": int(dims.height.min()), "height_median": float(dims.height.median()),
        "height_max": int(dims.height.max()),
        "source_counts": counts.to_dict(),
        "all_files_are_grayscale": bool((df["mode"] == "L").all()),
    }
    zip_path = DATA_ROOT.parent / "chest_xray.zip"
    if zip_path.exists():
        h = hashlib.sha256()
        with open(zip_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        img_audit["archive_sha256"] = h.hexdigest()

    # ---------- duplicate and leakage checks -----------------------------------
    pool = df[df.source_split.isin(["train", "val"])].copy()
    test = df[df.source_split == "test"].copy()

    test_hashes = set(test.sha256_pixels)
    # exact duplicate records within the pool (same decoded pixels + size)
    dup_within = pool.duplicated(subset="sha256_pixels", keep="first")
    # records in the pool whose pixels also occur in the held-out test folder
    matches_test = pool.sha256_pixels.isin(test_hashes)
    test_internal_dups = int(test.duplicated(subset="sha256_pixels").sum())

    pool["dup_within_pool"] = dup_within
    pool["matches_test_pixels"] = matches_test
    removed = dup_within | matches_test

    dup_table = pool.loc[removed, ["relpath", "source_split", "class_name",
                                   "dup_within_pool", "matches_test_pixels"]].copy()
    dup_table.to_csv(RES_ROOT / "removed_duplicates.csv", index=False)

    kept_pool = pool.loc[~removed].copy().reset_index(drop=True)
    print(f"Pool before cleaning: {len(pool)} | within-pool repeats: {int(dup_within.sum())} "
          f"| pool-test pixel matches: {int(matches_test.sum())} | removed: {int(removed.sum())} "
          f"| kept: {len(kept_pool)}")
    print("Overlap between the two flags:", int((dup_within & matches_test).sum()))

    # ---------- stratified 85:15 split of the cleaned pool ---------------------
    idx_train, idx_val = train_test_split(
        np.arange(len(kept_pool)), train_size=TRAIN_FRAC,
        random_state=SEED, stratify=kept_pool["label"].values)
    kept_pool["split"] = "train"
    kept_pool.loc[idx_val, "split"] = "val"
    test["split"] = "test"
    test["dup_within_pool"] = False
    test["matches_test_pixels"] = False

    manifest = pd.concat([kept_pool, test], ignore_index=True)
    manifest = manifest.sort_values(["split", "label", "image_id"]).reset_index(drop=True)
    manifest["uid"] = ["S%04d" % i for i in range(len(manifest))]
    manifest.to_csv(RES_ROOT / "manifest.csv", index=False)

    split_table = (manifest.groupby(["split", "class_name"]).size()
                   .unstack(fill_value=0).reindex(index=["train", "val", "test"],
                                                  columns=list(CLASSES), fill_value=0))
    split_table["Total"] = split_table.sum(axis=1)
    split_table.loc["Total"] = split_table.sum(axis=0)
    split_table.to_csv(RES_ROOT / "split_table.csv")
    print("\nFinal splits:\n", split_table)

    # imbalance ratio in the training split (affects pos_weight / class weights)
    n_train = int((manifest.split == "train").sum())
    p_train = float((manifest.loc[manifest.split == "train", "label"] == 1).mean())
    split_audit = {
        "seed": SEED,
        "source_val_policy": "merged into train+val pool and re-split (source val has only 16 images)",
        "test_policy": "official test folder retained intact (n=624)",
        "pool_before_cleaning": int(len(pool)),
        "pool_removed_duplicate_within_pool": int(dup_within.sum()),
        "pool_removed_matches_test": int(matches_test.sum()),
        "pool_removed_total": int(removed.sum()),
        "pool_kept": int(len(kept_pool)),
        "test_internal_duplicate_records": test_internal_dups,
        "test_n": int(len(test)),
        "train_frac": TRAIN_FRAC,
        "splits": split_table.to_dict(),
        "train_pneumonia_fraction": p_train,
        "train_normal_to_pneumonia": [int((manifest.loc[manifest.split == "train", "label"] == 0).sum()),
                                      int((manifest.loc[manifest.split == "train", "label"] == 1).sum())],
    }
    (RES_ROOT / "data_audit.json").write_text(json.dumps(img_audit, indent=2, default=str))
    (RES_ROOT / "split_audit.json").write_text(json.dumps(split_audit, indent=2, default=str))
    pd.DataFrame(unreadable).to_csv(RES_ROOT / "unreadable.csv", index=False)
    print("Saved manifest, audits.")
    return manifest


def make_examples(manifest):
    """Figure 1: two NORMAL and two PNEUMONIA training images."""
    picks = []
    for lab in (0, 1):
        sub = manifest[(manifest.split == "train") & (manifest.label == lab)]
        # deterministic, visually typical examples
        sub = sub.sort_values("image_id")
        want = (["IM-0001-0001.jpeg", "IM-0003-0001.jpeg"] if lab == 0
                else ["person1_bacteria_1.jpeg", "person1_virus_6.jpeg"])
        chosen = []
        for name in want:
            m = sub[sub.image_id == name]
            if len(m):
                chosen.append(m.iloc[0])
        if len(chosen) < 2:  # fallback: first rows
            for _, r in sub.iterrows():
                if len(chosen) >= 2:
                    break
                if r.image_id not in [c.image_id for c in chosen]:
                    chosen.append(r)
        picks.extend(chosen[:2])

    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.4))
    for ax, r in zip(axes, picks):
        img = Image.open(DATA_ROOT / r.relpath).convert("L")
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        lab = f"{r.class_name} (y={int(r.label)})"
        ax.set_title(f"{lab}\n{r.image_id}", fontsize=8.5)
        ax.set_xlabel(f"{int(r.width)} x {int(r.height)} px", fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#888888")
    fig.suptitle("Dataset examples from the prepared training split", fontsize=10.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIG_ROOT / "fig1_class_examples.png"
    fig.savefig(out, dpi=220, bbox_inches="tight"); plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    manifest = main()
    make_examples(manifest)
