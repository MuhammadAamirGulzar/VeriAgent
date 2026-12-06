"""Step 1: build fixed, leakage-controlled splits and cache preprocessed images.

Every image gets the same pipeline (shorter side 256, centre crop 224, JPEG q=90)
so that file format and original resolution cannot act as a real/fake shortcut.
"""
import io
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFilter

# data folder: first argument, else VERIAGENT_DATA, else ./data at the repository root
DATA = Path(sys.argv[1] if len(sys.argv) > 1 else
            os.environ.get("VERIAGENT_DATA", Path(__file__).resolve().parent.parent / "data"))
CACHE = DATA / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
SEED = 0
GI_NAMES = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]


def index_parquet(files, label_col, gen_col):
    """Return (file_idx, row_idx, label, generator) arrays without reading images."""
    out = []
    for fi, f in enumerate(files):
        t = pq.read_table(f, columns=[label_col, gen_col])
        y = t[label_col].to_numpy()
        g = t[gen_col].to_numpy()
        out.append(np.stack([np.full(len(y), fi), np.arange(len(y)), y, g], 1))
    return np.concatenate(out).astype(np.int64)


def balanced_pick(index, rng, n_real, n_fake, used):
    """Pick n_real real rows and n_fake fake rows (equal per generator), never reusing rows."""
    gens = sorted(set(index[index[:, 2] == 1, 3]))
    chosen = []
    wanted = [(0, None, n_real)] + [(1, g, n_fake // len(gens)) for g in gens]
    for label, g, n in wanted:
        mask = (index[:, 2] == label) & ~used
        if g is not None:
            mask &= index[:, 3] == g
        cand = np.flatnonzero(mask)
        assert len(cand) >= n, f"label={label} gen={g}: need {n}, have {len(cand)}"
        pick = rng.choice(cand, n, replace=False)
        used[pick] = True
        chosen.extend(pick)
    return index[np.sort(chosen)]


def base_transform(raw):
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    return jpeg(im.crop((left, top, left + 224, top + 224)), 90)


def jpeg(im, q):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


VARIANTS = {
    "clean": lambda im: im,
    "zoom": lambda im: im.crop((32, 32, 192, 192)).resize((224, 224), Image.BICUBIC),
    "jpeg50": lambda im: jpeg(im, 50),
    "blur": lambda im: im.filter(ImageFilter.GaussianBlur(1.0)),
}


def materialise(name, files, rows, image_col, variants):
    n = len(rows)
    arrs = {v: np.lib.format.open_memmap(CACHE / f"{name}_{v}.npy", mode="w+",
                                         dtype=np.uint8, shape=(n, 224, 224, 3)) for v in variants}
    pos = {(int(r[0]), int(r[1])): i for i, r in enumerate(rows)}
    done = 0
    for fi, f in enumerate(files):
        if not (rows[:, 0] == fi).any():
            continue
        offset = 0
        for batch in pq.ParquetFile(f).iter_batches(batch_size=64, columns=[image_col]):
            col = batch.column(0)
            for j in range(len(col)):
                i = pos.get((fi, offset + j))
                if i is None:
                    continue
                im = base_transform(col[j].as_py()["bytes"])
                for v in variants:
                    arrs[v][i] = np.asarray(VARIANTS[v](im))
                done += 1
            offset += len(col)
    assert done == n
    for a in arrs.values():
        a.flush()
    np.savez(CACHE / f"{name}_meta.npz", y=rows[:, 2], gen=rows[:, 3])
    print(name, n, "images; fake fraction", rows[:, 2].mean(), flush=True)


def main():
    rng = np.random.default_rng(SEED)
    tr_files = sorted((DATA / "genimage").glob("train-*.parquet"))
    va_files = sorted((DATA / "genimage").glob("val-*.parquet"))
    df_files = sorted((DATA / "defactify").glob("test-*.parquet"))

    tr = index_parquet(tr_files, "label", "generator")
    va = index_parquet(va_files, "label", "generator")
    df = index_parquet(df_files, "Label_A", "Label_B")
    for nm, ix in [("genimage-train", tr), ("genimage-val", va), ("defactify", df)]:
        pairs, c = np.unique(ix[:, 2:], axis=0, return_counts=True)
        print(nm, {tuple(map(int, p)): int(k) for p, k in zip(pairs, c)}, flush=True)

    used = np.zeros(len(tr), bool)
    splits = {
        "train": (tr_files, balanced_pick(tr, rng, 3000, 3000, used), "image", ["clean"]),
        "calib": (tr_files, balanced_pick(tr, rng, 700, 700, used), "image", ["clean", "zoom"]),
        "meta": (tr_files, balanced_pick(tr, rng, 1300, 1300, used), "image", ["clean", "zoom"]),
    }
    used = np.zeros(len(va), bool)
    test = balanced_pick(va, rng, 1750, 1750, used)
    splits["test"] = (va_files, test, "image", ["clean", "zoom", "jpeg50", "blur"])
    used = np.zeros(len(df), bool)
    splits["ood"] = (df_files, balanced_pick(df, rng, 1500, 1500, used), "Image", ["clean", "zoom"])
    for name, (files, rows, col, variants) in splits.items():
        materialise(name, files, rows, col, variants)


if __name__ == "__main__":
    main()
