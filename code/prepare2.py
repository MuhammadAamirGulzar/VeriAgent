"""Round 2 data (added after the first results; see paper, Sec. V-F).

fresh  : untouched Tiny-GenImage validation shards 1 and 3 -> clean, jpeg50, blur, noise
fresh_ood : untouched Defactify test shards 1 and 3 -> clean
meta_aug  : the existing controller split with one random corruption per image
            (JPEG q30-95, blur radius 0.5-2, both, or down/up-scaling). Gaussian noise
            is deliberately NOT used here, so 'noise' on the fresh set is an unseen corruption.
Fresh images are checked for exact duplicates against every earlier split.
"""
import hashlib
import io

import numpy as np
from PIL import Image, ImageFilter

import prepare as P

RNG = np.random.default_rng(2026)


NOISE_RNG = np.random.default_rng(7)


def noise(im):
    """Additive Gaussian noise, sigma = 6 grey levels."""
    a = np.asarray(im, np.float32) + NOISE_RNG.normal(0, 6, (224, 224, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


P.VARIANTS["noise"] = noise


def corrupt(im, rng):
    op = rng.integers(4)
    if op in (0, 2):
        im = im.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.5, 2.0))))
    if op in (1, 2):
        b = io.BytesIO()
        im.save(b, "JPEG", quality=int(rng.integers(30, 96)))
        im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    if op == 3:
        s = int(224 * rng.uniform(0.5, 0.9))
        im = im.resize((s, s), Image.BILINEAR).resize((224, 224), Image.BICUBIC)
    return im


def digest(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    fresh_gi = sorted((P.DATA / "genimage").glob("fresh-val-*.parquet"))
    fresh_df = sorted((P.DATA / "defactify").glob("fresh-test-*.parquet"))
    gi = P.index_parquet(fresh_gi, "label", "generator")
    df = P.index_parquet(fresh_df, "Label_A", "Label_B")
    for nm, ix in [("fresh", gi), ("fresh_ood", df)]:
        pairs, c = np.unique(ix[:, 2:], axis=0, return_counts=True)
        print(nm, {tuple(map(int, p)): int(k) for p, k in zip(pairs, c)}, flush=True)
    n_fake_gen = min(np.sum((gi[:, 2] == 1) & (gi[:, 3] == g)) for g in set(gi[gi[:, 2] == 1, 3]))
    n_gens = len(set(gi[gi[:, 2] == 1, 3]))
    n = int(min(n_fake_gen * n_gens, np.sum(gi[:, 2] == 0)))
    rows = P.balanced_pick(gi, RNG, n, n - n % n_gens, np.zeros(len(gi), bool))
    P.materialise("fresh", fresh_gi, rows, "image", ["clean", "jpeg50", "blur", "noise"])
    rows = P.balanced_pick(df, RNG, 1500, 1500, np.zeros(len(df), bool))
    P.materialise("fresh_ood", fresh_df, rows, "Image", ["clean"])

    meta = np.load(P.CACHE / "meta_clean.npy", mmap_mode="r")
    out = np.lib.format.open_memmap(P.CACHE / "meta_aug.npy", mode="w+", dtype=np.uint8, shape=meta.shape)
    for i in range(len(meta)):
        out[i] = np.asarray(corrupt(Image.fromarray(np.asarray(meta[i])), RNG))
    out.flush()
    print("meta_aug", len(meta), flush=True)

    old = set()
    for split in ("train", "calib", "meta", "test", "ood"):
        a = np.load(P.CACHE / f"{split}_clean.npy", mmap_mode="r")
        old.update(digest(a[i]) for i in range(len(a)))
    for split in ("fresh", "fresh_ood"):
        a = np.load(P.CACHE / f"{split}_clean.npy", mmap_mode="r")
        dup = sum(digest(a[i]) in old for i in range(len(a)))
        print(split, "exact duplicates of earlier images:", dup, flush=True)


if __name__ == "__main__":
    main()
