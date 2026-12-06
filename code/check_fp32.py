"""Checks that fp32 CLIP features (round 2) match the cached fp16 features (round 1)."""
import os
os.environ["CLIP_FP32"] = "1"
import numpy as np
import torch
import extract as E

a = np.load(E.CACHE / "test_clean.npy", mmap_mode="r")[:200]
old = np.load(E.CACHE / "feat_clip_test_clean.npy")[:200]
with torch.inference_mode():
    f = E.load_clip()
    new = np.concatenate([f(a[i:i + 8]) for i in range(0, 200, 8)])
cos = (old * new).sum(1)
print(f"fp16 vs fp32 CLIP embeddings, 200 images: cosine min {cos.min():.5f} mean {cos.mean():.5f}")
