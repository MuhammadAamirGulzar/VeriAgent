"""Step 2: run the four tool agents' frozen backbones once and cache their features.

A1 clip   : CLIP ViT-L/14 image embedding
A2 dino   : DINOv2-small CLS token + mean patch token
A3 freq   : residual-spectrum and noise statistics (CPU)
A4 sem    : CLIP ViT-B/32 zero-shot prompt similarities
Also computes the triage context vector c and measures per-image latency (batch 1).
One backbone is held in memory at a time, so this runs on a 4 GB GPU / 8 GB RAM.
"""
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace
from transformers import AutoModel, CLIPModel, CLIPTokenizer, CLIPVisionModelWithProjection

CACHE = Path(sys.argv[1] if len(sys.argv) > 1 else
             os.environ.get("VERIAGENT_DATA", Path(__file__).resolve().parent.parent / "data")) / "cache"
DEV = "cuda"
HAS_ACCELERATE = importlib.util.find_spec("accelerate") is not None
BATCH = 8
# CLIP_FP32=1: run CLIP ViT-L/14 in float32 (2.5x faster than fp16 on a GTX 1650).
# Used for the second round of data; latency is then written to a separate file.
CLIP_FP32 = os.environ.get("CLIP_FP32") == "1"
CLIP_NORM = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
IN_NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
PROMPTS_REAL = ["a real photograph taken by a camera", "an authentic, unedited photo",
                "a natural photo with realistic details"]
PROMPTS_FAKE = ["an AI-generated image", "a synthetic image made by a generative model",
                "a computer-generated picture with unnatural details"]


def to_tensor(batch, norm, dtype=torch.float16):
    x = torch.from_numpy(np.array(batch)).to(DEV).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(norm[0], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor(norm[1], device=DEV).view(1, 3, 1, 1)
    return ((x - mean) / std).to(dtype)


def load_clip():
    # vision tower only: avoids materialising the unused text encoder on low-RAM machines
    dtype = torch.float32 if CLIP_FP32 else torch.float16
    m = CLIPVisionModelWithProjection.from_pretrained(
        "openai/clip-vit-large-patch14", dtype=dtype).eval().to(DEV)

    def f(batch):
        e = m(pixel_values=to_tensor(batch, CLIP_NORM, dtype)).image_embeds
        return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
    return f


def load_dino():
    m = AutoModel.from_pretrained("facebook/dinov2-small", dtype=torch.float16).eval().to(DEV)

    def f(batch):
        h = m(pixel_values=to_tensor(batch, IN_NORM)).last_hidden_state.float()
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).cpu().numpy()
    return f


def load_sem():
    name = "openai/clip-vit-base-patch32"
    m = CLIPModel.from_pretrained(name, dtype=torch.float16).eval().to(DEV)
    tok = CLIPTokenizer.from_pretrained(name)
    t = tok(PROMPTS_REAL + PROMPTS_FAKE, padding=True, return_tensors="pt").to(DEV)
    with torch.no_grad():
        te = m.text_projection(m.text_model(**t).pooler_output).float()
        te = torch.nn.functional.normalize(te, dim=-1)

    def f(batch):
        out = m.vision_model(pixel_values=to_tensor(batch, CLIP_NORM))
        e = torch.nn.functional.normalize(m.visual_projection(out.pooler_output).float(), dim=-1)
        s = 100 * e @ te.T
        diff = s[:, 3:].mean(1, keepdim=True) - s[:, :3].mean(1, keepdim=True)
        return torch.cat([s, diff], 1).cpu().numpy()
    return f


YY, XX = np.mgrid[-112:112, -112:112]
RADIUS = np.sqrt(XX ** 2 + YY ** 2).astype(int)
COUNTS = np.bincount(RADIUS.ravel())


def freq_one(im):
    g = np.asarray(im, np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255
    res = g - gaussian_filter(g, 1.0)
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(res))))
    radial = (np.bincount(RADIUS.ravel(), spec.ravel()) / COUNTS)[:112]
    pooled = spec.reshape(28, 8, 28, 8).mean((1, 3)).ravel()
    s = res.std() + 1e-8
    stats = [res.mean(), s, np.mean((res / s) ** 3), np.mean((res / s) ** 4)]
    for dy, dx in [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (0, 8), (8, 0)]:
        stats.append(np.mean(res * np.roll(res, (dy, dx), (0, 1))) / s ** 2)
    return np.concatenate([radial, pooled, stats]).astype(np.float32)


def context_one(im):
    """Triage context: content statistics of the *processed* image only."""
    a = np.asarray(im, np.float32) / 255
    g = a.mean(2)
    sat = a.max(2) - a.min(2)
    power = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    hf = power[RADIUS > 56].sum() / (power.sum() + 1e-8)
    blocky = (np.abs(np.diff(g, axis=1))[:, 7::8].mean() /
              (np.abs(np.diff(g, axis=1)).mean() + 1e-8))
    return np.array([np.log(laplace(g).var() + 1e-8), np.log((g - gaussian_filter(g, 1)).std() + 1e-8),
                     g.mean(), g.std(), sat.mean(), np.log(hf + 1e-8), blocky], np.float32)


def main():
    files = sorted(p for p in CACHE.glob("*.npy") if not p.name.startswith("feat_"))
    for name, fn in [("freq", freq_one), ("ctx", context_one)]:
        for p in files:
            out = CACHE / f"feat_{name}_{p.stem}.npy"
            if out.exists():
                continue
            a = np.load(p, mmap_mode="r")
            np.save(out, np.stack([fn(a[i]) for i in range(len(a))]))
            print(name, p.stem, flush=True)

    latency = {}
    sample = np.load(CACHE / "test_clean.npy", mmap_mode="r")[:110]
    for name, fn in [("freq", freq_one), ("ctx", context_one)]:
        ts = []
        for i in range(len(sample)):
            t = time.perf_counter()
            fn(sample[i])
            ts.append(time.perf_counter() - t)
        latency[name] = float(np.median(ts[10:]) * 1000)

    for name, loader in [("clip", load_clip), ("dino", load_dino), ("sem", load_sem)]:
        with torch.inference_mode():
            f = loader()
            for p in files:
                out = CACHE / f"feat_{name}_{p.stem}.npy"
                if out.exists():
                    continue
                a = np.load(p, mmap_mode="r")
                t0, chunks = time.perf_counter(), []
                for i in range(0, len(a), BATCH):
                    chunks.append(f(a[i:i + BATCH]))
                    if i % (BATCH * 50) == 0:
                        print(name, p.stem, i, len(a), round(time.perf_counter() - t0, 1), "s", flush=True)
                np.save(out, np.concatenate(chunks))
                del a
                gc.collect()
                print(name, p.stem, "done", flush=True)
            ts = []
            for i in range(len(sample)):
                torch.cuda.synchronize()
                t = time.perf_counter()
                f(sample[i:i + 1])
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
            latency[name] = float(np.median(ts[10:]) * 1000)
        del f
        gc.collect()
        torch.cuda.empty_cache()
    latency["gpu"] = torch.cuda.get_device_name(0)
    (CACHE / ("latency_clipfp32.json" if CLIP_FP32 else "latency.json")).write_text(json.dumps(latency, indent=2))
    print(latency)


if __name__ == "__main__":
    main()
