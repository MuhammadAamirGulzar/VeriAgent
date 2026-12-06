# VeriAgent

A budget-aware multi-agent framework with evidence verification for explainable deepfake and media forensics.

This repository holds the experiment code for the reduced, image-only prototype of VeriAgent. A planner decides which forensic agent to call next under a cost budget. Each agent's output is calibrated, a context-gated aggregator fuses the evidence in log-odds space, and the system refers the least certain images to a human instead of guessing.

**Authors:** Muhammad Aamir Gulzar and Tajwar Mehmood, Department of Computer Science, National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan.

## What the prototype covers

Implemented:

- four frozen tool agents: a CLIP ViT-L/14 probe, a DINOv2-small probe, a frequency and noise-residual classifier, and a CLIP text-prompt "semantic" head
- per-agent calibration with a context-dependent temperature
- two fusion gates: a convex (softmax) gate in round 1, and an additive log-odds gate in round 2
- a budget-aware planner trained with REINFORCE after imitating a greedy oracle
- abstention with a referral band
- a disagreement check with zoomed re-examination

Not implemented: the temporal and provenance agents, the VLM prosecutor and defender debate, region maps and localization, and the episodic memory.

## Main results (round 2, mean of 3 seeds)

*Fresh* is 3,500 Tiny-GenImage images that were never touched during development. *Defactify* is 3,000 out-of-domain images, also untouched. The full table, with all baselines, is in `results/tab_v2.tex`.

| Method | Fresh AUC | Fresh blur AUC | Defactify AUC | Agent calls | Latency (ms) |
|---|---|---|---|---|---|
| Best single agent | 0.916 | 0.814 | 0.836 | 1.00 | 833 |
| Uniform average | 0.938 | 0.831 | 0.839 | 4.00 | 964 |
| Logistic stacking | 0.942 | 0.823 | 0.842 | 4.00 | 964 |
| Additive gate, no augmentation | 0.941 | 0.825 | 0.843 | 4.00 | 964 |
| Additive gate + augmentation (ours) | 0.933 | 0.846 | 0.835 | 4.00 | 964 |
| Planner + additive gate (ours) | 0.920 | 0.842 | 0.813 | 2.68 | 740 |

In short:

- Under blur, corruption-aware training made the gate significantly better than uniform averaging. The same training cost 0.007 AUC on clean images.
- The planner cut latency by 23% for a loss of 0.013 AUC.
- Referring the least certain 20% of images to a human raised accuracy from 0.859 to 0.915.
- Uniform averaging is a strong baseline. The gains over it are reported as measured, including the cases where it wins.

## Repository layout

```
code/      all scripts, plus the console logs of both runs
results/   JSON results, per-image probabilities (.npz) and the LaTeX tables
figs/      cost versus AUC curves for round 1 and round 2
```

## Setup

Tested with Python 3.13 on Windows 11 with an NVIDIA GTX 1650 (4 GB) and 8 GB RAM.

```
pip install -r requirements.txt
```

Install a CUDA build of PyTorch that matches your driver (see pytorch.org). The extraction step expects a CUDA GPU.

## Data

The datasets are not included. Download these Parquet shards from Hugging Face. Then either put them under `data/` at the repository root or point the environment variable `VERIAGENT_DATA` at the folder that holds them.

| Local name | Hugging Face dataset | Source shard | Used in |
|---|---|---|---|
| `genimage/train-{00,03,06,09,12}.parquet` | `TheKernel01/Tiny-GenImage` | `data/train-000XX-of-00014` | round 1 |
| `genimage/val-{0,2}.parquet` | `TheKernel01/Tiny-GenImage` | `data/validation-0000X-of-00004` | round 1 |
| `defactify/test-{0,4}.parquet` | `Rajarshi-Roy-research/Defactify_Image_Dataset` | `data/test-0000X-of-00008` | round 1 |
| `genimage/fresh-val-{1,3}.parquet` | `TheKernel01/Tiny-GenImage` | `data/validation-0000X-of-00004` | round 2 test |
| `defactify/fresh-test-{1,3}.parquet` | `Rajarshi-Roy-research/Defactify_Image_Dataset` | `data/test-0000X-of-00008` | round 2 test |

Check each dataset's licence before you reuse it. Tiny-GenImage is CC BY-NC-SA 4.0.

## Running the experiments

Run the scripts from the `code/` folder, in this order.

**Round 1** (convex gate, clean training data):

```
python prepare.py          # fixed splits and identical preprocessing for every image
python extract.py          # agent features and measured latency (the slowest step)
python experiments.py      # training, evaluation, leave-one-generator-out
python verifier_sweep.py   # verifier threshold ablation
python make_figures.py     # ../figs/curves.pdf
python make_tables.py      # ../results/tab_indomain.tex, tab_shift.tex
```

**Round 2** (additive gate, corruption-aware training, untouched test sets). `run_round2.sh` runs the first four steps and prints the log.

```
python prepare2.py                 # fresh test sets, corrupted controller copy, duplicate check
CLIP_FP32=1 python extract.py      # features for the new arrays
python check_fp32.py               # fp16 vs fp32 CLIP agreement
python experiments_v2.py           # all round 2 methods, 3 seeds, bootstrap, LOGO
python gate_weights.py             # gate weights on clean vs corrupted images
python posthoc_v2.py               # post-hoc comparisons (chosen after seeing the results)
python make_tables_v2.py           # ../results/tab_v2.tex, tab_boot.tex
python make_figures_v2.py          # ../figs/curves_v2.pdf
```

## Notes on the protocol

- Every image is resized to a 256-pixel short side, centre-cropped to 224 and re-encoded as JPEG quality 90 before any feature is computed. This stops file format or original resolution from acting as a real or fake shortcut.
- All round 2 settings, such as the L2 strength and the planner's lambda and tau, are chosen on a held-out selection split. The fresh test sets were evaluated once, by `experiments_v2.py`.
- `posthoc_v2.py` holds comparisons that were chosen after seeing the results, and they should be read as such.
- Planner costs are measured latencies on our machine, so planner numbers will differ on other hardware.
- `run_log.txt` and `round2_log.txt` are the console output of the original runs. Local data paths in them are replaced by `<VERIAGENT_DATA>`.

## Licence

The code is released under the MIT License (see `LICENSE`). The datasets keep their own licences.
