# PRADA: Phase- and Rhythm-Aware Adaptation of Time Series Foundation Models for ECG

PRADA is a parameter-efficient framework that adapts pretrained **general-purpose** time series foundation models
(TSFMs) to ECG, without ECG-specific re-pretraining, by jointly preserving phase-consistent cardiac morphology and
native inter-beat timing.

## Why

ECG carries two complementary kinds of information: the morphology of the P-QRS-T complex within a beat, and the
timing between beats. General-purpose TSFMs cut a signal into patches whose boundaries ignore cardiac phase, so the
same beat morphology can be represented differently depending on where it falls on the patch grid. Aligning beats
fixes this but discards their original spacing. PRADA keeps both views.

## Method

1. **Phase-locked encoding.** R-peaks are detected (NeuroKit2), a window of 200 ms before and 400 ms after each
   peak is cut, and 12 beats are concatenated (cyclically repeated if fewer are found).
2. **Shared-bottleneck LoRA.** The frozen TSFM encodes the original and the beat-aligned ECG. In the query and value
   projections, both share one low-rank down-projection and each has its own up-projection (r = 8, alpha = 16).
3. **Rhythm-conditional gating.** A small MLP maps the rhythm vector [CV(RR), heart rate] to a correction of
   class-wise mixing weights, which combine the logits of the two views for each record and class.

The paper evaluates four backbones (MOMENT, LPTM, Mantis, SymTime) on seven diagnostic tasks from PTB-XL,
Chapman-Shaoxing-Ningbo, CPSC2018 and PhysioNet2017, and reports that PRADA improves on linear probing in 27 of 28
backbone-task combinations.

## This repository

It currently contains the code for the **MOMENT** and **Mantis** backbones: data preparation, preprocessing, PRADA
training and evaluation, and the linear-probing baseline. LPTM and SymTime are not included yet.

**Status.** Checked on the PTB-XL `form` task (seed 0) only. Mantis: PRADA training and evaluation. MOMENT: the
LoRA gradient test and evaluation of a previously trained checkpoint; a full training run with this code has not
been completed yet. The data preparation scripts reproduce the arrays used in our experiments; training on the
other datasets has not been re-run with this code.

## 1. Install

Use separate environments (their dependencies conflict). A CUDA GPU is required for training.

| environment | file | used for |
|---|---|---|
| main | `requirements/moment.txt` | MOMENT |
| mantis | `requirements/mantis.txt` | Mantis |
| preprocess | `requirements/preprocess.txt` | data preparation |

Run all commands from the repository root. MOMENT and Mantis weights are downloaded from Hugging Face.

## 2. Data

Datasets are not redistributed. Layout expected by the code (`data/` or `$PRADA_DATA_ROOT`):

```
data/{task}/{train,val,test}_data.npy          (N, T, C), 100 Hz
data/{task}/{train,val,test}_labels.npy        (N, n_classes), 0/1
data/{task}/{train,val,test}_beats.npy         written by preprocessing
data/{task}/{train,val,test}_rr_features.npy   written by preprocessing
```

Step 1, in the preprocessing environment:

```bash
# superclass, subclass, form, rhythm
python scripts/prepare/ptbxl.py --raw_dir PTBXL_ROOT --benchmark_code ecg_ptbxl_benchmarking/code
python scripts/prepare/csn.py --raw_dir CSN_ROOT --csv_dir SPLIT_DIR
python scripts/prepare/cpsc.py --raw_dir CPSC_ROOT --csv_dir SPLIT_DIR
python scripts/prepare/physionet2017.py --raw_dir training2017
```

CSN and CPSC use the record split lists distributed with the MERL code base.

Step 2, once per task:

```bash
python -m prada.data.preprocess --task form --data_root data --fs 100
```

**Your own dataset:** put `data` and `labels` arrays under `data/mytask/`, add the class names to
`prada/tasks.py`, and run step 2. Training treats labels as independent binary targets (BCE).

## 3. Train and evaluate

```bash
# TSFM + PRADA: trains, tests the best validation epoch, saves a checkpoint and a JSON
python -m prada.train --task form --model_name moment --seed 0

# evaluate a saved checkpoint again
python -m prada.evaluate --checkpoint checkpoints/prada_moment_form_seed0.pt

# TSFM alone (linear probe on the raw signal)
python -m prada.train_lp --task form --model_name moment --seed 0
```

- `--model_name {moment,mantis}`
- `--label_ratio 0.1` trains on 10% of the training records (fixed subset); validation and test stay complete.
- Results go to `results/`, checkpoints (trainable parameters only) to `checkpoints/`.
- Memory: MOMENT needs about 22 GB at batch size 64.

## 4. Check that LoRA trains

The dual-view forward interacts with gradient checkpointing in MOMENT. Before training on a new
environment (especially a different `transformers` version), run:

```bash
python -m tests.check_lora_grads --models moment
```

Training also stops with an error if any LoRA tensor is unchanged at the end.

## Citation

A preliminary version of this work was reported at a workshop:

```bibtex
@inproceedings{seo2026prada,
  title     = {{PRADA}: Phase-Rhythm Adaptation of Time Series Foundation Models for {ECG}},
  author    = {Seo, Hyunwoo and Lim, Chiehyeon},
  booktitle = {NeurIPS 2026 Workshop on Foundation Models for the Brain and Body},
  year      = {2026},
  url       = {https://openreview.net/forum?id=XOvjHl8XIm}
}
```
