# PRADA

Parameter-efficient adaptation of time-series foundation models (TSFMs) to ECG classification.
The frozen encoder sees each record twice, as the raw signal and as an R-peak aligned beat sequence. A
shared-bottleneck LoRA (common down-projection, one up-projection per view) adapts the encoder, and a small gate
driven by rhythm statistics (RR-interval variability, heart rate) mixes the two predictions per class.

Backbones: MOMENT, Mantis.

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
