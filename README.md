# ECG-CNN-Interpretation

Public GitHub repository for a project on inter-patient ECG heartbeat classification with compact 1-D CNNs on the MIT-BIH Arrhythmia Database.

## Project Overview

The final report focuses on 3-class heartbeat classification: `N`, `S`, `V`.

Main idea:
- start from a compact 1-D CNN baseline
- add temporal attention
- use adaptive RR-based beat segmentation
- fuse explicit RR features with waveform features

Final reported best model:
- tuned `attention + adaptive RR + RR features`
- test accuracy: `0.9539`
- test macro-F1: `0.7929`

## Installation

```bash
git clone https://github.com/Lujixian2002/ECG-CNN-Interpretation.git
cd ECG-CNN-Interpretation
python3 -m pip install -r requirements.txt
```

Optional Docker setup:

```bash
docker compose build
docker compose run --rm ecg-baselines bash
```

## Required Dependencies

All required packages are listed in [`requirements.txt`](./requirements.txt):

- `numpy`
- `scipy`
- `pandas`
- `matplotlib`
- `seaborn`
- `PyYAML`
- `scikit-learn`
- `tqdm`
- `wfdb`
- `torch`

## Dataset

Dataset:
- PhysioNet MIT-BIH Arrhythmia Database (`mitdb`)
- Download page: https://physionet.org/content/mitdb/

This project uses only public data. No private dataset is required, so no sample dataset is needed.

The dataset is downloaded automatically on first run by `wfdb` into `data/mitdb/`.

## Data Preprocessing

Preprocessing is automatic and happens inside the training/evaluation pipeline.

Pipeline summary:
- download MIT-BIH records if missing
- exclude paced records `102`, `104`, `107`, `217`
- apply the fixed inter-patient split from de Chazal et al.
- extract beat-centered segments
- optionally use adaptive RR segmentation
- resample each beat to length `256`
- z-normalize each beat
- optionally compute RR features
- save processed splits under `data/processed/`

You do not need to run a separate preprocessing script. Running training or evaluation will create the processed files if they do not already exist.

## How To Train

Final report model:

```bash
python -m src.train --config configs/attention_adaptive_rr_rrfeatures_3class_lr3e4_reg_s20.yaml
```

Main 3-class ablations:

```bash
python -m src.train --config configs/baseline_3class.yaml
python -m src.train --config configs/attention_3class.yaml
python -m src.train --config configs/baseline_adaptive_rr_3class.yaml
python -m src.train --config configs/attention_adaptive_rr_3class.yaml
python -m src.train --config configs/baseline_adaptive_rr_rrfeatures_3class.yaml
python -m src.train --config configs/attention_adaptive_rr_rrfeatures_3class.yaml
```

Five-seed final sweep used in the report:

```bash
python -m src.train --config configs/attention_adaptive_rr_rrfeatures_3class_lr3e4_reg_s20_seed13.yaml
python -m src.train --config configs/attention_adaptive_rr_rrfeatures_3class_lr3e4_reg_s20_seed16.yaml
python -m src.train --config configs/attention_adaptive_rr_rrfeatures_3class_lr3e4_reg_s20_seed20.yaml
python -m src.train --config configs/attention_adaptive_rr_rrfeatures_3class_lr3e4_reg_s20_seed42.yaml
python -m src.train --config configs/attention_adaptive_rr_rrfeatures_3class_lr3e4_reg_s20_seed73.yaml
```

## How To Evaluate

After training, evaluate by reading the generated metrics files and checkpoint artifacts in the output directory. The demo notebook also reloads `best.pt` and evaluates it on the test split.

For the final report model, the expected output directory is:

```bash
outputs/attention_adaptive_rr_rrfeatures_3class_lr3e4_reg_s20/
```

## Expected Output

Each training run writes:

- `best.pt` — best checkpoint selected by validation macro-F1
- `metrics.json` — final test metrics
- `history.csv` — epoch-by-epoch training history

For the final report model, the key values to compare against are:

- accuracy near `0.9539`
- macro-F1 near `0.7929`

Small differences can occur if you run a different config or seed.

## How To Reproduce The Report Results

1. Install dependencies.
2. Run the final model config:

```bash
python -m src.train --config configs/attention_adaptive_rr_rrfeatures_3class_lr3e4_reg_s20.yaml
```

3. Check:

```bash
outputs/attention_adaptive_rr_rrfeatures_3class_lr3e4_reg_s20/best.pt
outputs/attention_adaptive_rr_rrfeatures_3class_lr3e4_reg_s20/metrics.json
outputs/attention_adaptive_rr_rrfeatures_3class_lr3e4_reg_s20/history.csv
```

4. Compare the produced `metrics.json` against the report target:
- accuracy `0.9539`
- macro-F1 `0.7929`

To reproduce the main ablation table, run the 3-class ablation configs listed above.

To reproduce the five-seed summary, run the five `..._seed*.yaml` configs listed above.

## Demo Notebook

The required demo notebook is:

- [`notebooks/demo.ipynb`](./notebooks/demo.ipynb)