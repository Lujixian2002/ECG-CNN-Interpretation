# ECG-CNN-Interpretation

This repository contains a CS273P final project on ECG heartbeat classification with 1-D CNNs on the MIT-BIH Arrhythmia Database. The project started from a compact CNN baseline inspired by Kiranyaz et al., then expanded into a series of controlled ablations:

- compact baseline 1-D CNN
- temporal-attention variant
- adaptive RR-based beat segmentation
- imbalance-aware sampling experiments
- RR-feature fusion on top of adaptive segmentation
- qualitative visualization of waveforms, feature maps, and attention

The current best model in this repository is:

- `attention + adaptive_rr + RR features`
- Test accuracy: `0.9306`
- Test macro-F1: `0.5060`
- Config: [configs/attention_adaptive_rr_rrfeatures.yaml](/Users/lujixian/Documents/Courses/273P%20MACH%20LRN%20%26%20DATA%20MIN/ECG/configs/attention_adaptive_rr_rrfeatures.yaml)

## Project Overview

Problem:
- Classify heartbeat-level ECG segments from MIT-BIH into the AAMI 5 classes: `N`, `S`, `V`, `F`, `Q`

Motivation:
- Heartbeat classification is clinically meaningful and class-imbalanced
- Simple fixed-window baselines are often not enough
- We wanted to test whether better segmentation and rhythm-aware features improve macro-F1 under a strict record-wise split

Core project contributions:
- A reproducible MIT-BIH beat-level pipeline with strict inter-patient record split
- A compact CNN baseline and an attention extension
- Adaptive RR-based segmentation with interpolation back to a fixed input length
- RR-feature fusion to jointly model morphology and rhythm
- A set of ablations that isolate what actually improves macro-F1

## Repository Structure

```text
.
├── configs/
├── notebooks/
├── report/
├── src/
│   ├── data/
│   └── models/
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

## Dataset

Dataset:
- PhysioNet MIT-BIH Arrhythmia Database (`mitdb`)
- URL: https://physionet.org/content/mitdb/

Important protocol choices:
- Sampling rate: `360 Hz`
- Beat-level classification
- Record-wise split before beat extraction to avoid leakage
- AAMI 5-class grouping
- Four paced records excluded: `102`, `104`, `107`, `217`

Split used in this project:
- Train: `101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122`
- Validation: `124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230`
- Test: `100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234`

The dataset is downloaded automatically through `wfdb` during the first run. No private dataset is used, so a sample dataset is not required.

## Setup

### Local Python

```bash
git clone https://github.com/Lujixian2002/ECG-CNN-Interpretation.git
cd ECG-CNN-Interpretation
python3 -m pip install -r requirements.txt
```

### Docker

```bash
docker compose build
docker compose run --rm ecg-baselines bash
```

## How To Train

Baseline and main ablations:

```bash
python -m src.train --config configs/baseline.yaml
python -m src.train --config configs/attention.yaml
python -m src.train --config configs/baseline_adaptive_rr.yaml
python -m src.train --config configs/attention_adaptive_rr.yaml
python -m src.train --config configs/baseline_adaptive_rr_rrfeatures.yaml
python -m src.train --config configs/attention_adaptive_rr_rrfeatures.yaml
```

Recommended one-command shortcuts:

```bash
make train-baseline
make train-attention
make train-baseline-adaptive-rr
make train-attention-adaptive-rr
make train-baseline-adaptive-rr-rr
make train-attention-adaptive-rr-rr
```

## How To Evaluate

Each training run writes:

- `best.pt`
- `history.csv`
- `metrics.json`

Key result files already generated in this workspace:

- [outputs/baseline/metrics.json](/Users/lujixian/Documents/Courses/273P%20MACH%20LRN%20%26%20DATA%20MIN/ECG/outputs/baseline/metrics.json)
- [outputs/attention/metrics.json](/Users/lujixian/Documents/Courses/273P%20MACH%20LRN%20%26%20DATA%20MIN/ECG/outputs/attention/metrics.json)
- [outputs/baseline_adaptive_rr/metrics.json](/Users/lujixian/Documents/Courses/273P%20MACH%20LRN%20%26%20DATA%20MIN/ECG/outputs/baseline_adaptive_rr/metrics.json)
- [outputs/attention_adaptive_rr_rrfeatures/metrics.json](/Users/lujixian/Documents/Courses/273P%20MACH%20LRN%20%26%20DATA%20MIN/ECG/outputs/attention_adaptive_rr_rrfeatures/metrics.json)

Expected outputs:
- JSON metrics for the test split
- CSV training history
- best model checkpoint
- optional visual comparison figure

## How To Generate Visualizations

```bash
python -m src.visualize \
  --baseline-checkpoint outputs/baseline/best.pt \
  --attention-checkpoint outputs/attention_adaptive_rr_rrfeatures/best.pt \
  --split test \
  --target-label V \
  --output-dir outputs/visualizations
```

Generated visualization artifacts include:
- waveform plots
- final feature map channels
- attention overlays
- prediction comparison

## Demo Notebook

A runnable walkthrough notebook is included at:

- [notebooks/demo.ipynb](/Users/lujixian/Documents/Courses/273P%20MACH%20LRN%20%26%20DATA%20MIN/ECG/notebooks/demo.ipynb)

The notebook is designed for the teaching staff to:
- inspect the repository outputs
- compare model variants
- visualize the best results
- rerun the strongest models if desired

## Final Report

The LaTeX source for the final report is included at:

- [report/final_report.tex](/Users/lujixian/Documents/Courses/273P%20MACH%20LRN%20%26%20DATA%20MIN/ECG/report/final_report.tex)
- [report/references.bib](/Users/lujixian/Documents/Courses/273P%20MACH%20LRN%20%26%20DATA%20MIN/ECG/report/references.bib)

Compile it with:

```bash
cd report
pdflatex final_report.tex
bibtex final_report
pdflatex final_report.tex
pdflatex final_report.tex
```

## Reproducibility Notes

- Data and outputs are ignored by Git
- To rebuild processed data from scratch:

```bash
make clean-processed
```

- The adaptive RR and RR-feature variants use separate processed dataset directories to avoid mixing cached preprocessing results
- RR features are standardized using training-split statistics only

## Borrowed Code And Original Contributions

This repository does not copy a third-party training codebase. The implementation in `src/` was created for this course project.

What is borrowed conceptually:
- compact 1-D CNN baseline direction from Kiranyaz et al.
- MIT-BIH benchmark usage
- inter-patient split practice following de Chazal-style evaluation
- adaptive segmentation and RR-feature motivation from later ECG literature

What is original in this repository:
- the full PyTorch implementation
- the strict preprocessing pipeline used here
- the attention variant
- the adaptive RR implementation used in this codebase
- the RR-feature fusion ablations and experimental comparisons
- the visualization and analysis workflow

## Best Current Results

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Baseline | 0.7438 | 0.2465 |
| Attention | 0.8983 | 0.3302 |
| Baseline + Adaptive RR | 0.9228 | 0.3861 |
| Attention + Adaptive RR | 0.8438 | 0.2964 |
| Attention + Adaptive RR + Weighted Sampler | 0.8885 | 0.3266 |
| Baseline + Adaptive RR + RR Features | 0.8828 | 0.3845 |
| Attention + Adaptive RR + RR Features | 0.9306 | 0.5060 |

## References

- Kiranyaz, S., Ince, T., Abdeljaber, O., Avci, O., and Gabbouj, M. "1-D Convolutional Neural Networks for Signal Processing Applications." ICASSP 2019.
- de Chazal, P., O'Dwyer, M., and Reilly, R. B. "Automatic classification of heartbeats using ECG morphology and heartbeat interval features." IEEE Transactions on Biomedical Engineering, 2004.
- Goldberger, A. L. et al. "PhysioBank, PhysioToolkit, and PhysioNet." Circulation, 2000.
- Lim, K. et al. ECG classification with adaptive beat segmentation and relative heart rate information, 2024.
- Wang, T. et al. "Automatic ECG Classification Using Continuous Wavelet Transform and Convolutional Neural Network." Entropy, 2021.
