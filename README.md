# ECG Beat Classification Baselines with Docker

This repository provides a compact, reproducible ECG classification project based on the 1-D CNN line of work summarized by Kiranyaz et al., "1-D Convolutional Neural Networks for Signal Processing Applications" (ICASSP 2019), using the MIT-BIH Arrhythmia Database as the benchmark dataset.

The project contains:

- A compact baseline 1-D CNN inspired by the paper's shallow `CNN layers + MLP layers` design.
- A second model that adds temporal attention on top of the same convolutional backbone.
- A strict record-wise beat extraction pipeline for MIT-BIH to avoid train/test leakage.
- Visualization tools for waveform inspection, feature map analysis, and attention comparison.
- Docker support for a consistent runtime environment.

## Reproduction Goal

The ICASSP 2019 paper is a review paper, not a full benchmark implementation spec. It explicitly describes compact 1-D CNNs for ECG monitoring as shallow architectures composed of convolutional layers followed by MLP layers, operating directly on raw 1-D beats, and reporting five heartbeat classes (`N`, `S`, `V`, `F`, `Q`) on MIT-BIH. This repository follows that setup as closely as possible while making the following auditable assumptions:

1. The model is implemented as a compact three-block 1-D CNN followed by a small MLP head.
2. MIT-BIH preprocessing is done at the beat level, centered around annotated beats, using raw waveforms only.
3. To prevent data leakage, beats are extracted only after a record-level split. The project uses the widely adopted de Chazal inter-patient partition.
4. Four paced MIT-BIH records (`102`, `104`, `107`, `217`) are excluded from the split to match common AAMI-style evaluation practice.
5. The attention model changes only the aggregation head so the comparison stays fair.

## Dataset Protocol

The dataset pipeline downloads the MIT-BIH Arrhythmia Database through `wfdb`.

Key design choices:

- Dataset: PhysioNet MIT-BIH Arrhythmia Database (`mitdb`)
- Sampling rate: 360 Hz
- Split policy: record-wise inter-patient split
- Leakage prevention: no beats from the same record appear in both train/validation/test
- Labels: AAMI 5-class grouping
- Input: normalized single-beat waveform windows centered on annotated beats

Split definition:

- Train records: `101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122`
- Validation records: `124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230`
- Test records: `100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234`

The split is implemented before beat extraction, which is the important part for avoiding leakage.

## Project Structure

```text
.
├── configs/
├── data/
├── outputs/
├── src/
│   ├── data/
│   └── models/
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Repository Setup

### Clone and initialize

```bash
git clone <your-repository-url>
cd ECG
```

This repository is designed so that data files and experiment outputs stay untracked by default. Only source code, configs, and documentation should be committed.

## Quick Start

### 1. Build the Docker image

```bash
docker compose build
```

### 2. Start a shell in the container

```bash
docker compose run --rm ecg-baselines bash
```

### 3. Train the baseline model

```bash
python -m src.train --config configs/baseline.yaml
```

### 4. Train the attention model

```bash
python -m src.train --config configs/attention.yaml
```

### 5. Generate visualizations

```bash
python -m src.visualize \
  --baseline-checkpoint outputs/baseline/best.pt \
  --attention-checkpoint outputs/attention/best.pt \
  --split test \
  --target-label V \
  --output-dir outputs/visualizations
```

## One-Command Workflow

For convenience, the repository also includes a `Makefile`.

```bash
make install
make train-baseline
make train-attention
make visualize
```

Docker shortcuts are also available:

```bash
make docker-build
make docker-shell
```

## Visual Analysis

The visualization script produces a comparison figure that includes:

- The raw heartbeat waveform
- Final convolutional feature maps from the baseline
- Final convolutional feature maps from the attention model
- Attention weights overlaid on the waveform

This supports qualitative analysis of:

- Whether the learned features track the QRS morphology
- How the baseline and attention variants differ in temporal emphasis
- Whether attention concentrates on clinically meaningful waveform regions

## Outputs

Each training run writes:

- `best.pt`: best checkpoint selected by validation macro-F1
- `history.csv`: epoch-by-epoch training and validation history
- `metrics.json`: final test metrics and metadata

Visualization outputs are written to `outputs/visualizations/`.

## Reproducibility Notes

- The first training run downloads MIT-BIH automatically into `data/mitdb/`.
- Downloaded data and generated outputs are ignored by Git via `.gitignore`.
- To rerun preprocessing from scratch, remove `data/processed/` or run:

```bash
make clean-processed
```

## Sharing the Project

To make the project easy for others to use:

- Commit source code, configs, README, Docker files, and helper scripts.
- Do not commit `data/` or `outputs/`.
- Share trained checkpoints separately only if needed for demonstration.
- Keep experiment settings in versioned YAML files under `configs/`.

## Notes on Strictness

This repository is intended as a strong, clean baseline rather than a claim of exact line-by-line reproduction of the original internal implementation. The main reason is that the cited paper summarizes the method family but does not fully specify every architecture and training hyperparameter needed for exact replication.

What is kept strict:

- Raw 1-D beat input
- Compact shallow CNN design
- Five-class heartbeat classification
- MIT-BIH benchmark usage
- Record-wise split to avoid leakage

What remains configurable:

- Beat window length
- Number of convolution channels
- Optimization details
- Attention module size

## References

- Kiranyaz, S., Ince, T., Abdeljaber, O., Avci, O., and Gabbouj, M. "1-D Convolutional Neural Networks for Signal Processing Applications." ICASSP 2019.
- PhysioNet MIT-BIH Arrhythmia Database: https://physionet.org/content/mitdb/
- de Chazal et al. inter-patient evaluation protocol, commonly used in MIT-BIH heartbeat classification studies.
