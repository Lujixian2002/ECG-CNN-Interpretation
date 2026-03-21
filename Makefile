PYTHON ?= python3
DOCKER_COMPOSE ?= docker compose

.PHONY: help install train-baseline train-attention train-baseline-adaptive-rr train-attention-adaptive-rr train-baseline-adaptive-rr-rr train-attention-adaptive-rr-rr train-attention-adaptive-rr-weighted-nocw train-baseline-weighted train-attention-weighted train-baseline-weighted-nocw train-attention-weighted-nocw visualize clean-processed docker-build docker-shell

help:
	@echo "Available targets:"
	@echo "  install           Install Python dependencies locally"
	@echo "  train-baseline    Train the compact 1-D CNN baseline"
	@echo "  train-attention   Train the attention-enhanced model"
	@echo "  train-baseline-adaptive-rr  Train the baseline with adaptive RR segmentation"
	@echo "  train-attention-adaptive-rr Train the attention model with adaptive RR segmentation"
	@echo "  train-baseline-adaptive-rr-rr Train adaptive RR baseline with RR features"
	@echo "  train-attention-adaptive-rr-rr Train adaptive RR attention with RR features"
	@echo "  train-attention-adaptive-rr-weighted-nocw Train adaptive RR attention with weighted sampling and no class weights"
	@echo "  train-baseline-weighted  Train the baseline with weighted sampling"
	@echo "  train-attention-weighted Train the attention model with weighted sampling"
	@echo "  train-baseline-weighted-nocw  Train the baseline with weighted sampling and no class weights"
	@echo "  train-attention-weighted-nocw Train the attention model with weighted sampling and no class weights"
	@echo "  visualize         Generate the baseline vs attention comparison figure"
	@echo "  clean-processed   Remove processed dataset artifacts"
	@echo "  docker-build      Build the Docker image"
	@echo "  docker-shell      Open a shell inside the Docker container"

install:
	$(PYTHON) -m pip install -r requirements.txt

train-baseline:
	$(PYTHON) -m src.train --config configs/baseline.yaml

train-attention:
	$(PYTHON) -m src.train --config configs/attention.yaml

train-baseline-adaptive-rr:
	$(PYTHON) -m src.train --config configs/baseline_adaptive_rr.yaml

train-attention-adaptive-rr:
	$(PYTHON) -m src.train --config configs/attention_adaptive_rr.yaml

train-baseline-adaptive-rr-rr:
	$(PYTHON) -m src.train --config configs/baseline_adaptive_rr_rrfeatures.yaml

train-attention-adaptive-rr-rr:
	$(PYTHON) -m src.train --config configs/attention_adaptive_rr_rrfeatures.yaml

train-attention-adaptive-rr-weighted-nocw:
	$(PYTHON) -m src.train --config configs/attention_adaptive_rr_weighted_noclassweight.yaml

train-baseline-weighted:
	$(PYTHON) -m src.train --config configs/baseline_weighted_sampler.yaml

train-attention-weighted:
	$(PYTHON) -m src.train --config configs/attention_weighted_sampler.yaml

train-baseline-weighted-nocw:
	$(PYTHON) -m src.train --config configs/baseline_weighted_sampler_noclassweight.yaml

train-attention-weighted-nocw:
	$(PYTHON) -m src.train --config configs/attention_weighted_sampler_noclassweight.yaml

visualize:
	$(PYTHON) -m src.visualize \
		--baseline-checkpoint outputs/baseline/best.pt \
		--attention-checkpoint outputs/attention/best.pt \
		--split test \
		--target-label V \
		--output-dir outputs/visualizations

clean-processed:
	rm -rf data/processed

docker-build:
	$(DOCKER_COMPOSE) build

docker-shell:
	$(DOCKER_COMPOSE) run --rm ecg-baselines bash
