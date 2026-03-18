PYTHON ?= python3
DOCKER_COMPOSE ?= docker compose

.PHONY: help install train-baseline train-attention visualize clean-processed docker-build docker-shell

help:
	@echo "Available targets:"
	@echo "  install           Install Python dependencies locally"
	@echo "  train-baseline    Train the compact 1-D CNN baseline"
	@echo "  train-attention   Train the attention-enhanced model"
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
