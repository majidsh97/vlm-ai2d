VLM_ROOT ?= /var/tmp/vlm
PYTHON := $(VLM_ROOT)/venv/bin/python
PIP := $(VLM_ROOT)/venv/bin/pip

.PHONY: setup setup-serving download-sft download-ai2d-full download-dpo prepare train-sft train-local train-ai2d-full eval-ai2d-full train-dpo evaluate serve benchmark publish-hf test all

setup:
	mkdir -p $(VLM_ROOT)/{data,cache,outputs,reports}
	python3 -m venv $(VLM_ROOT)/venv
	$(PIP) install --upgrade pip
	$(PIP) install -e '.[dev]'

setup-serving:
	$(PIP) install -e '.[serve]'

download-sft:
	$(PYTHON) scripts/data/download_dataset.py sft --limit 50000

download-dpo:
	$(PYTHON) scripts/data/download_dataset.py dpo --limit 12000

download-ai2d-full:
	$(PYTHON) scripts/data/download_dataset.py sft --limit 2434 --eval-ratio 0.20 --output-name ai2d_full --materialize

prepare: download-sft download-dpo

train-sft:
	VLM_ROOT=$(VLM_ROOT) $(VLM_ROOT)/venv/bin/torchrun --standalone --nproc_per_node=4 -m vlm.training.sft --config configs/training/sft.yaml

train-local:
	VLM_ROOT=$(VLM_ROOT) $(PYTHON) -m vlm.training.sft --config configs/training/local_sft.yaml --no-fsdp

train-ai2d-full:
	VLM_ROOT=$(VLM_ROOT) $(PYTHON) -m vlm.training.sft --config configs/training/ai2d_full.yaml --no-fsdp

eval-ai2d-full:
	VLM_ROOT=$(VLM_ROOT) $(PYTHON) -m vlm.evaluation.choice_accuracy --input $(VLM_ROOT)/data/ai2d_full/eval.jsonl --adapter $(VLM_ROOT)/outputs/ai2d-full-sft/final --output $(VLM_ROOT)/reports/ai2d-generations.jsonl --report $(VLM_ROOT)/reports/ai2d-accuracy.json

train-dpo:
	VLM_ROOT=$(VLM_ROOT) $(VLM_ROOT)/venv/bin/torchrun --standalone --nproc_per_node=4 -m vlm.training.dpo --config configs/training/dpo.yaml

evaluate:
	VLM_ROOT=$(VLM_ROOT) bash scripts/evaluation/evaluate.sh

serve:
	VLM_ROOT=$(VLM_ROOT) bash scripts/serving/serve.sh

benchmark:
	VLM_ROOT=$(VLM_ROOT) $(PYTHON) -m vlm.serving.benchmark --output $(VLM_ROOT)/reports/benchmark.json

publish-hf:
	@test -n "$(HF_REPO_ID)" || (echo "Set HF_REPO_ID=username/repository" && exit 2)
	$(PYTHON) scripts/serving/publish_huggingface.py --repo-id $(HF_REPO_ID)

test:
	$(PYTHON) -m pytest -q

all: prepare train-sft train-dpo evaluate benchmark
