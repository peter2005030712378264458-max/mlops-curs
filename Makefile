.PHONY: up start stop down logs status build rebuild smoke chunk upload-qwen test evaluate evaluate-validation evaluate-test

PYTHON ?= .venv/bin/python
EVAL_PYTHON ?= $(PYTHON)
EVAL_ARGS ?= --allow-different-corpora

up:
	bash scripts/start-docker.sh

start:
	docker compose up -d --no-build

stop:
	docker compose stop

down:
	docker compose down

logs:
	docker compose logs -f

status:
	docker compose ps

build:
	docker build --tag simple-rag-agent:local .

rebuild: build
	docker compose up -d --no-build api

smoke: build
	bash scripts/smoke-test.sh simple-rag-agent:local

chunk:
	docker compose run --rm -v "./data:/app/data" api python -m simple_agent chunk

upload-qwen:
	docker compose run --rm -v "./data:/app/data" api python -m simple_agent upload --provider qwen

test:
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) -m unittest discover -s evaluation -p 'test_*.py' -v

evaluate:
	$(EVAL_PYTHON) evaluation/evaluate.py $(EVAL_ARGS)

evaluate-validation:
	$(EVAL_PYTHON) evaluation/evaluate.py --qwen-only --queries evaluation/queries.validation.json --output evaluation/results/qwen-validation.json

evaluate-test:
	$(EVAL_PYTHON) evaluation/evaluate.py --qwen-only --queries evaluation/queries.json --output evaluation/results/qwen-test.json

