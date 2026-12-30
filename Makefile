.PHONY: install ui api test lint format samples ingest-samples eval docker

install:
	pip install -e ".[dev]"

ui:
	streamlit run src/rag_chatbot/ui/app.py

api:
	uvicorn rag_chatbot.api.app:app --reload --port 8000

test:
	pytest --cov=rag_chatbot --cov-report=term-missing

lint:
	ruff check . && ruff format --check .

format:
	ruff check --fix . && ruff format .

samples:
	python scripts/make_sample_pdfs.py

ingest-samples:
	rag ingest data/sample/*.pdf

eval:
	rag-eval --dataset data/eval/qa.jsonl

docker:
	docker compose up --build
