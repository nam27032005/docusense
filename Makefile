.PHONY: help infra-up infra-down backend frontend test install fmt

help:
	@echo "DocuSense — common tasks"
	@echo "  make install     install backend + frontend deps"
	@echo "  make infra-up    start qdrant + redis + minio + langfuse"
	@echo "  make infra-down  stop infra"
	@echo "  make backend     run the FastAPI backend (reload)"
	@echo "  make frontend    run the Gradio frontend"
	@echo "  make test        run the backend test suite"

install:
	pip install -r backend/requirements.txt
	pip install -r frontend/requirements.txt

infra-up:
	docker compose up -d

infra-down:
	docker compose down

backend:
	cd backend && uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && python app.py

test:
	cd backend && pytest -q
