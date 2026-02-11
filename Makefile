.PHONY: install lint test preprocess train evaluate predict api docker-build docker-up docker-down dvc-init dvc-repro

# ── Setup ────────────────────────────────────────────────────────────────────
install:
	pip install -e .
	pip install -r requirements.txt

# ── Quality ──────────────────────────────────────────────────────────────────
lint:
	ruff check src/ scripts/ tests/ api/
	mypy src/ --ignore-missing-imports

test:
	pytest tests/ -v

# ── Pipeline scripts ─────────────────────────────────────────────────────────
preprocess:
	python scripts/preprocess.py

train:
	python scripts/train.py

evaluate:
	python scripts/evaluate.py

predict:
	python scripts/predict.py

# ── benchmarking scripts ─────────────────────────────────────────────────────────
benchmark:
	python scripts/benchmark.py

# ── API ──────────────────────────────────────────────────────────────────────
api:
	uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# ── MLflow ───────────────────────────────────────────────────────────────────
mlflow-server:
	mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db

# ── PostgreSQL ───────────────────────────────────────────────────────────────
db-init:
	python scripts/init_db.py

db-psql:
	psql postgresql://biometrics:biometrics@localhost:5432/biometrics

# ── Prefect ──────────────────────────────────────────────────────────────────
prefect-server:
	prefect server start

prefect-deploy:
	python orchestrator/deploy.py

prefect-run-ingestion:
	python -c "from orchestrator.flows import data_ingestion_flow; data_ingestion_flow()"

prefect-run-training:
	python -c "from orchestrator.flows import training_flow; training_flow()"

prefect-run-evaluation:
	python -c "from orchestrator.flows import evaluation_drift_flow; evaluation_drift_flow()"

prefect-run-full:
	python -c "from orchestrator.flows import full_pipeline_flow; full_pipeline_flow(force_preprocess=True)"

# ── DVC ──────────────────────────────────────────────────────────────────────
dvc-init:
	bash scripts/setup_dvc.sh

dvc-repro:
	dvc repro

dvc-push:
	dvc push

dvc-pull:
	dvc pull

dvc-metrics:
	dvc metrics show

# ── Docker ───────────────────────────────────────────────────────────────────
docker-build:
	docker build -t biometrics-base -f docker/Dockerfile.base .
	docker build -t biometrics-preprocessing -f docker/Dockerfile.preprocessing .
	docker build -t biometrics-training -f docker/Dockerfile.training .
	docker build -t biometrics-inference -f docker/Dockerfile.inference .
	docker build -t biometrics-evaluation -f docker/Dockerfile.evaluation .

docker-up:
	cd docker && docker-compose up -d

docker-down:
	cd docker && docker-compose down

# ── Clean ────────────────────────────────────────────────────────────────────
clean:
	rm -rf data/processed outputs/ __pycache__ .pytest_cache mlruns/
	find . -type d -name __pycache__ -exec rm -rf {} +
