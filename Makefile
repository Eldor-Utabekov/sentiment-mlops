# --- Configuration ---
PYTHON = python
PIP = pip
PACKAGE_NAME = sentiment_engine
MODEL_PATH = models/baseline_model.pkl

# --- Help System ---
.PHONY: help
help:
	@echo "🛠️ Sentiment-MLOps Command Menu:"
	@echo "  make install    : Install dependencies and NLTK data"
	@echo "  make train      : Run GridSearchCV and log to MLflow"
	@echo "  make predict    : Run batch evaluation on hold-out data"
	@echo "  make serve      : Start FastAPI production server"
	@echo "  make benchmark  : Run Head-to-Head (SVC vs BERT) comparison"
	@echo "  make clean      : Wipe caches, logs, and temporary files"

# --- Primary Commands ---

.PHONY: install
install:
	$(PIP) install -r requirements.txt
	$(PYTHON) -m nltk.downloader wordnet omw-1.4

.PHONY: train
train:
	@echo "🚀 Starting Training Pipeline..."
	$(PYTHON) train.py

.PHONY: predict
predict:
	@echo "🔍 Auditing Model Performance..."
	$(PYTHON) predict.py

.PHONY: serve
serve:
	@echo "📡 Launching FastAPI Server..."
	uvicorn serve:app --reload

.PHONY: benchmark
benchmark:
	@echo "📊 Running Research Benchmark..."
	$(PYTHON) experiments/benchmark.py

# --- Maintenance ---

.PHONY: clean
clean:
	@echo "🧹 Cleaning workspace..."
	rm -rf mlruns/
	rm -rf .pytest_cache/
	rm -rf __pycache__
	rm -rf $(PACKAGE_NAME)/__pycache__
	rm -rf experiments/__pycache__
	find . -type d -name "__pycache__" -exec rm -rf {} +
	@echo "✅ Workspace cleared."