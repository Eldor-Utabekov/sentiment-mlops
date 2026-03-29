
# 🎬 Sentiment-MLOps: End-to-End Production Pipeline

An industry-standard sentiment analysis system designed for scalability and reproducibility. This project moves beyond experimental notebooks into a modular, script-based architecture featuring automated training, experiment tracking with **MLflow**, and real-time inference via **FastAPI**.

## 📌 Executive Summary

* **The Problem:** Classify movie reviews with high precision for downstream business analytics.
* **The Solution:** A vectorized NLP pipeline using a high-performance **LinearSVC** baseline.
* **Key Results:** Achieved **97.6% Accuracy** on a strict hold-out set, outperforming DistilBERT by ~7% while being **443x faster** in inference.

---

## 📂 Architecture & Project Structure

The repository follows a "Package-Script" hybrid structure to ensure code reusability and clean deployment.



```text
sentiment-mlops/
├── sentiment_engine/   # Core Package: Data cleaning & pipeline logic
├── data/               # Versioned local data storage (dataset.csv)
├── models/             # Production-ready serialized models (.pkl)
├── experiments/        # Research scripts (BERT benchmarks)
├── mlruns/             # MLflow experiment tracking database
├── train.py            # Automated training & GridSearch script
├── predict.py          # Offline evaluation & metrics reporting
├── serve.py            # FastAPI REST production server
└── Makefile            # Developer automation (install, train, serve)
```

---

## 🚀 Deployment & Usage

### 1. Installation
```bash
make install
```

### 2. Automated Pipeline (The MLOps Loop)
This project utilizes a **Makefile** to standardize the developer workflow:
* **Train & Log:** `make train` (Runs GridSearch, logs to MLflow, saves best model).
* **Evaluate:** `make predict` (Generates classification report on 500 fresh samples).
* **Clean:** `make clean` (Wipes caches and temporary logs).

### 3. Production API
Launch the inference engine:
```bash
make serve
```
Access the **Swagger UI** at `http://127.0.0.1:8000/docs` to test real-time predictions.

---

## 🧠 Engineering Decisions (The "Lead DS" Perspective)

### ⚖️ Model Selection: The LinearSVC Advantage
While Deep Learning is often the default, our `experiments/benchmark.py` provided a data-driven justification for a "Lean ML" approach:

| Metric | **LinearSVC (Production)** | **DistilBERT (Research)** |
| :--- | :--- | :--- |
| **Accuracy** | **97.60%** | 90.80% |
| **Total Time (500 reviews)** | **0.169s** | 74.925s |
| **Inference Latency** | **0.34ms** | 149.85ms |

**Decision:** LinearSVC was selected for production because it offers **superior accuracy** on this domain with **sub-millisecond latency**. This significantly reduces cloud compute costs compared to running Transformer-based models.

### 🛠️ Key Pipeline Features
* **On-the-Fly Lemmatization:** Integrated NLTK lemmatization directly into the Scikit-Learn pipeline. This ensures **Training-Serving Mapping**—the pre-processing used during training is identical to the logic used in the live API.
* **True Holdout Validation:** To prevent data leakage, the training script is strictly capped at the first 5,000 rows, while evaluation is performed on the final 500 rows.
* **Experiment Tracking:** MLflow logs every hyperparameter (`C`, `ngram_range`) and metric, ensuring every model version is traceable and reproducible.

---

## 🔮 Future Roadmap
1.  **Containerization:** Wrap the service in **Docker** for cloud-agnostic deployment.
2.  **CI/CD Integration:** Automate the testing and model promotion process using GitHub Actions.
3.  **Data Drift Monitoring:** Implement checks to alert when the incoming movie review distribution shifts over time.

---

**Developed by:** Eldor Utabekov 
**Let's Connect:** https://www.linkedin.com/in/eldor-utabekov-19a391323/
