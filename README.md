# 🤖 AutoML & Hyperparameter Optimization Platform

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-4.8.0-6C63FF?style=for-the-badge)
![MLflow](https://img.shields.io/badge/MLflow-3.11-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Latest-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Latest-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

**An end-to-end Automated Machine Learning system that automatically selects the best model
and hyperparameters for any tabular dataset — with experiment tracking, REST API serving,
and an interactive dashboard.**


</div>

---

## ✨ What Makes This Unique

Most ML projects train one model on one dataset. This platform:

- 🔍 **Automatically searches** across 4 model families simultaneously
- 🧠 **Uses Bayesian Optimization** — not random search, not grid search
- 📦 **Works on any CSV** — no dataset-specific code anywhere
- 🔄 **Tracks every experiment** — full reproducibility guaranteed
- 🚀 **Serves predictions** via production-grade REST API
- 🎨 **Builds its own UI** dynamically based on your dataset's feature types

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     ANY TABULAR DATASET                      │
│              CSV Upload  ──or──  Demo Dataset                │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                     DATA PROCESSOR                           │
│  ✦ Drop ID cols (nunique == n_rows)                         │
│  ✦ Drop zero-variance cols                                  │
│  ✦ Fill missing (median / mode)                             │
│  ✦ Label-encode categoricals                                │
│  ✦ Stratified train / test split                            │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   AUTOML OPTIMIZER                           │
│                                                             │
│   ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│   │ XGBoost  │  │ LightGBM │  │ CatBoost │  │ NeuralNet│  │
│   │ 7 params │  │ 8 params │  │ 4 params │  │ 5 params │  │
│   └──────────┘  └──────────┘  └──────────┘  └──────────┘  │
│                                                             │
│   Optuna TPE Sampler · MedianPruner · K-Fold CV            │
└──────────────────────────┬──────────────────────────────────┘
                           │  Best model refit on full data
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   MLFLOW TRACKER                             │
│  ✦ SQLite backend      ✦ Params + Metrics                   │
│  ✦ Optimization charts ✦ ROC curves                         │
│  ✦ Confusion matrices  ✦ Feature importance                 │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   FASTAPI BACKEND                            │
│  /health  ·  /train-csv  ·  /predict-raw  ·  /model-schema  │
│  Uvicorn ASGI  ·  Pydantic validation  ·  Auto Swagger UI   │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                 STREAMLIT DASHBOARD                          │
│  🏠 Home  🎯 Train  📊 Leaderboard  🔮 Predict  📈 Analytics │
│  Dynamic inputs: dropdowns for categoricals, sliders for    │
│  numerical — auto-built from your dataset's feature types   │
└─────────────────────────────────────────────────────────────┘
```

---

## 📊 Benchmark Results

| Dataset | Task | Best Model | Score | Metric |
|---|---|---|---|---|
| Synthetic (1000 samples) | Classification | CatBoost | **0.973** | ROC-AUC |
| Titanic (891 samples) | Classification | LightGBM | **0.830** | Accuracy |

> Titanic result achieved with **zero manual feature engineering** — fully automated preprocessing.
> Competitive with typical Kaggle leaderboard scores in the 77–85% range.

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| ML Models | XGBoost · LightGBM · CatBoost · PyTorch | Model family coverage |
| Optimization | Optuna (TPE Sampler + MedianPruner) | Bayesian hyperparameter search |
| Tracking | MLflow (SQLite backend) | Experiment reproducibility |
| API | FastAPI + Uvicorn | Production REST serving |
| Dashboard | Streamlit + Plotly | Interactive visualization |
| Validation | Pydantic | Request schema enforcement |

---

## 🚀 Quick Start

### 1 — Clone & Setup Environment

```bash
git clone https://github.com/YOUR_USERNAME/automl-platform.git
cd automl-platform

conda create -n automl-platform python=3.10 -y
conda activate automl-platform

pip install -r requirements.txt
```

### 2 — Launch All Services

Open **three terminals** and run one command in each:

```bash
# Terminal 1 — FastAPI backend
uvicorn src.api.app:app --reload --port 8000

# Terminal 2 — Streamlit dashboard
streamlit run src/dashboard/app.py

# Terminal 3 — MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### 3 — Open in Browser

| Service | URL | Description |
|---|---|---|
| 🎨 Dashboard | http://localhost:8501 | Main interactive UI |
| 📖 API Docs | http://localhost:8000/docs | Swagger UI |
| 📊 MLflow | http://localhost:5000 | Experiment tracking |

---

## 🧪 Two Ways to Use

### Option A — Upload Your Own CSV
1. Go to **🎯 Train** page
2. Select **"📁 Upload CSV"**
3. Upload any tabular CSV
4. Select your target column
5. Click **Launch AutoML Training**

The system auto-detects task type (classification/regression), handles missing values, encodes categoricals, and finds the best model — automatically.

### Option B — Demo Dataset (No Upload Needed)
1. Go to **🎯 Train** page
2. Select **"🧪 Use Demo Dataset"**
3. Click **Launch AutoML Training**

Uses sklearn's `make_classification` with 1000 samples and 20 features.

---

## 📁 Project Structure

```
automl-platform/
│
├── src/
│   ├── models/               # Model wrappers with unified interface
│   │   ├── base_model.py     # Abstract base class (ABC pattern)
│   │   ├── xgboost_model.py
│   │   ├── lightgbm_model.py
│   │   ├── catboost_model.py
│   │   └── neural_net_model.py
│   │
│   ├── optimization/         # Bayesian optimization engine
│   │   └── optimizer.py      # Optuna TPE + MedianPruner + K-fold CV
│   │
│   ├── tracking/             # Experiment tracking
│   │   └── mlflow_tracker.py # SQLite backend + artifact logging
│   │
│   ├── api/                  # REST API
│   │   ├── app.py            # FastAPI routes + lifespan
│   │   └── schemas.py        # Pydantic request/response models
│   │
│   ├── dashboard/            # Interactive UI
│   │   └── app.py            # 5-page Streamlit dashboard
│   │
│   └── utils/                # Data utilities
│       └── data_processor.py # Generic tabular preprocessing pipeline
│
├── data/
│   ├── raw/                  # Original uploaded datasets
│   └── processed/            # Cleaned datasets
│
├── mlruns/                   # MLflow artifact store
├── mlflow.db                 # SQLite experiment database
├── requirements.txt
└── README.md
```

---

## 📖 API Reference

### Health Check
```http
GET /health
```
```json
{
  "status": "healthy",
  "model_ready": true,
  "best_model": "catboost",
  "metric": "roc_auc",
  "best_score": 0.973
}
```

### Train on CSV
```http
POST /train-csv
Content-Type: multipart/form-data

file=@your_dataset.csv
target_col=Survived
task=auto
metric=auto
n_trials=20
cv_folds=3
models_to_search=xgboost,lightgbm,catboost
```

### Predict (Raw Values)
```http
POST /predict-raw
Content-Type: application/json

[
  {
    "Pclass": 1,
    "Sex": "female",
    "Age": 29.7,
    "Fare": 32.2,
    "Embarked": "C"
  }
]
```
```json
{
  "predictions": [1],
  "probabilities": [[0.03, 0.97]],
  "model_used": "catboost",
  "metric_score": 0.973
}
```

### Model Schema (for UI generation)
```http
GET /model-schema
```
```json
{
  "feature_names": ["Pclass", "Sex", "Age", "Fare", "Embarked"],
  "n_features": 5,
  "task": "classification",
  "feature_meta": [
    {"name": "Pclass", "type": "categorical", "values": [1, 2, 3]},
    {"name": "Sex",    "type": "categorical", "values": ["female", "male"]},
    {"name": "Age",    "type": "numerical",   "min": 0.42, "max": 80.0, "mean": 29.7}
  ]
}
```

---

## 🔬 Key Design Decisions

**Why Bayesian Optimization?**
Grid search is O(n^k) — exponential in parameter count. Bayesian optimization with Optuna's TPE sampler builds a probabilistic model of the search space after each trial, converging to optimal parameters in far fewer evaluations.

**Why a unified BaseModel abstraction?**
XGBoost, LightGBM, CatBoost, and PyTorch all have completely different APIs. The `BaseModel` ABC enforces a consistent interface so the optimizer can treat all models identically — an implementation of the Open/Closed Principle.

**Why generic preprocessing rules?**
Zero dataset-specific logic. Every decision is driven by data statistics:
- `nunique() == n_rows` → ID column → drop
- `nunique() <= 15` (numeric) → ordinal → dropdown
- `nunique() == 1` → constant → drop
- `isnull() > 70%` → too sparse → drop

**Why FastAPI over Flask?**
ASGI-based async serving, automatic Pydantic validation, and auto-generated Swagger docs — all critical for a production API that multiple clients consume.

---

## 💡 Concepts Demonstrated

- `Bayesian Optimization` — TPE Sampler, surrogate model, exploration vs exploitation
- `MLOps` — Experiment tracking, artifact logging, model reproducibility
- `Design Patterns` — Abstract Factory (BaseModel), Open/Closed Principle
- `REST API Design` — Schema validation, separation of concerns, async serving
- `Data-driven UI` — Interface auto-generated from dataset feature metadata
- `Production ML` — Early stopping, model calibration, uncertainty estimation

---

## 📜 License

© 2026 Rajaraman. All rights reserved.

---

<div align="center">
</div>