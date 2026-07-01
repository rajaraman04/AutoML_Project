import time
import numpy as np
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from src.api.schemas import (
    PredictRequest, PredictResponse,
    TrainRequest, TrainResponse,
    HealthResponse, LeaderboardResponse
)
from src.optimization import AutoMLOptimizer
from src.tracking import MLflowTracker
import tempfile
import os
from src.utils import DataProcessor
# ── Global state ────────────────────────────────────────────────
automl_state = {
    "optimizer":     None,
    "tracker":       None,
    "is_ready":      False,
    "metric":        None,
    "feature_names": None,
    "n_features":    None,
    "task":          None,
    "processor":     None,   # ← add this
    "feature_meta":  None,   # ← add this (stores col types + valid values)
}

# ── App lifecycle ────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load a default trained model on startup for demo purposes"""
    print("🚀 Starting AutoML Platform API...")
    print("📦 Training default demo model...")
    try:
        X, y = make_classification(n_samples=800, n_features=20,
                                   n_informative=15, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        optimizer = AutoMLOptimizer(
            task="classification",
            metric="roc_auc",
            n_trials=10,
            cv_folds=3,
            models_to_search=["xgboost", "lightgbm"]
        )
        optimizer.fit(X_train, y_train)

        tracker = MLflowTracker(experiment_name="AutoML-API")
        for result in optimizer.results:
            tracker.log_optimization(result, metric="roc_auc")
        tracker.log_best_model(optimizer, X_test, y_test,
                               task="classification", metric="roc_auc")

        automl_state["optimizer"]     = optimizer
        automl_state["tracker"]       = tracker
        automl_state["is_ready"]      = True
        automl_state["metric"]        = "roc_auc"
        automl_state["feature_names"] = [f"Feature_{i+1}" for i in range(20)]  # ← add
        automl_state["n_features"]    = 20                                       # ← add
        automl_state["task"]          = "classification"                         # ← add
        print(f"✅ Default model ready: {optimizer.best_model_name.upper()} "
              f"| ROC-AUC: {optimizer.best_score:.4f}")
    except Exception as e:
        print(f"⚠️  Demo model failed to load: {e}")
    yield
    print("🛑 Shutting down AutoML API...")


# ── App setup ────────────────────────────────────────────────────
app = FastAPI(
    title="AutoML Platform API",
    description="🤖 Automated Machine Learning with Bayesian Optimization & MLflow Tracking",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ───────────────────────────────────────────────────────

@app.get("/", tags=["General"])
def root():
    return {
        "message": "🤖 AutoML Platform API is running!",
        "docs":    "http://localhost:8000/docs",
        "health":  "http://localhost:8000/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
def health():
    optimizer = automl_state["optimizer"]
    return HealthResponse(
        status      = "healthy",
        model_ready = automl_state["is_ready"],
        best_model  = optimizer.best_model_name if optimizer else None,
        metric      = automl_state["metric"],
        best_score  = round(optimizer.best_score, 4) if optimizer else None,
    )


@app.post("/train", response_model=TrainResponse, tags=["Training"])
def train(request: TrainRequest):
    """
    Train AutoML on a built-in demo dataset.
    In production, you'd accept uploaded CSV data here.
    """
    start = time.time()
    try:
        X, y = make_classification(n_samples=1000, n_features=20,
                                   n_informative=15, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        optimizer = AutoMLOptimizer(
            task             = request.task,
            metric           = request.metric,
            n_trials         = request.n_trials,
            cv_folds         = request.cv_folds,
            models_to_search = request.models_to_search
        )
        optimizer.fit(X_train, y_train)

        tracker = MLflowTracker(experiment_name="AutoML-API")
        for result in optimizer.results:
            tracker.log_optimization(result, metric=request.metric)
        tracker.log_best_model(optimizer, X_test, y_test,
                               task=request.task, metric=request.metric)

        automl_state["optimizer"]     = optimizer
        automl_state["tracker"]       = tracker
        automl_state["is_ready"]      = True
        automl_state["metric"]        = request.metric
        automl_state["feature_names"] = [f"Feature_{i+1}" for i in range(20)]  # ← add
        automl_state["n_features"]    = 20                                       # ← add
        automl_state["task"]          = request.task 
        automl_state["processor"]   = None
        automl_state["feature_meta"] = None                            # ← add

        leaderboard = optimizer.leaderboard().reset_index().to_dict(orient="records")
        elapsed = round(time.time() - start, 2)

        return TrainResponse(
            status          = "success",
            best_model      = optimizer.best_model_name,
            best_score      = round(optimizer.best_score, 4),
            metric          = request.metric,
            leaderboard     = leaderboard,
            training_time_s = elapsed
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train-csv", response_model=TrainResponse, tags=["Training"])
async def train_csv(
    file:             UploadFile = File(..., description="Upload your CSV dataset"),
    target_col:       str        = Form(..., description="Name of the target column"),
    task:             str        = Form("auto",    description="'classification', 'regression', or 'auto'"),
    metric:           str        = Form("auto",    description="Metric or 'auto' to infer"),
    n_trials:         int        = Form(20,        description="Optuna trials per model"),
    cv_folds:         int        = Form(3,         description="Cross-validation folds"),
    models_to_search: str        = Form("xgboost,lightgbm,catboost", description="Comma-separated model names")
):
    """Train AutoML on any uploaded CSV dataset"""
    start = time.time()

    # Save uploaded file to temp location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        # Process data
        processor = DataProcessor()
        df = processor.load_csv(tmp_path)

        # Validate target column exists
        if target_col not in df.columns:
            raise HTTPException(
                status_code=400,
                detail=f"Target column '{target_col}' not found. Available: {list(df.columns)}"
            )

        # Analyze and preprocess
        info = processor.analyze(df, target_col)
        X_train, X_test, y_train, y_test, feature_names = processor.preprocess(df, target_col)

        # Auto-resolve task and metric
        resolved_task   = info["task"] if task == "auto" else task
        resolved_metric = ("roc_auc" if resolved_task == "classification" else "r2") \
                          if metric == "auto" else metric

        # Parse models list
        models = [m.strip() for m in models_to_search.split(",")]

        print(f"\n🚀 Starting AutoML on uploaded CSV")
        print(f"   Dataset : {df.shape}")
        print(f"   Target  : {target_col}")
        print(f"   Task    : {resolved_task}")
        print(f"   Metric  : {resolved_metric}")

        # Run AutoML
        optimizer = AutoMLOptimizer(
            task             = resolved_task,
            metric           = resolved_metric,
            n_trials         = n_trials,
            cv_folds         = cv_folds,
            models_to_search = models
        )
        optimizer.fit(X_train, y_train)

        # Track with MLflow
        tracker = MLflowTracker(experiment_name=f"AutoML-{file.filename}")
        for result in optimizer.results:
            tracker.log_optimization(result, metric=resolved_metric)
        tracker.log_best_model(optimizer, X_test, y_test,
                               task=resolved_task, metric=resolved_metric)

        # Update global state
        automl_state["optimizer"]     = optimizer
        automl_state["tracker"]       = tracker
        automl_state["is_ready"]      = True
        automl_state["metric"]        = resolved_metric
        automl_state["feature_names"] = feature_names   # ← real feature names from processor
        automl_state["n_features"]    = len(feature_names)  # ← add
        automl_state["task"]          = resolved_task        # ← add
        # Store processor for prediction preprocessing
        automl_state["processor"]    = processor
        automl_state["feature_meta"] = processor.get_feature_meta(df.drop(columns=[target_col]))
        leaderboard = optimizer.leaderboard().reset_index().to_dict(orient="records")
        elapsed = round(time.time() - start, 2)

        return TrainResponse(
            status          = "success",
            best_model      = optimizer.best_model_name,
            best_score      = round(optimizer.best_score, 4),
            metric          = resolved_metric,
            leaderboard     = leaderboard,
            training_time_s = elapsed
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)  # Clean up temp file

@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(request: PredictRequest):
    """Send feature vectors, get predictions back"""
    if not automl_state["is_ready"]:
        raise HTTPException(
            status_code=503,
            detail="Model not ready. Call /train first."
        )
    try:
        optimizer = automl_state["optimizer"]
        X = np.array(request.features)

        predictions  = optimizer.predict(X).tolist()
        probabilities = optimizer.predict_proba(X).tolist()

        return PredictResponse(
            predictions   = predictions,
            probabilities = probabilities,
            model_used    = optimizer.best_model_name,
            metric_score  = round(optimizer.best_score, 4)
        )
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/leaderboard", response_model=LeaderboardResponse, tags=["Results"])
def leaderboard():
    """Get the model comparison leaderboard"""
    if not automl_state["is_ready"]:
        raise HTTPException(status_code=503, detail="No model trained yet.")
    optimizer = automl_state["optimizer"]
    return LeaderboardResponse(
        leaderboard = optimizer.leaderboard().reset_index().to_dict(orient="records"),
        best_model  = optimizer.best_model_name,
        metric      = automl_state["metric"]
    )


@app.get("/model-info", tags=["Results"])
def model_info():
    """Get detailed info about the best model"""
    if not automl_state["is_ready"]:
        raise HTTPException(status_code=503, detail="No model trained yet.")
    optimizer = automl_state["optimizer"]
    return {
        "best_model":  optimizer.best_model_name,
        "best_params": optimizer.best_params,
        "best_score":  round(optimizer.best_score, 4),
        "metric":      automl_state["metric"],
        "all_models":  [r["model_name"] for r in optimizer.results]
    }

@app.get("/model-features", tags=["Results"])
def model_features():
    """Returns feature names and count of the currently trained model"""
    if not automl_state["is_ready"]:
        raise HTTPException(status_code=503, detail="No model trained yet.")
    return {
        "feature_names": automl_state["feature_names"],
        "n_features":    automl_state["n_features"],
        "task":          automl_state["task"],
    }

@app.get("/model-schema", tags=["Results"])
def model_schema():
    """Returns feature types, categories, and ranges for the UI"""
    if not automl_state["is_ready"]:
        raise HTTPException(status_code=503, detail="No model trained yet.")
    return {
        "feature_names": automl_state["feature_names"],
        "n_features":    automl_state["n_features"],
        "task":          automl_state["task"],
        "feature_meta":  automl_state["feature_meta"],  # None for synthetic data
    }


@app.post("/predict-raw", tags=["Inference"])
def predict_raw(inputs: list[dict]):
    """
    Accept raw unencoded values (strings + numbers) and predict.
    Example: [{"Sex": "male", "Age": 22, "Pclass": 3, ...}]
    """
    if not automl_state["is_ready"]:
        raise HTTPException(status_code=503, detail="No model trained yet.")

    processor = automl_state["processor"]

    try:
        if processor is None:
            # Synthetic data — inputs are already numerical
            X = np.array([[v for v in row.values()] for row in inputs])
        else:
            # Real dataset — preprocess each row
            X = np.vstack([processor.preprocess_single(row) for row in inputs])

        optimizer    = automl_state["optimizer"]
        predictions  = optimizer.predict(X).tolist()
        probabilities = optimizer.predict_proba(X).tolist() \
                        if automl_state["task"] == "classification" else None

        return {
            "predictions":   predictions,
            "probabilities": probabilities,
            "model_used":    optimizer.best_model_name,
            "metric_score":  round(optimizer.best_score, 4)
        }
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))