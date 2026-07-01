import optuna
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from src.models import MODEL_REGISTRY
import warnings
warnings.filterwarnings("ignore")
import logging
logging.getLogger("lightgbm").setLevel(logging.ERROR)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class AutoMLOptimizer:
    def __init__(
        self,
        task: str = "classification",
        metric: str = "auto",
        n_trials: int = 50,
        cv_folds: int = 5,
        timeout: int = 600,
        models_to_search: list = None
    ):
        """
        Args:
            task          : 'classification' or 'regression'
            metric        : evaluation metric ('accuracy', 'f1', 'roc_auc', 'rmse', 'mae', 'r2', 'auto')
            n_trials      : number of Optuna trials per model
            cv_folds      : cross-validation folds
            timeout       : max seconds per model optimization
            models_to_search: list of model names to search (default: all)
        """
        self.task = task
        self.metric = self._resolve_metric(metric)
        self.n_trials = n_trials
        self.cv_folds = cv_folds
        self.timeout = timeout
        self.models_to_search = models_to_search or list(MODEL_REGISTRY.keys())

        self.results = []
        self.best_model = None
        self.best_score = None
        self.best_params = None
        self.best_model_name = None

    def _resolve_metric(self, metric: str) -> str:
        if metric == "auto":
            return "roc_auc" if self.task == "classification" else "r2"
        return metric

    def _get_metric_score(self, y_true, y_pred, y_proba=None) -> float:
        if self.metric == "accuracy":
            return accuracy_score(y_true, y_pred)
        elif self.metric == "f1":
            return f1_score(y_true, y_pred, average="weighted")
        elif self.metric == "roc_auc":
            if y_proba is not None:
                return roc_auc_score(y_true, y_proba[:, 1])
            return roc_auc_score(y_true, y_pred)
        elif self.metric == "rmse":
            return -np.sqrt(mean_squared_error(y_true, y_pred))  # negative for maximization
        elif self.metric == "mae":
            return -mean_absolute_error(y_true, y_pred)
        elif self.metric == "r2":
            return r2_score(y_true, y_pred)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def _build_params_from_trial(self, trial, model_name: str) -> dict:
        """Samples hyperparameters from Optuna trial based on model's param space"""
        ModelClass = MODEL_REGISTRY[model_name]
        temp_model = ModelClass(task=self.task)
        param_space = temp_model.get_param_space()

        params = {}
        for param_name, config in param_space.items():
            p_type = config[0]
            if p_type == "int":
                params[param_name] = trial.suggest_int(param_name, config[1], config[2])
            elif p_type == "float":
                log = config[3] if len(config) > 3 else (config[1] < 0.01)
                params[param_name] = trial.suggest_float(param_name, config[1], config[2], log=log)
            elif p_type == "categorical":
                params[param_name] = trial.suggest_categorical(
                    param_name,
                    [str(v) for v in config[1]]  # ← convert lists to strings for Optuna
                )
        return params

    def _objective(self, trial, X, y, model_name: str) -> float:
        """Optuna objective function for a given model"""
        params = self._build_params_from_trial(trial, model_name)
        ModelClass = MODEL_REGISTRY[model_name]

        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42) \
             if self.task == "classification" \
             else KFold(n_splits=self.cv_folds, shuffle=True, random_state=42)

        scores = []
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_train = pd.DataFrame(X).iloc[train_idx]
            X_val   = pd.DataFrame(X).iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model = ModelClass(params=params, task=self.task)
            model.fit(X_train, y_train, X_val, y_val)

            y_pred = model.predict(X_val)
            y_proba = model.predict_proba(X_val) if self.task == "classification" else None
            score = self._get_metric_score(y_val, y_pred, y_proba)
            scores.append(score)

        return np.mean(scores)

    def optimize_model(self, model_name: str, X, y) -> dict:
        """Run Optuna optimization for a single model"""
        print(f"\n🔍 Optimizing {model_name.upper()} | Trials: {self.n_trials} | Metric: {self.metric}")

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
        )

        study.optimize(
            lambda trial: self._objective(trial, X, y, model_name),
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=True
        )

        result = {
            "model_name":  model_name,
            "best_score":  study.best_value,
            "best_params": study.best_params,
            "n_trials":    len(study.trials),
            "study":       study
        }
        print(f"  ✅ Best {self.metric}: {study.best_value:.4f} | Params: {study.best_params}")
        return result

    def fit(self, X, y):
        """Run full AutoML search across all models"""
        X = np.array(X)
        y = np.array(y)

        print("=" * 60)
        print("🤖  AutoML Optimization Starting")
        print(f"   Task    : {self.task}")
        print(f"   Metric  : {self.metric}")
        print(f"   Models  : {self.models_to_search}")
        print(f"   Trials  : {self.n_trials} per model")
        print(f"   CV Folds: {self.cv_folds}")
        print("=" * 60)

        for model_name in self.models_to_search:
            result = self.optimize_model(model_name, X, y)
            self.results.append(result)

        # Find best overall model
        self.results.sort(key=lambda r: r["best_score"], reverse=True)
        best = self.results[0]
        self.best_model_name = best["model_name"]
        self.best_params     = best["best_params"]
        self.best_score      = best["best_score"]

        # Refit best model on full data
        print(f"\n🏆 Best Model: {self.best_model_name.upper()} | {self.metric}: {self.best_score:.4f}")
        print("🔁 Refitting best model on full dataset...")
        BestModelClass = MODEL_REGISTRY[self.best_model_name]
        self.best_model = BestModelClass(params=self.best_params, task=self.task)
        self.best_model.fit(pd.DataFrame(X), y)
        print("✅ Done! Best model is ready for inference.")
        return self

    def predict(self, X):
        return self.best_model.predict(X)

    def predict_proba(self, X):
        return self.best_model.predict_proba(X)

    def leaderboard(self) -> pd.DataFrame:
        """Returns a sorted leaderboard of all models"""
        rows = []
        for r in self.results:
            rows.append({
                "Model":      r["model_name"].upper(),
                f"{self.metric.upper()} (CV)": round(r["best_score"], 4),
                "Trials":     r["n_trials"],
                "Best Params": str(r["best_params"])
            })
        df = pd.DataFrame(rows).sort_values(f"{self.metric.upper()} (CV)", ascending=False)
        df.index = range(1, len(df) + 1)
        df.index.name = "Rank"
        return df