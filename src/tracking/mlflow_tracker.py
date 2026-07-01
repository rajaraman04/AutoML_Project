import matplotlib
matplotlib.use('Agg')  # ← Use non-GUI backend, no tkinter needed
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    mean_squared_error, r2_score, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay
)
from src.models import MODEL_REGISTRY


class MLflowTracker:
    def __init__(
        self,
        experiment_name: str = "AutoML-Platform",
        tracking_uri: str = "sqlite:///mlflow.db"   # ← change this line only
    ):
        """
        Args:
            experiment_name : MLflow experiment name
            tracking_uri    : local folder or remote URI to store runs
        """
        self.experiment_name = experiment_name
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        print(f"📁 MLflow Tracking URI : {tracking_uri}")
        print(f"🧪 Experiment Name     : {experiment_name}")

    # ------------------------------------------------------------------
    # Log a single Optuna trial
    # ------------------------------------------------------------------
    def log_trial(self, model_name: str, trial_number: int,
                  params: dict, score: float, metric: str):
        run_name = f"{model_name}_trial_{trial_number}"
        with mlflow.start_run(run_name=run_name, nested=True):
            mlflow.set_tag("model_name",   model_name)
            mlflow.set_tag("trial_number", trial_number)
            mlflow.set_tag("stage",        "optimization")
            mlflow.log_params(params)
            mlflow.log_metric(metric, score)

    # ------------------------------------------------------------------
    # Log full optimization results for one model
    # ------------------------------------------------------------------
    def log_optimization(self, result: dict, metric: str):
        model_name = result["model_name"]
        study      = result["study"]

        run_name = f"{model_name}_optimization_{datetime.now().strftime('%H%M%S')}"
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("model_name", model_name)
            mlflow.set_tag("stage",      "optimization")
            mlflow.set_tag("n_trials",   result["n_trials"])

            # Log best params and score
            mlflow.log_params(result["best_params"])
            mlflow.log_metric(f"best_{metric}", result["best_score"])
            mlflow.log_metric("n_trials", result["n_trials"])

            # Log optimization history chart
            fig = self._plot_optimization_history(study, model_name, metric)
            mlflow.log_figure(fig, f"{model_name}_optimization_history.png")
            plt.close(fig)

            # Log all trial data as artifact
            trials_df = study.trials_dataframe()
            trials_path = f"./mlruns/{model_name}_trials.csv"
            trials_df.to_csv(trials_path, index=False)
            mlflow.log_artifact(trials_path)
            os.remove(trials_path)

            print(f"  📝 Logged {model_name} optimization → MLflow")

    # ------------------------------------------------------------------
    # Log the final best model with full evaluation
    # ------------------------------------------------------------------
    def log_best_model(self, automl, X_test, y_test, task: str, metric: str):
        run_name = f"BEST_{automl.best_model_name.upper()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("model_name", automl.best_model_name)
            mlflow.set_tag("stage",      "final_model")
            mlflow.set_tag("task",       task)

            # Log best params
            mlflow.log_params(automl.best_params)

            # Evaluate on test set
            metrics = self._evaluate(automl, X_test, y_test, task)
            mlflow.log_metrics(metrics)

            # Log leaderboard as artifact
            leaderboard_path = "./mlruns/leaderboard.csv"
            automl.leaderboard().to_csv(leaderboard_path)
            mlflow.log_artifact(leaderboard_path)
            os.remove(leaderboard_path)

            # Log plots
            if task == "classification":
                fig_cm  = self._plot_confusion_matrix(automl, X_test, y_test)
                fig_roc = self._plot_roc_curve(automl, X_test, y_test)
                mlflow.log_figure(fig_cm,  "confusion_matrix.png")
                mlflow.log_figure(fig_roc, "roc_curve.png")
                plt.close(fig_cm)
                plt.close(fig_roc)

            # Log feature importance
            try:
                fig_fi = self._plot_feature_importance(automl.best_model)
                mlflow.log_figure(fig_fi, "feature_importance.png")
                plt.close(fig_fi)
            except Exception:
                pass

            # Log model summary as JSON
            summary = {
                "best_model":  automl.best_model_name,
                "best_params": automl.best_params,
                "cv_score":    automl.best_score,
                "test_metrics": metrics,
                "timestamp":   datetime.now().isoformat()
            }
            summary_path = "./mlruns/model_summary.json"
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
            mlflow.log_artifact(summary_path)
            os.remove(summary_path)

            print(f"\n🏆 Best Model Logged to MLflow!")
            print(f"   Model   : {automl.best_model_name.upper()}")
            print(f"   Metrics : {metrics}")
            return metrics

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------
    def _evaluate(self, automl, X_test, y_test, task: str) -> dict:
        y_pred = automl.predict(X_test)
        metrics = {}

        if task == "classification":
            y_proba = automl.predict_proba(X_test)
            metrics["test_accuracy"] = round(accuracy_score(y_test, y_pred), 4)
            metrics["test_f1"]       = round(f1_score(y_test, y_pred, average="weighted"), 4)
            metrics["test_roc_auc"]  = round(roc_auc_score(y_test, y_proba[:, 1]), 4)
        else:
            metrics["test_rmse"] = round(np.sqrt(mean_squared_error(y_test, y_pred)), 4)
            metrics["test_r2"]   = round(r2_score(y_test, y_pred), 4)

        return metrics

    # ------------------------------------------------------------------
    # Plotting helpers
    # ------------------------------------------------------------------
    def _plot_optimization_history(self, study, model_name: str, metric: str):
        trials = study.trials_dataframe()
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(trials["number"], trials["value"], marker="o", linewidth=1.5,
                color="steelblue", label="Trial Score")
        ax.axhline(study.best_value, color="red", linestyle="--",
                   label=f"Best: {study.best_value:.4f}")
        ax.set_title(f"{model_name.upper()} — Optimization History ({metric})")
        ax.set_xlabel("Trial Number")
        ax.set_ylabel(metric.upper())
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig

    def _plot_confusion_matrix(self, automl, X_test, y_test):
        y_pred = automl.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"Confusion Matrix — {automl.best_model_name.upper()}")
        fig.tight_layout()
        return fig

    def _plot_roc_curve(self, automl, X_test, y_test):
        y_proba = automl.predict_proba(X_test)[:, 1]
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax,
                                         name=automl.best_model_name.upper())
        ax.set_title(f"ROC Curve — {automl.best_model_name.upper()}")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig

    def _plot_feature_importance(self, model):
        importance = model.get_feature_importance()
        indices = np.argsort(importance)[::-1][:20]  # top 20 features
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(range(len(indices)), importance[indices], color="steelblue")
        ax.set_title(f"Feature Importance — {model.name}")
        ax.set_xlabel("Feature Index")
        ax.set_ylabel("Importance Score")
        ax.grid(True, alpha=0.3, axis="y")
        fig.tight_layout()
        return fig