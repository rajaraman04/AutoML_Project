import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from .base_model import BaseModel

class CatBoostModel(BaseModel):
    def __init__(self, params: dict = None, task: str = "classification"):
        super().__init__("CatBoost")
        self.task = task
        self.params = params or self.get_default_params()

    def get_default_params(self) -> dict:
        return {
            "iterations": 300,
            "learning_rate": 0.05,
            "depth": 6,
            "l2_leaf_reg": 3.0,
            "random_seed": 42,
            "verbose": 0
        }

    def get_param_space(self) -> dict:
        return {
            "iterations":    ("int",   100, 1000),
            "learning_rate": ("float", 0.01, 0.3),
            "depth":         ("int",   3, 10),
            "l2_leaf_reg":   ("float", 1.0, 10.0),
        }

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        if self.task == "classification":
            self.model = CatBoostClassifier(**self.params)
        else:
            self.model = CatBoostRegressor(**self.params)

        # ← Only use early stopping when validation set is available
        if X_val is not None:
            self.model.fit(X_train, y_train,
                        eval_set=(X_val, y_val),
                        early_stopping_rounds=50)
        else:
            # Final refit on full data — no early stopping
            self.model.fit(X_train, y_train)

        self.is_fitted = True
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        if self.task == "classification":
            return self.model.predict_proba(X)
        return self.model.predict(X)

    def get_feature_importance(self):
        return self.model.get_feature_importance()