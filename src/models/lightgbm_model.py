import numpy as np
import lightgbm as lgb
from .base_model import BaseModel

class LightGBMModel(BaseModel):
    def __init__(self, params: dict = None, task: str = "classification"):
        super().__init__("LightGBM")
        self.task = task
        self.params = params or self.get_default_params()

    def get_default_params(self) -> dict:
        return {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": -1,
            "num_leaves": 31,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": -1,
            "min_child_samples": 20,
            "verbose": -1
        }

    def get_param_space(self) -> dict:
        return {
            "n_estimators":  ("int",   100, 1000),
            "learning_rate": ("float", 0.01, 0.3),
            "num_leaves":    ("int",   20, 300),
            "max_depth":     ("int",   3, 12),
            "subsample":     ("float", 0.5, 1.0),
            "colsample_bytree": ("float", 0.5, 1.0),
            "reg_alpha":     ("float", 1e-8, 10.0),
            "reg_lambda":    ("float", 1e-8, 10.0),
        }

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        if self.task == "classification":
            n_classes = len(np.unique(y_train))
            objective = "binary" if n_classes == 2 else "multiclass"
            self.model = lgb.LGBMClassifier(objective=objective, **self.params)
        else:
            self.model = lgb.LGBMRegressor(**self.params)

        # ← Only use early stopping when validation set is available
        if X_val is not None:
            callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)]
            eval_set  = [(X_val, y_val)]
            self.model.fit(X_train, y_train, eval_set=eval_set, callbacks=callbacks)
        else:
            # Final refit on full data — no early stopping
            self.model.fit(X_train, y_train,
                        callbacks=[lgb.log_evaluation(period=-1)])

        self.is_fitted = True
        return self
    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        if self.task == "classification":
            return self.model.predict_proba(X)
        return self.model.predict(X)

    def get_feature_importance(self):
        return self.model.feature_importances_