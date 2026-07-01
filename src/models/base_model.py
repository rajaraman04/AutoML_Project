from abc import ABC, abstractmethod
import numpy as np

class BaseModel(ABC):
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.is_fitted = False

    @abstractmethod
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        pass

    @abstractmethod
    def predict(self, X):
        pass

    @abstractmethod
    def predict_proba(self, X):
        pass

    @abstractmethod
    def get_default_params(self) -> dict:
        pass

    @abstractmethod
    def get_param_space(self) -> dict:
        """Returns Optuna hyperparameter search space"""
        pass

    def get_feature_importance(self):
        raise NotImplementedError(f"{self.name} does not support feature importance")

    def __repr__(self):
        return f"{self.name}(fitted={self.is_fitted})"