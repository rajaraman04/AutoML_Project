from .xgboost_model import XGBoostModel
from .lightgbm_model import LightGBMModel
from .catboost_model import CatBoostModel
from .neural_net_model import NeuralNetModel

MODEL_REGISTRY = {
    "xgboost":   XGBoostModel,
    "lightgbm":  LightGBMModel,
    "catboost":  CatBoostModel,
    "neuralnet": NeuralNetModel,
}