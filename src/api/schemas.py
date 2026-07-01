from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class PredictRequest(BaseModel):
    features: List[List[float]] = Field(
        ...,
        description="2D array of input features [[f1, f2, ...], ...]",
        example=[[0.1, 0.5, 1.2, -0.3, 0.8,
                  0.2, 1.1, -0.5, 0.4, 0.9,
                  0.3, 0.7, -0.1, 0.6, 1.0,
                  0.5, -0.2, 0.8, 0.1, 0.4]]
    )

class PredictResponse(BaseModel):
    predictions:  List[int]
    probabilities: Optional[List[List[float]]] = None
    model_used:   str
    metric_score: float

class TrainRequest(BaseModel):
    task:             str   = Field("classification", description="'classification' or 'regression'")
    metric:           str   = Field("roc_auc",        description="Evaluation metric")
    n_trials:         int   = Field(20,               description="Optuna trials per model")
    cv_folds:         int   = Field(3,                description="Cross-validation folds")
    models_to_search: List[str] = Field(
        ["xgboost", "lightgbm", "catboost"],
        description="Models to include in search"
    )

class TrainResponse(BaseModel):
    status:          str
    best_model:      str
    best_score:      float
    metric:          str
    leaderboard:     List[Dict[str, Any]]
    training_time_s: float

class HealthResponse(BaseModel):
    status:      str
    model_ready: bool
    best_model:  Optional[str] = None
    metric:      Optional[str] = None
    best_score:  Optional[float] = None

class LeaderboardResponse(BaseModel):
    leaderboard: List[Dict[str, Any]]
    best_model:  str
    metric:      str