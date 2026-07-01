import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from .base_model import BaseModel

class TabularNet(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, dropout_rate):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout_rate)]
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class NeuralNetModel(BaseModel):
    def __init__(self, params: dict = None, task: str = "classification"):
        super().__init__("NeuralNet")
        self.task = task
        self.params = params or self.get_default_params()
        self.scaler = StandardScaler()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_default_params(self) -> dict:
        return {
            "hidden_dims": [128, 64, 32],
            "dropout_rate": 0.3,
            "learning_rate": 1e-3,
            "epochs": 50,
            "batch_size": 64,
        }

    def get_param_space(self) -> dict:
        return {
            "dropout_rate":  ("float",       0.1, 0.5),
            "learning_rate": ("float",       1e-4, 1e-2),
            "epochs":        ("int",         20, 100),
            "batch_size":    ("int",         32, 256),
            "hidden_dims":   ("categorical", [[64, 32],
                                            [128, 64],
                                            [128, 64, 32],
                                            [256, 128, 64]]),
        }

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        # ✅ Fit scaler FIRST before anything else
        X_train = self.scaler.fit_transform(np.array(X_train))

        # Parse hidden_dims — could be string if coming from Optuna categorical
        hidden_dims = self.params.get("hidden_dims", [128, 64, 32])
        if isinstance(hidden_dims, str):
            import ast
            hidden_dims = ast.literal_eval(hidden_dims)

        n_classes  = len(np.unique(y_train))
        output_dim = 1 if (self.task == "regression" or n_classes == 2) else n_classes

        self.model = TabularNet(
            input_dim    = X_train.shape[1],
            hidden_dims  = hidden_dims,
            output_dim   = output_dim,
            dropout_rate = self.params["dropout_rate"]
        ).to(self.device)

        X_t = torch.FloatTensor(X_train).to(self.device)
        y_t = torch.FloatTensor(np.array(y_train)).to(self.device)
        dataset = TensorDataset(X_t, y_t)
        loader  = DataLoader(dataset, batch_size=self.params["batch_size"], shuffle=True)

        criterion = nn.BCEWithLogitsLoss() if (self.task == "classification" and n_classes == 2) else \
                    nn.CrossEntropyLoss()  if self.task == "classification" else nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params["learning_rate"])

        self.model.train()
        for epoch in range(self.params["epochs"]):
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                out  = self.model(X_batch).squeeze()
                loss = criterion(out, y_batch)
                loss.backward()
                optimizer.step()

        self.is_fitted = True
        self.n_classes = n_classes
        return self

    def predict(self, X):
        X = self.scaler.transform(X)
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            out = self.model(X_t).squeeze()
            if self.task == "classification":
                return (torch.sigmoid(out) > 0.5).cpu().numpy().astype(int)
            return out.cpu().numpy()

    def predict_proba(self, X):
        X = self.scaler.transform(X)
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            out = self.model(X_t).squeeze()
            proba = torch.sigmoid(out).cpu().numpy()
            return np.column_stack([1 - proba, proba])