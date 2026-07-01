import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


class DataProcessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.target_encoder = LabelEncoder()
        self.feature_names = []
        self.task = None
        self.n_classes = None

    def load_csv(self, filepath: str) -> pd.DataFrame:
        df = pd.read_csv(filepath)
        print(f"✅ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} cols")
        return df

    def analyze(self, df: pd.DataFrame, target_col: str) -> dict:
        """Auto-analyze dataset and infer task type"""
        y = df[target_col]
        n_unique = y.nunique()

        # Infer task type
        if y.dtype in ["object", "bool"] or n_unique <= 20:
            task = "classification"
        else:
            task = "regression"

        info = {
            "rows":          len(df),
            "cols":          len(df.columns),
            "target":        target_col,
            "task":          task,
            "n_classes":     n_unique if task == "classification" else None,
            "missing_vals":  df.isnull().sum().sum(),
            "numeric_cols":  df.select_dtypes(include=np.number).columns.tolist(),
            "cat_cols":      df.select_dtypes(include="object").columns.tolist(),
            "class_balance": y.value_counts(normalize=True).to_dict() if task == "classification" else None
        }
        print(f"📊 Task inferred: {task} | Classes: {n_unique} | Missing: {info['missing_vals']}")
        return info

    def preprocess(self, df: pd.DataFrame, target_col: str, test_size: float = 0.2):
        """Full preprocessing pipeline for any tabular dataset"""

        # Step 1: Drop rows where target is null
        df = df.dropna(subset=[target_col])

        # Step 2: Separate features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Step 3: Drop ID-like and zero-variance columns generically
        n_rows = len(X)
        for col in X.columns.tolist():

            # Rule 1: High-cardinality TEXT columns (free text / IDs)
            if X[col].dtype == "object" and X[col].nunique() > 50:
                print(f"  ⚠️ Dropping high-cardinality text col: {col}")
                X = X.drop(columns=[col])

            # Rule 2: Numeric columns where unique values = total rows (ID columns)
            elif X[col].dtype in ["int64", "float64"] and X[col].nunique() == n_rows:
                print(f"  ⚠️ Dropping numeric ID col: {col} (all unique values)")
                X = X.drop(columns=[col])

            # Rule 3: Zero variance columns
            elif X[col].nunique() == 1:
                print(f"  ⚠️ Dropping zero-variance col: {col}")
                X = X.drop(columns=[col])

            # Rule 4: More than 70% missing values
            elif X[col].isnull().mean() > 0.7:
                print(f"  ⚠️ Dropping high-missing col: {col} "
                    f"({X[col].isnull().mean():.0%} missing)")
                X = X.drop(columns=[col])
        # Step 4: Fill missing values
        for col in X.columns:
            if X[col].dtype in ["float64", "int64"]:
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(X[col].mode()[0])

        # Step 5: Encode categorical features
        for col in X.select_dtypes(include="object").columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.label_encoders[col] = le

        # Step 6: Encode target if classification
        if y.dtype == "object" or y.dtype == "bool":
            y = self.target_encoder.fit_transform(y.astype(str))
        else:
            y = y.values

        self.feature_names = X.columns.tolist()
        self.n_classes = len(np.unique(y))
        self.task = "classification" if self.n_classes <= 20 else "regression"

        # Step 7: Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X.values, y, test_size=test_size, random_state=42,
            stratify=y if self.task == "classification" else None
        )

        print(f"✅ Preprocessing done!")
        print(f"   Train: {X_train.shape} | Test: {X_test.shape}")
        print(f"   Features: {len(self.feature_names)}")
        return X_train, X_test, y_train, y_test, self.feature_names
    
    def get_feature_meta(self, X_raw: pd.DataFrame) -> list:
        meta = []
        for col in self.feature_names:
            if col not in X_raw.columns:
                continue
            col_data = X_raw[col]

            if col in self.label_encoders:
                # Explicitly encoded categorical
                meta.append({
                    "name":   col,
                    "type":   "categorical",
                    "values": sorted(col_data.dropna().unique().tolist())
                })

            elif col_data.dtype in ["int64", "float64"] and col_data.nunique() <= 15:
                # ← Low-cardinality numeric = ordinal/categorical (Pclass, SibSp etc.)
                meta.append({
                    "name":   col,
                    "type":   "categorical",
                    "values": sorted(col_data.dropna().unique().tolist())
                })

            else:
                # Continuous numerical
                meta.append({
                    "name": col,
                    "type": "numerical",
                    "min":  float(col_data.min()),
                    "max":  float(col_data.max()),
                    "mean": float(col_data.mean())
                })
        return meta
    
    def preprocess_single(self, raw_input: dict) -> np.ndarray:
        """
        Preprocess a single raw input dict for prediction.
        Applies same encoding as training.
        """
        row = {}
        for feat in self.feature_names:
            val = raw_input.get(feat, 0)
            if feat in self.label_encoders:
                le = self.label_encoders[feat]
                # Handle unseen labels gracefully
                if str(val) in le.classes_:
                    val = le.transform([str(val)])[0]
                else:
                    val = 0  # default for unknown category
            row[feat] = val
        return np.array([list(row.values())])