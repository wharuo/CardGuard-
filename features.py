
import pandas as pd
from typing import List
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

class FeaturePipeline:
    def __init__(self, scale_amount: bool=True, numeric_impute_strategy: str="median", drop_leakage: bool=True):
        self.scale_amount = scale_amount
        self.numeric_impute_strategy = numeric_impute_strategy
        self.drop_leakage = drop_leakage
        self.pipeline = None
        self.feature_names_: List[str] = []

    def _build(self, X: pd.DataFrame) -> ColumnTransformer:
        numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
        # Optional: remove potential leakage columns if known
        leakage = set(["Time"]) if self.drop_leakage and "Time" in X.columns else set()
        numeric_cols = [c for c in numeric_cols if c not in leakage]

        amount_steps = []
        if self.scale_amount and "Amount" in X.columns:
            amount_steps = [("scaler", StandardScaler())]

        num_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy=self.numeric_impute_strategy)),
            ("scaler", StandardScaler()),
        ])

        transformers = [("num", num_pipeline, numeric_cols)]
        return ColumnTransformer(transformers=transformers, remainder="drop")

    def fit(self, X: pd.DataFrame):
        self.pipeline = self._build(X)
        self.pipeline.fit(X)
        # After fitting, infer feature names (approximation)
        self.feature_names_ = list(X.select_dtypes(include=["number"]).columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Xt = self.pipeline.transform(X)
        return pd.DataFrame(Xt)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self.fit(X)
        return self.transform(X)
