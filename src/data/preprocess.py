from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class FeatureSchema:
    numeric_features: List[str]
    categorical_features: List[str]


def infer_feature_schema(df: pd.DataFrame) -> FeatureSchema:
    numeric_features = [column for column in df.columns if pd.api.types.is_numeric_dtype(df[column])]
    categorical_features = [column for column in df.columns if column not in numeric_features]
    return FeatureSchema(numeric_features=numeric_features, categorical_features=categorical_features)


def build_preprocessor(schema: FeatureSchema) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, schema.numeric_features),
            ("categorical", categorical_pipeline, schema.categorical_features),
        ]
    )
    return preprocessor


def build_feature_statistics(df: pd.DataFrame, numeric_columns: List[str]) -> Dict[str, Dict[str, float]]:
    stats = {}
    for column in numeric_columns:
        stats[column] = {
            "mean": float(df[column].mean()),
            "std": float(df[column].std() if df[column].std() != 0 else 1.0),
        }
    return stats
