from __future__ import annotations

from pathlib import Path
from typing import Dict

import joblib
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import DATASET_SOURCE, MODEL_PATH, RANDOM_SEED
from src.data.load_dataset import load_dataset_by_source
from src.data.preprocess import build_feature_statistics, build_preprocessor, infer_feature_schema


def train_and_save_model(output_path: Path = MODEL_PATH) -> Dict:
    features, target = load_dataset_by_source(DATASET_SOURCE)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=target,
    )

    schema = infer_feature_schema(x_train)
    preprocessor = build_preprocessor(schema)

    x_train_transformed = preprocessor.fit_transform(x_train)
    x_test_transformed = preprocessor.transform(x_test)

    contamination = max(float(y_train.mean()), 0.01)
    isolation_forest = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    isolation_forest.fit(x_train_transformed)

    random_forest = RandomForestClassifier(
        n_estimators=300,
        max_depth=18,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    random_forest.fit(x_train_transformed, y_train)

    if_predictions = (isolation_forest.predict(x_test_transformed) == -1).astype(int)
    rf_predictions = random_forest.predict(x_test_transformed)
    rf_probabilities = random_forest.predict_proba(x_test_transformed)[:, 1]

    metrics = {
        "isolation_forest": {
            "precision": float(precision_score(y_test, if_predictions, zero_division=0)),
            "recall": float(recall_score(y_test, if_predictions, zero_division=0)),
            "f1": float(f1_score(y_test, if_predictions, zero_division=0)),
            "accuracy": float(accuracy_score(y_test, if_predictions)),
        },
        "random_forest": {
            "precision": float(precision_score(y_test, rf_predictions, zero_division=0)),
            "recall": float(recall_score(y_test, rf_predictions, zero_division=0)),
            "f1": float(f1_score(y_test, rf_predictions, zero_division=0)),
            "accuracy": float(accuracy_score(y_test, rf_predictions)),
            "roc_auc": float(roc_auc_score(y_test, rf_probabilities)),
            "classification_report": classification_report(y_test, rf_predictions, zero_division=0),
        },
    }

    bundle = {
        "preprocessor": preprocessor,
        "isolation_forest": isolation_forest,
        "random_forest": random_forest,
        "dataset_source": DATASET_SOURCE,
        "schema": {
            "numeric_features": schema.numeric_features,
            "categorical_features": schema.categorical_features,
        },
        "feature_stats": build_feature_statistics(x_train, schema.numeric_features),
        "metrics": metrics,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)

    return metrics


if __name__ == "__main__":
    results = train_and_save_model()
    print("Training complete. Model saved at:", MODEL_PATH)
    print("Dataset source:", DATASET_SOURCE)
    print(results)
