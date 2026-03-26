from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DATASET_SOURCE
from src.data.load_dataset import load_dataset_by_source


def main() -> None:
    print(f"Validating dataset source: {DATASET_SOURCE}")
    features, target = load_dataset_by_source(DATASET_SOURCE)

    print(f"Rows: {len(features):,}")
    print(f"Columns: {features.shape[1]}")

    target_counter = Counter(target.tolist())
    normal_count = target_counter.get(0, 0)
    anomaly_count = target_counter.get(1, 0)
    total = max(normal_count + anomaly_count, 1)

    print(f"Normal samples: {normal_count:,} ({(normal_count / total) * 100:.2f}%)")
    print(f"Anomaly samples: {anomaly_count:,} ({(anomaly_count / total) * 100:.2f}%)")

    print("\nFirst 10 feature names:")
    for feature_name in features.columns[:10]:
        print(f"- {feature_name}")

    print("\nDataset validation completed successfully.")


if __name__ == "__main__":
    main()
