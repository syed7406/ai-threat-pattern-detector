from __future__ import annotations

from pathlib import Path
from typing import Tuple
import pandas as pd
from sklearn.datasets import fetch_kddcup99
import numpy as np

from src.config import (
    CICIDS_LABEL_COLUMN,
    CICIDS_MAX_ROWS,
    CICIDS_PATH,
    DATASET_SOURCE,
    NSL_KDD_TEST_PATH,
    NSL_KDD_TRAIN_PATH,
    RANDOM_SEED,
    SYNTHETIC_SAMPLES,
)


NSL_KDD_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]


def _decode_bytes(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return value


def _normalize_binary_target(target: pd.Series) -> pd.Series:
    normalized = target.astype(str).str.strip().str.lower()
    benign_labels = {"normal", "normal.", "benign"}
    return (~normalized.isin(benign_labels)).astype(int)


def load_kddcup99_subset(subset: str = "SA", percent10: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
    """Load the KDD Cup 99 dataset from sklearn and return features + binary target.

    Target mapping:
    - 0 => normal traffic
    - 1 => anomaly/attack traffic
    """
    dataset = fetch_kddcup99(subset=subset, percent10=percent10, as_frame=True, shuffle=True, random_state=42)
    features = dataset.data.copy()
    target = dataset.target.copy()

    for column in features.columns:
        if features[column].dtype == object:
            features[column] = features[column].apply(_decode_bytes)

    target = target.apply(_decode_bytes)
    target_binary = _normalize_binary_target(target)

    return features, target_binary


def load_nsl_kdd(train_path: str, test_path: str = "") -> Tuple[pd.DataFrame, pd.Series]:
    if not train_path:
        raise ValueError("NSL_KDD_TRAIN_PATH is required when DATASET_SOURCE=nsl_kdd")

    train_df = pd.read_csv(train_path, names=NSL_KDD_COLUMNS)
    frames = [train_df]

    if test_path:
        test_df = pd.read_csv(test_path, names=NSL_KDD_COLUMNS)
        frames.append(test_df)

    data = pd.concat(frames, ignore_index=True)
    target_binary = _normalize_binary_target(data["label"])
    features = data.drop(columns=["label", "difficulty"], errors="ignore")

    return features, target_binary


def load_cicids(csv_path: str, label_column: str = "Label", max_rows: int = 250000) -> Tuple[pd.DataFrame, pd.Series]:
    if not csv_path:
        raise ValueError("CICIDS_PATH is required when DATASET_SOURCE=cicids2017")

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CICIDS path does not exist: {csv_path}")

    if path.is_dir():
        csv_files = sorted(path.glob("**/*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found under: {csv_path}")

        frames = []
        rows_left = max_rows
        for file_path in csv_files:
            if rows_left <= 0:
                break
            chunk = pd.read_csv(file_path, nrows=rows_left, low_memory=False)
            frames.append(chunk)
            rows_left -= len(chunk)

        data = pd.concat(frames, ignore_index=True)
    else:
        data = pd.read_csv(path, nrows=max_rows, low_memory=False)

    normalized_columns = {column: column.strip() for column in data.columns}
    data = data.rename(columns=normalized_columns)
    resolved_label_column = label_column.strip()
    if resolved_label_column not in data.columns:
        fallback = next((col for col in data.columns if col.lower() == "label"), None)
        if fallback is None:
            raise ValueError(f"Label column '{label_column}' was not found in CICIDS data")
        resolved_label_column = fallback

    target_binary = _normalize_binary_target(data[resolved_label_column])
    features = data.drop(columns=[resolved_label_column], errors="ignore")
    features = features.replace([float("inf"), float("-inf")], pd.NA)

    return features, target_binary


def load_dataset_by_source(source: str = DATASET_SOURCE) -> Tuple[pd.DataFrame, pd.Series]:
    dataset_key = source.strip().lower()

    if dataset_key == "kddcup99":
        try:
            return load_kddcup99_subset(subset="SA", percent10=True)
        except Exception:
            return load_synthetic_ids(samples=SYNTHETIC_SAMPLES)
    if dataset_key == "nsl_kdd":
        try:
            return load_nsl_kdd(train_path=NSL_KDD_TRAIN_PATH, test_path=NSL_KDD_TEST_PATH)
        except Exception:
            return load_synthetic_ids(samples=SYNTHETIC_SAMPLES)
    if dataset_key == "cicids2017":
        try:
            return load_cicids(csv_path=CICIDS_PATH, label_column=CICIDS_LABEL_COLUMN, max_rows=CICIDS_MAX_ROWS)
        except Exception:
            return load_synthetic_ids(samples=SYNTHETIC_SAMPLES)
    if dataset_key == "synthetic_ids":
        return load_synthetic_ids(samples=SYNTHETIC_SAMPLES)

    raise ValueError(
        "Unsupported DATASET_SOURCE. Use one of: kddcup99, nsl_kdd, cicids2017, synthetic_ids"
    )


def load_synthetic_ids(samples: int = 50000) -> Tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(RANDOM_SEED)
    safe_samples = max(int(samples), 5000)

    protocol_choices = np.array(["tcp", "udp", "icmp"], dtype=object)
    service_choices = np.array(["http", "https", "dns", "smtp", "ftp", "ssh"], dtype=object)
    flag_choices = np.array(["SF", "S0", "REJ", "RSTO"], dtype=object)

    attack_prob = rng.uniform(0, 1, safe_samples)
    is_attack = (attack_prob > 0.78).astype(int)

    duration = np.where(is_attack == 1, rng.gamma(2.8, 1.7, safe_samples), rng.gamma(1.3, 0.9, safe_samples))
    src_bytes = np.where(is_attack == 1, rng.lognormal(8.8, 1.1, safe_samples), rng.lognormal(6.6, 0.8, safe_samples))
    dst_bytes = np.where(is_attack == 1, rng.lognormal(8.2, 1.2, safe_samples), rng.lognormal(6.2, 0.9, safe_samples))
    count = np.where(is_attack == 1, rng.integers(50, 600, safe_samples), rng.integers(1, 90, safe_samples))
    srv_count = np.where(is_attack == 1, rng.integers(40, 550, safe_samples), rng.integers(1, 80, safe_samples))
    serror_rate = np.where(is_attack == 1, rng.uniform(0.5, 1.0, safe_samples), rng.uniform(0.0, 0.3, safe_samples))
    rerror_rate = np.where(is_attack == 1, rng.uniform(0.3, 1.0, safe_samples), rng.uniform(0.0, 0.2, safe_samples))

    protocol_type = rng.choice(protocol_choices, size=safe_samples, p=[0.72, 0.22, 0.06])
    service = rng.choice(service_choices, size=safe_samples, p=[0.38, 0.24, 0.13, 0.08, 0.08, 0.09])
    flag = rng.choice(flag_choices, size=safe_samples, p=[0.76, 0.11, 0.08, 0.05])

    attack_rows = is_attack == 1
    protocol_type[attack_rows] = rng.choice(np.array(["tcp", "udp"], dtype=object), size=int(attack_rows.sum()), p=[0.82, 0.18])
    flag[attack_rows] = rng.choice(np.array(["S0", "REJ", "RSTO", "SF"], dtype=object), size=int(attack_rows.sum()), p=[0.42, 0.28, 0.18, 0.12])

    features = pd.DataFrame(
        {
            "duration": duration,
            "protocol_type": protocol_type,
            "service": service,
            "flag": flag,
            "src_bytes": src_bytes,
            "dst_bytes": dst_bytes,
            "count": count,
            "srv_count": srv_count,
            "serror_rate": serror_rate,
            "rerror_rate": rerror_rate,
        }
    )

    target = pd.Series(is_attack, name="target")
    return features, target
