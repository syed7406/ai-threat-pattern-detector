from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.train import train_and_save_model


if __name__ == "__main__":
    metrics = train_and_save_model()
    print("Model training finished.")
    print(metrics)
