from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT_DIR / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)
MODEL_PATH = Path(os.getenv("MODEL_PATH", ARTIFACT_DIR / "model_bundle.joblib"))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
RANDOM_SEED = 42
DATASET_SOURCE = os.getenv("DATASET_SOURCE", "synthetic_ids").strip().lower()

NSL_KDD_TRAIN_PATH = os.getenv("NSL_KDD_TRAIN_PATH", "").strip()
NSL_KDD_TEST_PATH = os.getenv("NSL_KDD_TEST_PATH", "").strip()

CICIDS_PATH = os.getenv("CICIDS_PATH", "").strip()
CICIDS_LABEL_COLUMN = os.getenv("CICIDS_LABEL_COLUMN", "Label").strip()
CICIDS_MAX_ROWS = int(os.getenv("CICIDS_MAX_ROWS", "250000"))

SYNTHETIC_SAMPLES = int(os.getenv("SYNTHETIC_SAMPLES", "50000"))
LIVE_CAPTURE_SECONDS = float(os.getenv("LIVE_CAPTURE_SECONDS", "2.0"))
