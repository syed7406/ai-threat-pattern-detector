from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.frontend.dashboard import app


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
