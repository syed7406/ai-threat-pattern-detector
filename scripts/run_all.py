from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def run_step(command: list[str], step_name: str) -> None:
    print(f"\n==> {step_name}")
    env = os.environ.copy()
    existing_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT_DIR) if not existing_path else f"{str(ROOT_DIR)}:{existing_path}"
    result = subprocess.run(command, cwd=ROOT_DIR, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"Step failed: {step_name}")


def main() -> None:
    os.environ.setdefault("DATASET_SOURCE", "synthetic_ids")

    python_exec = sys.executable
    process_env = os.environ.copy()
    existing_path = process_env.get("PYTHONPATH", "")
    process_env["PYTHONPATH"] = str(ROOT_DIR) if not existing_path else f"{str(ROOT_DIR)}:{existing_path}"

    run_step([python_exec, "scripts/validate_dataset.py"], "Validating dataset")
    run_step([python_exec, "scripts/train_model.py"], "Training model")

    print("\n==> Starting backend and dashboard")
    backend_proc = subprocess.Popen([python_exec, "scripts/run_backend.py"], cwd=ROOT_DIR, env=process_env)
    time.sleep(2)
    dashboard_proc = subprocess.Popen([python_exec, "scripts/run_dashboard.py"], cwd=ROOT_DIR, env=process_env)

    print("Backend: http://127.0.0.1:8000")
    print("Dashboard: http://127.0.0.1:8050")
    print("Press Ctrl+C to stop all services.")

    try:
        while True:
            if backend_proc.poll() is not None:
                raise RuntimeError("Backend process stopped unexpectedly")
            if dashboard_proc.poll() is not None:
                raise RuntimeError("Dashboard process stopped unexpectedly")
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping services...")
    finally:
        for process in (dashboard_proc, backend_proc):
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
        for process in (dashboard_proc, backend_proc):
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    main()
