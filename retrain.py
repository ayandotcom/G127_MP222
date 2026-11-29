"""Rerun the whole pipeline in order: checks -> v1 training -> monitoring and v2 -> holdout.

    python retrain.py

The MLflow history is rebuilt from scratch, so version 1 is always v1 and
version 2 is always v2. Run it after train.csv, later.csv, the code or
params.yaml change (dvc.yaml runs it as the `retrain` stage).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from tiffin import checks, monitoring, predict, training  # noqa: E402

STEPS = [
    ("seven data checks", checks.main),
    ("v1 training", training.main),
    ("drift, per-zone MAE, v2 and promotion rule", monitoring.main),
    ("holdout prediction with @champion", predict.main),
]


def main():
    db = ROOT / "mlflow.db"
    if db.exists():
        print(f"removing old {db.name} so the registry starts again at version 1")
        db.unlink()
    for number, (name, step) in enumerate(STEPS, start=1):
        print(f"\n=== step {number}/{len(STEPS)}: {name} ===")
        step()


if __name__ == "__main__":
    main()
