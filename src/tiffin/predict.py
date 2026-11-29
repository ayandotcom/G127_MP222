"""Predict delivery_min for the holdout file with the @champion model.

Run:  python -m tiffin.predict
"""
import mlflow
import pandas as pd

from tiffin.config import load_params, path_of
from tiffin.model import feature_columns


def main():
    params = load_params()
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    name = params["mlflow"]["registered_model_name"]
    model = mlflow.sklearn.load_model(f"models:/{name}@champion")
    holdout = pd.read_csv(path_of(params, "holdout"))
    out = pd.DataFrame({
        "record_id": holdout[params["columns"]["id"]],
        "prediction": model.predict(holdout[feature_columns(params)]).round(2),
    })
    target = path_of(params, "predictions")
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(target, index=False)
    print(f"wrote {len(out)} predictions to {target}")


if __name__ == "__main__":
    main()
