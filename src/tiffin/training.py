"""Train v1 on the cleaned train.csv: one MLflow run per setting, register the best.

Run:  python -m tiffin.training
"""
import joblib
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score

from tiffin.cleaning import load_clean_train
from tiffin.config import ROOT, file_sha256, load_params, path_of, update_findings
from tiffin.model import feature_columns, make_pipeline


def setup_mlflow(params):
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])


def log_and_register(pipe, params, sample):
    """Log the fitted pipeline in the active run and register it as a new version."""
    info = mlflow.sklearn.log_model(
        pipe, name="model", input_example=sample,
        registered_model_name=params["mlflow"]["registered_model_name"],
        serialization_format="cloudpickle",
    )
    return info.registered_model_version


def main():
    params = load_params()
    setup_mlflow(params)
    cols = params["columns"]
    features = feature_columns(params)
    sha = file_sha256(path_of(params, "train"))

    train = load_clean_train(params)
    later = pd.read_csv(path_of(params, "later"))
    X, y = train[features], train[cols["target"]]
    folds = KFold(params["training"]["cv_folds"], shuffle=True,
                  random_state=params["training"]["seed"])

    results = []
    for setting in params["training"]["settings"]:
        with mlflow.start_run(run_name=setting["run_name"]) as run:
            pipe = make_pipeline(setting, params)
            cv_mae = -cross_val_score(pipe, X, y, cv=folds,
                                      scoring="neg_mean_absolute_error").mean()
            pipe.fit(X, y)
            later_mae = mean_absolute_error(later[cols["target"]], pipe.predict(later[features]))
            mlflow.log_params({k: v for k, v in setting.items() if k != "run_name"})
            mlflow.log_params({"data_sha256": sha, "model_version": "v1",
                               "train_rows": len(train)})
            mlflow.log_metrics({"cv_mae": cv_mae, "mae_later": later_mae})
            mlflow.set_tag("stage", "v1-candidate")
            print(f"{setting['run_name']:22s} cv_mae={cv_mae:.3f} mae_later={later_mae:.3f}")
            results.append((cv_mae, run.info.run_id, setting, pipe))

    # Pick on cross-validation only: later.csv is the future and stays out of the choice.
    cv_mae, run_id, setting, pipe = min(results, key=lambda r: r[0])
    print(f"best: {setting['run_name']} (run {run_id})")
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("stage", "v1-best")
        version = log_and_register(pipe, params, X.head(3))

    name = params["mlflow"]["registered_model_name"]
    MlflowClient().set_registered_model_alias(name, "champion", version)
    out = path_of(params, "model")
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out)

    update_findings(params, "tracking", {
        "experiment_name": params["mlflow"]["experiment_name"],
        "best_run_id": run_id,
        "registered_model_name": name,
        "champion_version": int(version),
    })
    print(f"registered {name} version {version} as @champion; saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
