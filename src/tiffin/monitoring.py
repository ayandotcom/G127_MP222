"""Two months later: PSI drift, v1 MAE per route_zone, retrain v2, promotion rule.

Run after training.py:  python -m tiffin.monitoring
"""
import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from tiffin.cleaning import load_clean_train
from tiffin.config import file_sha256, load_params, path_of, update_findings
from tiffin.model import feature_columns, make_pipeline
from tiffin.training import log_and_register, setup_mlflow


def psi(expected, actual, bins=10):
    """Population Stability Index with bin edges from the reference (train) quantiles."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def best_v1_setting(params, client):
    """The settings of the run registered as version 1."""
    name = params["mlflow"]["registered_model_name"]
    run = client.get_run(client.get_model_version(name, "1").run_id)
    wanted = run.data.tags["mlflow.runName"]
    return next(s for s in params["training"]["settings"] if s["run_name"] == wanted)


def main():
    params = load_params()
    setup_mlflow(params)
    client = MlflowClient()
    cols, mon = params["columns"], params["monitoring"]
    features, target, group = feature_columns(params), cols["target"], cols["group"]
    name = params["mlflow"]["registered_model_name"]

    train = load_clean_train(params)
    later = pd.read_csv(path_of(params, "later")).sort_values(cols["date"], kind="stable")
    v1 = mlflow.sklearn.load_model(f"models:/{name}/1")

    drift = {c: round(psi(train[c], later[c], mon["psi_bins"]), 4) for c in cols["numeric"]}
    most_drifted = max(drift, key=drift.get)

    errors = (later[target] - v1.predict(later[features])).abs()
    by_group = {g: round(float(e.mean()), 3) for g, e in errors.groupby(later[group])}
    worst = max(by_group, key=by_group.get)

    cut = int(len(later) * mon["first_part"])
    first, check = later.iloc[:cut], later.iloc[cut:]
    v2_data = pd.concat([train, first], ignore_index=True)
    v2 = make_pipeline(best_v1_setting(params, client), params)
    v2.fit(v2_data[features], v2_data[target])

    mae_v1 = mean_absolute_error(check[target], v1.predict(check[features]))
    mae_v2 = mean_absolute_error(check[target], v2.predict(check[features]))
    decision = "promote" if mae_v2 <= (1 - mon["min_mae_drop"]) * mae_v1 else "keep"

    with mlflow.start_run(run_name="v2_retrain_train_plus_later70"):
        mlflow.log_params({"data_sha256": file_sha256(path_of(params, "train")),
                           "model_version": "v2", "train_rows": len(v2_data),
                           "later_rows_used": cut, "decision": decision})
        mlflow.log_metrics({"mae_v1_check": mae_v1, "mae_v2_check": mae_v2,
                            **{f"psi_{c}": v for c, v in drift.items()},
                            **{f"mae_v1_later_{g.replace(' ', '_')}": v
                               for g, v in by_group.items()}})
        mlflow.set_tag("stage", "v2-retrain")
        version = log_and_register(v2, params, v2_data[features].head(3))

    champion = version if decision == "promote" else "1"
    client.set_registered_model_alias(name, "champion", champion)
    joblib.dump(mlflow.sklearn.load_model(f"models:/{name}@champion"), path_of(params, "model"))

    print("PSI:", drift, "-> most drifted:", most_drifted)
    print("v1 MAE by", group, by_group, "-> worst:", worst)
    print(f"check MAE v1={mae_v1:.3f} v2={mae_v2:.3f} drop={1 - mae_v2 / mae_v1:.1%} -> {decision}")
    print(f"@champion = version {champion}")

    update_findings(params, "tracking", {"champion_version": int(champion)})
    update_findings(params, "monitoring", {
        "psi": drift, "most_drifted_feature": most_drifted,
        "mae_by_group": by_group, "worst_served_group": worst,
        "mae_v1_on_check": round(mae_v1, 3), "mae_v2_on_check": round(mae_v2, 3),
        "decision": decision,
    })


if __name__ == "__main__":
    main()
