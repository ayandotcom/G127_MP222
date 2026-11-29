"""Two months later: PSI drift, v1 MAE per route_zone, retrain v2, promotion rule.

Run after training.py:  python -m tiffin.monitoring
"""
import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score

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


def v2_settings(params):
    """The training.settings entries listed under monitoring.v2_candidates."""
    by_name = {s["run_name"]: s for s in params["training"]["settings"]}
    return [by_name[n] for n in params["monitoring"]["v2_candidates"]]


def pick_v2(params, data, sha):
    """Fit every v2 candidate on train + first 70% of later.csv, one MLflow run each.
    The winner is chosen on cross-validation over those rows only, so the last 30%
    stays unseen until the v1 vs v2 comparison."""
    features, target = feature_columns(params), params["columns"]["target"]
    folds = KFold(params["training"]["cv_folds"], shuffle=True,
                  random_state=params["training"]["seed"])
    best = None
    for setting in v2_settings(params):
        with mlflow.start_run(run_name=f"v2_candidate_{setting['run_name']}") as run:
            pipe = make_pipeline(setting, params)
            cv_mae = -cross_val_score(pipe, data[features], data[target], cv=folds,
                                      scoring="neg_mean_absolute_error").mean()
            pipe.fit(data[features], data[target])
            mlflow.log_params({k: v for k, v in setting.items() if k != "run_name"})
            mlflow.log_params({"data_sha256": sha, "model_version": "v2-candidate",
                               "train_rows": len(data)})
            mlflow.log_metric("cv_mae_v2", cv_mae)
            mlflow.set_tag("stage", "v2-candidate")
            print(f"v2 candidate {setting['run_name']:22s} cv_mae={cv_mae:.3f}")
            if best is None or cv_mae < best[0]:
                best = (cv_mae, run.info.run_id, setting, pipe)
    return best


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
    sha = file_sha256(path_of(params, "train"))
    _, v2_run_id, v2_setting, v2 = pick_v2(params, v2_data, sha)

    mae_v1 = mean_absolute_error(check[target], v1.predict(check[features]))
    mae_v2 = mean_absolute_error(check[target], v2.predict(check[features]))
    decision = "promote" if mae_v2 <= (1 - mon["min_mae_drop"]) * mae_v1 else "keep"

    # The winning candidate's run becomes v2: it gets the comparison and is registered.
    with mlflow.start_run(run_id=v2_run_id):
        mlflow.set_tag("stage", "v2-retrain")
        mlflow.log_params({"later_rows_used": cut, "decision": decision})
        mlflow.log_metrics({"mae_v1_check": mae_v1, "mae_v2_check": mae_v2,
                            **{f"psi_{c}": v for c, v in drift.items()},
                            **{f"mae_v1_later_{g.replace(' ', '_')}": v
                               for g, v in by_group.items()}})
        version = log_and_register(v2, params, v2_data[features].head(3))

    champion = version if decision == "promote" else "1"
    client.set_registered_model_alias(name, "champion", champion)
    joblib.dump(mlflow.sklearn.load_model(f"models:/{name}@champion"), path_of(params, "model"))

    print("PSI:", drift, "-> most drifted:", most_drifted)
    print("v1 MAE by", group, by_group, "-> worst:", worst)
    print(f"v2 = {v2_setting['run_name']} (run {v2_run_id})")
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
