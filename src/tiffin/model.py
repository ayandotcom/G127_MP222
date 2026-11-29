"""Build a scikit-learn pipeline from one entry of params.yaml training.settings."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_regressor(setting, seed):
    kind = setting["kind"]
    if kind == "ridge":
        return Ridge(alpha=setting["alpha"])
    if kind == "forest":
        return RandomForestRegressor(n_estimators=setting["n_estimators"],
                                     max_depth=setting["max_depth"],
                                     random_state=seed, n_jobs=-1)
    if kind == "boosting":
        return GradientBoostingRegressor(n_estimators=setting["n_estimators"],
                                         learning_rate=setting["learning_rate"],
                                         max_depth=setting["max_depth"],
                                         random_state=seed)
    raise ValueError(f"unknown model kind: {kind}")


def make_pipeline(setting, params):
    cols = params["columns"]
    prep = ColumnTransformer([
        ("num", StandardScaler(), cols["numeric"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cols["categorical"]),
    ])
    return Pipeline([("prep", prep),
                     ("reg", make_regressor(setting, params["training"]["seed"]))])


def feature_columns(params):
    return params["columns"]["numeric"] + params["columns"]["categorical"]
