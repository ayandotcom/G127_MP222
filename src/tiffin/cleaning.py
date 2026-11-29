"""Undo the data problems that checks.py found in train.csv."""
import pandas as pd

from tiffin.checks import normalise_text

# Short forms typed by hand, mapped to the clean spellings used in later.csv.
TRANSPORT_ALIASES = {"bic.": "bicycle", "sco.": "scooter", "loc.": "local_train"}


def fix_transport(series):
    folded = normalise_text(series)
    return folded.replace(TRANSPORT_ALIASES)


def clean_train(raw, params):
    cols = params["columns"]
    rules = params["cleaning"]
    df = raw.drop_duplicates().copy()

    df["transport"] = fix_transport(df["transport"])

    unit = rules["unit_fix"]
    wrong_unit = df[cols["group"]] == unit["group_value"]
    df.loc[wrong_unit, unit["column"]] = df.loc[wrong_unit, unit["column"]] / unit["factor"]

    target = cols["target"]
    typo_from = df[target].quantile(0.5) * 4
    typos = df[target] > typo_from
    df.loc[typos, target] = df.loc[typos, target] / rules["target_typo_factor"]

    return df.sort_values(cols["date"], kind="stable").reset_index(drop=True)


def load_clean_train(params):
    from tiffin.config import path_of
    return clean_train(pd.read_csv(path_of(params, "train")), params)
