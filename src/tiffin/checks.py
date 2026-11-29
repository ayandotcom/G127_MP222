"""Look for each of the handbook's seven data problems in train.csv (as given).

Run:  python -m tiffin.checks
Prints what it finds and writes the data_issues part of reports/findings.yaml.
"""
import numpy as np
import pandas as pd

from tiffin.config import load_params, path_of, update_findings

SENTINELS = [-1, -9, -99, -999, -9999, 99, 999, 9999]
UNIT_FACTORS = [10, 12, 60, 100, 1000]


def find_leak(train, holdout, target):
    """A feature missing from the holdout file that nearly equals the target."""
    missing = [c for c in train.columns if c not in holdout.columns and c != target]
    for col in missing:
        if pd.api.types.is_numeric_dtype(train[col]) and abs(train[col].corr(train[target])) > 0.95:
            return {"present": True, "column": col}
    return {"present": False, "column": None}


def find_unit_mixup(train, numeric, group):
    """One group whose median is a whole unit factor away from the other groups."""
    for col in numeric:
        medians = train.groupby(group)[col].median()
        for value, med in medians.items():
            rest = medians.drop(value).median()
            if rest <= 0:
                continue
            ratio = med / rest
            if ratio < 5:          # ordinary spread between groups, not another unit
                continue
            # Medians are noisy, so allow up to 2x off; the reported factor is the exact one.
            factor = min(UNIT_FACTORS, key=lambda f: abs(np.log(ratio / f)))
            if abs(np.log(ratio / factor)) < np.log(2):
                return {"present": True, "column": col, "group_value": value, "factor": factor}
    return {"present": False, "column": None, "group_value": None, "factor": None}


def find_sentinel(train, numeric):
    """A special code typed many times instead of a blank."""
    for col in numeric:
        for code in SENTINELS:
            count = int((train[col] == code).sum())
            if count >= 5:
                return {"present": True, "column": col, "value": code, "count": count}
    return {"present": False, "column": None, "value": None, "count": None}


def find_duplicates(train):
    count = int(train.duplicated().sum())
    return {"present": count > 0, "count": count if count else None}


def find_stuck(train, numeric, date_col, min_days=7):
    """The longest run of one repeated value, by date, if it covers many days."""
    ordered = train.sort_values(date_col, kind="stable")
    best = None
    for col in numeric:
        run_id = (ordered[col] != ordered[col].shift()).cumsum()
        runs = ordered.groupby(run_id).agg(start=(date_col, "first"), end=(date_col, "last"))
        days = (pd.to_datetime(runs["end"]) - pd.to_datetime(runs["start"])).dt.days + 1
        longest = days.idxmax()
        if best is None or days[longest] > best[0]:
            best = (days[longest], col, runs.loc[longest, "start"], runs.loc[longest, "end"])
    if best and best[0] >= min_days:
        return {"present": True, "column": best[1], "start_date": best[2], "end_date": best[3]}
    return {"present": False, "column": None, "start_date": None, "end_date": None}


def find_target_typos(train, target):
    """Values above the biggest gap in the sorted target, if that gap is huge."""
    values = np.sort(train[target].to_numpy())
    gaps = np.diff(values)
    cut = int(np.argmax(gaps))
    if values[cut + 1] > 3 * values[cut]:
        return {"present": True, "count": int((train[target] > values[cut]).sum())}
    return {"present": False, "count": None}


def normalise_text(series):
    """Fold case, spaces and underscores, so the variants line up."""
    return series.str.strip().str.lower().str.replace(r"[\s_]+", "_", regex=True)


def find_spelling(train, later, categorical):
    """A text column with more spellings in train than real levels in later.csv."""
    for col in categorical:
        real = set(later[col].unique())
        if train[col].nunique() > len(real):
            return {"present": True, "column": col, "true_levels": len(real)}
    return {"present": False, "column": None, "true_levels": None}


def run_checks(params):
    cols = params["columns"]
    train = pd.read_csv(path_of(params, "train"))
    later = pd.read_csv(path_of(params, "later"))
    holdout = pd.read_csv(path_of(params, "holdout"))
    numeric_all = cols["numeric"] + [cols["target"]]
    return {
        "leaking_column": find_leak(train, holdout, cols["target"]),
        "unit_mixup": find_unit_mixup(train, cols["numeric"], cols["group"]),
        "sentinel_value": find_sentinel(train, numeric_all),
        "duplicate_rows": find_duplicates(train),
        "stuck_sensor": find_stuck(train, numeric_all, cols["date"]),
        "target_typos": find_target_typos(train, cols["target"]),
        "spelling_variants": find_spelling(train, later, cols["categorical"]),
    }


def main():
    params = load_params()
    issues = run_checks(params)
    for kind, result in issues.items():
        print(f"{kind:18s} {result}")
    update_findings(params, "data_issues", issues)


if __name__ == "__main__":
    main()
