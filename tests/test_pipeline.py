"""Pipeline tests on small hand-made frames (the real CSVs are not in git)."""
import numpy as np
import pandas as pd

from tiffin import checks
from tiffin.cleaning import clean_train
from tiffin.config import load_params
from tiffin.monitoring import psi

PARAMS = load_params()
NUMERIC = PARAMS["columns"]["numeric"]


def make_frame(n=40, seed=3):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "record_id": [f"T{i:03d}" for i in range(n)],
        "date": pd.date_range("2026-01-01", periods=n).strftime("%Y-%m-%d"),
        "distance_km": rng.uniform(1, 20, n).round(1),
        "tiffins": rng.integers(5, 60, n),
        "handovers": rng.integers(1, 6, n),
        "wait_at_station_min": rng.uniform(0, 25, n).round(1),
        "rider_age": rng.integers(19, 60, n),
        "temp_c": rng.uniform(10, 45, n).round(1),
        "transport": rng.choice(["bicycle", "local_train", "scooter"], n),
        "route_zone": np.resize(["Central", "Suburb", "Old City"], n),
        "delivery_min": rng.uniform(20, 80, n).round(1),
    })


def test_duplicates_counted_as_extra_copies():
    df = make_frame()
    df = pd.concat([df, df.iloc[:3]], ignore_index=True)
    assert checks.find_duplicates(df) == {"present": True, "count": 3}


def test_unit_mixup_found_with_exact_factor():
    df = make_frame()
    old = df["route_zone"] == "Old City"
    df.loc[old, "distance_km"] *= 1000
    found = checks.find_unit_mixup(df, NUMERIC, "route_zone")
    assert found["column"] == "distance_km"
    assert found["group_value"] == "Old City"
    assert found["factor"] == 1000


def test_target_typos_and_clean_data_has_none():
    df = make_frame()
    assert checks.find_target_typos(df, "delivery_min")["present"] is False
    df.loc[0, "delivery_min"] = 520.0   # 52.0 typed with an extra zero
    df.loc[1, "delivery_min"] = 610.0
    assert checks.find_target_typos(df, "delivery_min")["count"] == 2


def test_cleaning_fixes_spelling_units_and_duplicates():
    df = make_frame()
    df.loc[0, "transport"] = " BICYCLE"
    df.loc[1, "transport"] = "loc."
    df.loc[2, "transport"] = "Local Train"
    df.loc[df["route_zone"] == "Old City", "distance_km"] *= 1000
    df.loc[3, "delivery_min"] = 700.0
    dirty = pd.concat([df, df.iloc[:2]], ignore_index=True)
    clean = clean_train(dirty, PARAMS)
    assert len(clean) == len(df)
    assert set(clean["transport"]) <= {"bicycle", "local_train", "scooter"}
    assert clean["distance_km"].max() <= 20
    assert clean["delivery_min"].max() < 100


def test_psi_is_zero_for_same_data_and_large_for_a_shift():
    base = pd.Series(np.random.default_rng(0).normal(30, 5, 1000))
    assert psi(base, base) < 1e-6
    assert psi(base, base + 15) > 0.25
