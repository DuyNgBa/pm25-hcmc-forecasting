from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.tabular import (L_MIN, METEO_LAG_COLS, METEO_NOW_COLS, add_row_features, add_target_time,
                                  build_all, tabular_feature_columns)
from src.models.direct import DirectForecaster
from src.utils import ROOT, load_config

CFG = load_config()
HAS_DATA = (ROOT / CFG["paths"]["hcm_schema"]).exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="chưa build data/processed/hcm_schema.parquet")


def toy(n=200, stations=("hcm_01", "hcm_02"), seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2021-03-01", periods=n, freq="h")
    parts = []
    for s in stations:
        d = pd.DataFrame({"city": "hcm", "station_id": s, "time": t, "pm25_z": rng.normal(size=n)})
        for c in METEO_LAG_COLS + METEO_NOW_COLS + ["temp_ha_s", "rh_ha_s"]:
            d[c] = rng.normal(size=n)
        d["hour_sin"] = np.sin(2 * np.pi * t.hour / 24)
        d["hour_cos"] = np.cos(2 * np.pi * t.hour / 24)
        d["dow_sin"] = np.sin(2 * np.pi * t.dayofweek / 7)
        d["dow_cos"] = np.cos(2 * np.pi * t.dayofweek / 7)
        d["is_lockdown"] = 0
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("ablation", ["a", "b", "c"])
def test_no_future_information(ablation):
    df = toy()
    t0 = df["time"].iloc[120]
    base = add_row_features(df, ablation).set_index(["station_id", "time"])
    changed = df.copy()
    fut = changed["time"] > t0
    cols = [c for c in changed.columns if c not in ("city", "station_id", "time")]
    changed.loc[fut, cols] = changed.loc[fut, cols] + 100.0
    after = add_row_features(changed, ablation).set_index(["station_id", "time"])
    past = base.index.get_level_values("time") <= t0
    pd.testing.assert_frame_equal(base[past], after[past])


def test_lags_are_correct_and_within_station():
    df = toy()
    r = add_row_features(df, "a")
    s1 = df[df.station_id == "hcm_01"]["pm25_z"].to_numpy()
    s2 = r[r.station_id == "hcm_02"]
    r1 = r[r.station_id == "hcm_01"]
    assert np.allclose(r1["pm25_lag_0"].to_numpy(), s1)
    assert np.allclose(r1["pm25_lag_24"].to_numpy()[24:], s1[:-24])
    assert np.isnan(s2["pm25_lag_1"].iloc[0])
    assert np.isclose(r1["pm25_roll_mean_3"].iloc[10], s1[8:11].mean())


def test_feature_sets_nested():
    a, b, c, d = (set(tabular_feature_columns(x)) for x in "abcd")
    assert a < b and a < c < d and not (b - a) & (c - a)


def test_target_time_features():
    X = pd.DataFrame({"x": [0.0, 0.0]})
    origin = pd.Series(pd.to_datetime(["2022-03-05 23:00", "2022-03-06 05:00"]))
    out = add_target_time(X, origin, 1)
    assert np.isclose(out["target_hour_sin"].iloc[0], 0.0)
    assert out["target_is_sunday"].tolist() == [1.0, 1.0]
    assert add_target_time(X, origin, 24)["target_is_sunday"].tolist() == [1.0, 0.0]


def test_direct_trains_one_model_per_horizon():
    from sklearn.linear_model import LinearRegression

    class TS:
        pass

    rng = np.random.default_rng(1)
    n, H = 300, 24
    ts = TS()
    ts.X = pd.DataFrame({"f": rng.normal(size=n), "station_code": rng.integers(0, 2, n)})
    ts.meta = pd.DataFrame({"city": "hcm", "station_id": "hcm_01",
                            "time_origin": pd.date_range("2021-03-01", periods=n, freq="h")})
    ts.H = H
    ts.y_z = np.column_stack([ts.X["f"] * h for h in range(1, H + 1)])
    ts.y_z[::7, 5] = np.nan
    ts.for_horizon = lambda h: (add_target_time(ts.X, ts.meta["time_origin"], h), ts.y_z[:, h - 1])
    fc = DirectForecaster(lambda h: LinearRegression(), horizons=(1, 6, 24), linear=True).fit(ts)
    assert sorted(fc.models) == [1, 6, 24]
    assert fc.models[1] is not fc.models[24]
    out = np.full((n, H), np.nan)
    for h, m in fc.models.items():
        Xh, _ = ts.for_horizon(h)
        out[:, h - 1] = m.predict(fc._prepare_X(Xh, h, fit=False))
    assert np.allclose(out[:, 23], ts.y_z[:, 23], atol=1e-6)
    assert np.isnan(out[:, 2]).all()


@needs_data
def test_real_tabular_no_leakage_and_common_eval():
    from src.data.pipeline import prepare

    P = prepare("hcm")
    sets = build_all(P, "c")
    tr = sets["train"].meta
    assert (tr["time_origin"] - pd.Timedelta(hours=L_MIN - 1) >= P.rng["train"][0]).all()
    assert (tr["time_origin"] + pd.Timedelta(hours=sets["train"].H) <= P.rng["train"][1]).all()
    ws = P.windows("test", ["pm25_z"], L=72)
    assert len(sets["test"]) == len(ws)
    assert sets["train"].X["pm25_lag_24"].notna().all()
    assert list(sets["train"].X.columns) == list(sets["test"].X.columns)


def test_oracle_future_meteo_is_value_at_t_plus_h():
    from src.features.tabular import FUTURE_COLS, TabularSet, future_columns, future_meteo_rows, tabular_feature_columns

    df = toy()
    fr = future_meteo_rows(df).set_index(["station_id", "time"])
    d = df.set_index(["station_id", "time"])
    t = df["time"].iloc[50]
    for h in (1, 6, 24):
        th = t + pd.Timedelta(hours=h)
        for c in FUTURE_COLS:
            assert fr.loc[("hcm_02", t), f"{c}_fut{h}"] == d.loc[("hcm_02", th), c]
        win = d.loc[("hcm_02", t + pd.Timedelta(hours=1)):("hcm_02", th), "precip_s"]
        assert np.isclose(fr.loc[("hcm_02", t), f"precip_s_futmean{h}"], win.mean())
    last = df[df["station_id"] == "hcm_01"]["time"].max()
    assert np.isnan(fr.loc[("hcm_01", last), "temp_s_fut1"])
    assert tabular_feature_columns("c_oracle") == tabular_feature_columns("c")

    meta = pd.DataFrame({"city": "hcm", "station_id": "hcm_01", "time_origin": df["time"].iloc[:5]})
    fut = future_meteo_rows(df).iloc[:5].reset_index(drop=True)
    ts = TabularSet(X=pd.DataFrame({"f": np.arange(5.0)}), meta=meta, y_true_ug=np.zeros((5, 24)),
                    y_z=np.zeros((5, 24)), y0_ug=np.zeros(5), ablation="c_oracle", H=24, fut=fut)
    X6, _ = ts.for_horizon(6)
    assert all(c.replace("_fut6", "_fut").replace("_futmean6", "_futmean") in X6 for c in future_columns(6))
    assert np.allclose(X6["temp_s_fut"], fut["temp_s_fut6"])
