from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

KEY = ["city", "station_id", "time"]
PM_LAGS = [1, 2, 3, 6, 12, 24]
ROLL_WINDOWS = [3, 6, 12, 24]
METEO_LAG_COLS = ["temp_s", "rh_s", "dew_s", "wind_speed_s", "wind_u_s", "wind_v_s", "pressure_s"]
METEO_NOW_COLS = ["precip_s", "precip_6h_s", "precip_24h_s"]
METEO_LAGS = [1, 3, 6]
HA_COLS = ["temp_ha_s", "rh_ha_s"]
HA_LAGS = [1, 3]
N_NEIGHBORS = 5
NB_LAGS = [1]
TIME_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_lockdown"]
TARGET_TIME_COLS = ["target_hour_sin", "target_hour_cos", "target_dow_sin", "target_dow_cos", "target_is_sunday"]
MAX_LAG = max(PM_LAGS + ROLL_WINDOWS)
L_MIN = MAX_LAG + 1


def pm25_columns() -> list[str]:
    cols = ["pm25_lag_0"] + [f"pm25_lag_{k}" for k in PM_LAGS]
    for w in ROLL_WINDOWS:
        cols += [f"pm25_roll_mean_{w}", f"pm25_roll_std_{w}"]
    return cols + ["pm25_diff_1", "pm25_diff_24"]


def meteo_columns() -> list[str]:
    cols = []
    for c in METEO_LAG_COLS:
        cols += [f"{c}_lag_0"] + [f"{c}_lag_{k}" for k in METEO_LAGS]
    cols += [f"{c}_lag_0" for c in METEO_NOW_COLS]
    return cols + ["wind_speed_s_roll_mean_6"]


def ha_columns() -> list[str]:
    cols = []
    for c in HA_COLS:
        cols += [f"{c}_lag_0"] + [f"{c}_lag_{k}" for k in HA_LAGS]
    return cols


def neighbor_columns(k: int = N_NEIGHBORS) -> list[str]:
    cols = []
    for i in range(1, k + 1):
        cols += [f"pm25_nb{i}_lag_0"] + [f"pm25_nb{i}_lag_{j}" for j in NB_LAGS] + [f"pm25_nb{i}_isna"]
    return cols


ORACLE = "c_oracle"
ORACLE_HORIZONS = (1, 6, 24)
FUTURE_COLS = METEO_LAG_COLS + ["precip_s"]
FUTURE_MEAN_COLS = ["precip_s", "wind_speed_s"]


def base_ablation(ablation: str) -> str:
    return "c" if ablation == ORACLE else ablation


def future_columns(h: int) -> list[str]:
    return [f"{c}_fut{h}" for c in FUTURE_COLS] + [f"{c}_futmean{h}" for c in FUTURE_MEAN_COLS]


def future_meteo_rows(df_s: pd.DataFrame, horizons=ORACLE_HORIZONS) -> pd.DataFrame:
    d = df_s.sort_values(KEY).reset_index(drop=True)
    g = d.groupby(["city", "station_id"], sort=False)
    out = {k: d[k].to_numpy() for k in KEY}
    for h in horizons:
        sh = g[FUTURE_COLS].shift(-h)
        for c in FUTURE_COLS:
            out[f"{c}_fut{h}"] = sh[c].to_numpy()
        for c in FUTURE_MEAN_COLS:
            out[f"{c}_futmean{h}"] = g[c].transform(
                lambda s, h=h: s.rolling(h, min_periods=h).mean().shift(-h)).to_numpy()
    return pd.DataFrame(out)


def tabular_feature_columns(ablation: str) -> list[str]:
    ablation = base_ablation(ablation)
    base = pm25_columns() + TIME_COLS
    if ablation == "a":
        return base
    if ablation == "b":
        return base + ha_columns()
    if ablation == "c":
        return base + meteo_columns()
    if ablation == "d":
        return base + meteo_columns() + neighbor_columns()
    raise ValueError(f"ablation không hợp lệ: {ablation}")


def _lagged(d: pd.DataFrame, col: str, lags, out: dict) -> None:
    g = d.groupby(["city", "station_id"], sort=False)[col]
    out[f"{col}_lag_0"] = d[col].to_numpy()
    for k in lags:
        out[f"{col}_lag_{k}"] = g.shift(k).to_numpy()


def add_row_features(df_s: pd.DataFrame, ablation: str, station_codes: dict | None = None) -> pd.DataFrame:
    d = df_s.sort_values(KEY).reset_index(drop=True)
    step = d.groupby(["city", "station_id"], sort=False)["time"].diff().dropna()
    if len(step) and not (step == pd.Timedelta(hours=1)).all():
        raise ValueError("Thời gian trong mỗi trạm phải liên tục từng giờ")
    g = d.groupby(["city", "station_id"], sort=False)["pm25_z"]
    f = {}
    _lagged(d, "pm25_z", PM_LAGS, f)
    f = {k.replace("pm25_z", "pm25"): v for k, v in f.items()}
    for w in ROLL_WINDOWS:
        f[f"pm25_roll_mean_{w}"] = g.transform(lambda s, w=w: s.rolling(w, min_periods=w).mean()).to_numpy()
        f[f"pm25_roll_std_{w}"] = g.transform(lambda s, w=w: s.rolling(w, min_periods=w).std()).to_numpy()
    f["pm25_diff_1"] = f["pm25_lag_0"] - f["pm25_lag_1"]
    f["pm25_diff_24"] = f["pm25_lag_0"] - f["pm25_lag_24"]
    for c in ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]:
        f[c] = d[c].to_numpy()
    f["is_lockdown"] = d["is_lockdown"].fillna(0).to_numpy() if "is_lockdown" in d else np.zeros(len(d))
    if ablation in ("c", "d"):
        for c in METEO_LAG_COLS:
            _lagged(d, c, METEO_LAGS, f)
        for c in METEO_NOW_COLS:
            f[f"{c}_lag_0"] = d[c].to_numpy()
        gw = d.groupby(["city", "station_id"], sort=False)["wind_speed_s"]
        f["wind_speed_s_roll_mean_6"] = gw.transform(lambda s: s.rolling(6, min_periods=6).mean()).to_numpy()
    if ablation == "b":
        for c in HA_COLS:
            _lagged(d, c, HA_LAGS, f)
    if ablation == "d":
        missing = [f"pm25_nb{i}" for i in range(1, N_NEIGHBORS + 1) if f"pm25_nb{i}" not in d]
        if missing:
            raise KeyError("Ablation d cần prepare(..., neighbors=True)")
        for i in range(1, N_NEIGHBORS + 1):
            _lagged(d, f"pm25_nb{i}", NB_LAGS, f)
            f[f"pm25_nb{i}_isna"] = d[f"pm25_nb{i}_isna"].to_numpy()
    feats = pd.DataFrame(f, index=d.index)
    return pd.concat([d[KEY], feats[tabular_feature_columns(ablation)]], axis=1)


def add_target_time(X: pd.DataFrame, time_origin: pd.Series, h: int) -> pd.DataFrame:
    tt = pd.DatetimeIndex(time_origin) + pd.Timedelta(hours=h)
    out = X.copy()
    out["target_hour_sin"] = np.sin(2 * np.pi * tt.hour / 24)
    out["target_hour_cos"] = np.cos(2 * np.pi * tt.hour / 24)
    out["target_dow_sin"] = np.sin(2 * np.pi * tt.dayofweek / 7)
    out["target_dow_cos"] = np.cos(2 * np.pi * tt.dayofweek / 7)
    out["target_is_sunday"] = (tt.dayofweek == 6).astype(float)
    return out


@dataclass
class TabularSet:
    X: pd.DataFrame
    meta: pd.DataFrame
    y_true_ug: np.ndarray
    y_z: np.ndarray
    y0_ug: np.ndarray
    ablation: str
    H: int
    w: np.ndarray | None = None
    fut: pd.DataFrame | None = None

    def __len__(self):
        return len(self.X)

    def for_horizon(self, h: int):
        X = add_target_time(self.X, self.meta["time_origin"], h)
        if self.fut is not None:
            f = self.fut[future_columns(h)].rename(columns=lambda c: c.replace(f"_fut{h}", "_fut")
                                                   .replace(f"_futmean{h}", "_futmean"))
            X = pd.concat([X, f.set_index(X.index)], axis=1)
        return X, self.y_z[:, h - 1]


def with_columns(ts: TabularSet, **cols) -> TabularSet:
    X = ts.X.copy()
    for k, v in cols.items():
        X[k] = v
    return TabularSet(X=X, meta=ts.meta, y_true_ug=ts.y_true_ug, y_z=ts.y_z, y0_ug=ts.y0_ug,
                      ablation=ts.ablation, H=ts.H, w=ts.w, fut=ts.fut)


def concat_sets(*sets: TabularSet, weights=None) -> TabularSet:
    cols = list(sets[0].X.columns)
    for s in sets[1:]:
        if list(s.X.columns) != cols:
            raise ValueError("Các tập phải có cùng cột đặc trưng")
    w = None if weights is None else np.concatenate([np.full(len(s), wi, dtype=float) for s, wi in zip(sets, weights)])
    return TabularSet(X=pd.concat([s.X for s in sets], ignore_index=True),
                      meta=pd.concat([s.meta for s in sets], ignore_index=True),
                      y_true_ug=np.concatenate([s.y_true_ug for s in sets]),
                      y_z=np.concatenate([s.y_z for s in sets]),
                      y0_ug=np.concatenate([s.y0_ug for s in sets]),
                      ablation=sets[0].ablation, H=sets[0].H, w=w)


def station_codes(cfg: dict, city: str) -> dict:
    ids = cfg["stations"][city]
    ids = ids["ids"] if isinstance(ids, dict) and "ids" in ids else list(ids)
    return {s: i for i, s in enumerate(sorted(ids))}


def _pm25_to_z(y_ug: np.ndarray, meta: pd.DataFrame, params: dict) -> np.ndarray:
    mu = np.array([params["pm25"][c][s]["mu"] for c, s in zip(meta["city"], meta["station_id"])])
    sg = np.array([params["pm25"][c][s]["sigma"] for c, s in zip(meta["city"], meta["station_id"])])
    return (np.log1p(y_ug) - mu[:, None]) / sg[:, None]


def build_tabular(P, split: str, ablation: str, H: int | None = None, rows: pd.DataFrame | None = None,
                  fut_rows: pd.DataFrame | None = None) -> TabularSet:
    H = H or P.cfg["windows"]["horizon_max"]
    ws = P.windows(split, ["pm25_z"], L=L_MIN, H=H)
    meta = ws.meta()
    if rows is None:
        rows = add_row_features(P.df, base_ablation(ablation), station_codes(P.cfg, P.city))
    idx = pd.MultiIndex.from_frame(meta.rename(columns={"time_origin": "time"})[KEY])
    X = rows.set_index(KEY).reindex(idx)[tabular_feature_columns(ablation)].reset_index(drop=True)
    fut = None
    if ablation == ORACLE:
        fr = future_meteo_rows(P.df) if fut_rows is None else fut_rows
        fut = fr.set_index(KEY).reindex(idx).reset_index(drop=True)
    y_true = ws.y_true_ug()
    return TabularSet(X=X, meta=meta.reset_index(drop=True), y_true_ug=y_true,
                      y_z=_pm25_to_z(y_true, meta, P.params), y0_ug=ws.last_observed_ug(),
                      ablation=ablation, H=H, fut=fut)


def build_all(P, ablation: str, splits=("train", "val", "test"), H: int | None = None) -> dict[str, TabularSet]:
    rows = add_row_features(P.df, base_ablation(ablation), station_codes(P.cfg, P.city))
    fut_rows = future_meteo_rows(P.df) if ablation == ORACLE else None
    return {s: build_tabular(P, s, ablation, H, rows=rows, fut_rows=fut_rows) for s in splits}
