from __future__ import annotations

import argparse
import time
from typing import Callable

import numpy as np
import pandas as pd

from src.data.pipeline import prepare
from src.data.scaling import inverse_pm25
from src.eval.metrics import evaluate_grouped, wide_to_long
from src.eval.results import append_results, make_run_id, results_rows, save_predictions
from src.features.tabular import TabularSet, build_all
from src.utils import load_config, path_of, results_file, seed_everything

DEFAULT_HORIZONS = (1, 6, 24)


class DirectForecaster:
    def __init__(self, make_model: Callable[[int], object], horizons=DEFAULT_HORIZONS, linear: bool = False,
                 fit_params: Callable | None = None):
        self.make_model = make_model
        self.horizons = tuple(horizons)
        self.linear = linear
        self.fit_params = fit_params
        self.models: dict[int, object] = {}
        self.columns: dict[int, list[str]] = {}
        self.na_cols: dict[int, list[str]] = {}
        self.fit_seconds: dict[int, float] = {}

    def _prepare_X(self, X: pd.DataFrame, h: int, fit: bool) -> pd.DataFrame:
        if not self.linear:
            if fit:
                self.columns[h] = list(X.columns)
            return X[self.columns[h]]
        X = X.copy()
        if fit:
            self.na_cols[h] = [c for c in X.columns if X[c].isna().any()]
        for c in self.na_cols[h]:
            X[f"{c}_isna"] = X[c].isna().astype(float)
        X = X.fillna(0.0)
        if "station_code" in X:
            dummies = pd.get_dummies(X.pop("station_code").astype(int), prefix="station", dtype=float)
            X = pd.concat([X, dummies], axis=1)
        if fit:
            self.columns[h] = list(X.columns)
        return X.reindex(columns=self.columns[h], fill_value=0.0)

    def fit(self, train: TabularSet, val: TabularSet | None = None) -> "DirectForecaster":
        for h in self.horizons:
            Xh, yh = train.for_horizon(h)
            ok = ~np.isnan(yh)
            X_fit = self._prepare_X(Xh.loc[ok], h, fit=True)
            kw = {}
            if self.fit_params is not None and val is not None:
                Xv, yv = val.for_horizon(h)
                okv = ~np.isnan(yv)
                kw = self.fit_params(h, self._prepare_X(Xv.loc[okv], h, fit=False), yv[okv])
            w = getattr(train, "w", None)
            if w is not None:
                kw["sample_weight"] = w[ok]
            model = self.make_model(h)
            t0 = time.time()
            model.fit(X_fit, yh[ok], **kw)
            self.fit_seconds[h] = time.time() - t0
            self.models[h] = model
        return self

    def predict_z(self, ts: TabularSet) -> np.ndarray:
        out = np.full((len(ts), ts.H), np.nan)
        for h, model in self.models.items():
            Xh, _ = ts.for_horizon(h)
            out[:, h - 1] = model.predict(self._prepare_X(Xh, h, fit=False))
        return out

    def predict_ug(self, ts: TabularSet, params: dict) -> np.ndarray:
        z = self.predict_z(ts)
        return inverse_pm25(z, ts.meta["station_id"].to_numpy(), params, ts.meta["city"].to_numpy())


def eval_sets_for(cfg: dict, city: str = "hcm", folds: bool = False) -> list[tuple[str, int | None]]:
    sets = [("test", None)]
    if folds:
        sets += [(f"fold{f['fold']}", f["fold"]) for f in cfg["rolling_origin"].get(city, [])]
    return sets


def run_direct(make_model: Callable[[int], object], model_name: str, ablation: str = "c", *,
               linear: bool = False, fit_params: Callable | None = None, horizons=DEFAULT_HORIZONS,
               folds: bool = False, train_frac: float = 1.0, strategy: str = "S0", seed: int | None = None,
               hparams: dict | None = None, write: bool = True, city: str = "hcm",
               member: str = "Duy Ngô", notes: str = "", file_name: str | None = None) -> pd.DataFrame:
    cfg = load_config()
    seed = cfg["seed"] if seed is None else seed
    seed_everything(seed)
    all_rows = []
    for eval_set, fold in eval_sets_for(cfg, city, folds):
        P = prepare(city, fold=fold, train_frac=train_frac, neighbors=(ablation == "d"), cfg=cfg)
        sets = build_all(P, ablation)
        fc = DirectForecaster(make_model, horizons, linear=linear, fit_params=fit_params).fit(sets["train"], sets["val"])
        ts = sets["test"]
        y_pred = fc.predict_ug(ts, P.params)
        run_id = make_run_id(model=model_name, city=city, ablation=ablation, train_frac=train_frac, strategy=strategy,
                             seed=seed, hparams=hparams or {}, data=cfg["data_version"])
        preds = wide_to_long(ts.meta, ts.y_true_ug, y_pred, horizons, model=model_name, config=run_id)
        rows = results_rows(preds, member=member, model=model_name, strategy=strategy, ablation=ablation,
                            train_frac=train_frac, L=0, seed=seed, eval_set=eval_set, run_id=run_id,
                            notes=f"data={cfg['data_version']}; direct; n_train={len(sets['train'])}; {notes}".strip("; "))
        all_rows.append(rows)
        if write:
            save_predictions(preds, path_of(cfg, "preds_dir"), run_id, eval_set)
    res = pd.concat(all_rows, ignore_index=True)
    if write:
        append_results(res, results_file(cfg, file_name or model_name))
    return res


def demo(ablation: str = "a") -> None:
    from sklearn.linear_model import Ridge

    cfg = load_config()
    seed_everything(cfg["seed"])
    P = prepare("hcm", cfg=cfg, neighbors=(ablation == "d"))
    sets = build_all(P, ablation)
    for s, ts in sets.items():
        n_real = int((~np.isnan(ts.y_true_ug[:, [h - 1 for h in DEFAULT_HORIZONS]])).sum())
        print(f"{s:5s}: {len(ts):6d} gốc t, {ts.X.shape[1]} đặc trưng, {n_real} nhãn đo thật (3 tầm)")
    print("Cột đặc trưng:", list(sets["train"].X.columns))
    fc = DirectForecaster(lambda h: Ridge(alpha=1.0), linear=True).fit(sets["train"])
    print("Số mô hình đã huấn luyện:", sorted(fc.models), "| thời gian fit (s):",
          {h: round(t, 2) for h, t in fc.fit_seconds.items()})
    ts = sets["val"]
    y_pred = fc.predict_ug(ts, P.params)
    pers = np.repeat(ts.y0_ug[:, None], ts.H, axis=1)
    rows = []
    for name, yp in [("persistence", pers), ("ridge_direct", y_pred)]:
        preds = wide_to_long(ts.meta, ts.y_true_ug, yp, DEFAULT_HORIZONS, model=name)
        rows.append(evaluate_grouped(preds, ["horizon"]).assign(model=name))
    out = pd.concat(rows)[["model", "horizon", "n", "MAE", "RMSE", "R2"]]
    print("\nKiểm tra nhanh trên VAL (không ghi results):")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", default="a", choices=["a", "b", "c", "d", "c_oracle"])
    demo(ap.parse_args().ablation)
