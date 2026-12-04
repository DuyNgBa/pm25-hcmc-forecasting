from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import yaml

from src.data.pipeline import prepare
from src.eval.metrics import evaluate_grouped, wide_to_long
from src.features.tabular import build_all
from src.models.direct import DEFAULT_HORIZONS, DirectForecaster, run_direct
from src.utils import ROOT, load_config, seed_everything

MODELS = ("ridge", "rf", "lightgbm", "xgboost")
TUNABLE = ("lightgbm", "xgboost")
DISPLAY = {"ridge": "Ridge", "rf": "RandomForest", "lightgbm": "LightGBM", "xgboost": "XGBoost"}


def display_name(model: str, use_best: bool = True) -> str:
    return DISPLAY[model] + ("" if use_best or model not in TUNABLE else "_default")


def gbm_config() -> dict:
    with open(ROOT / "configs" / "gbm.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def best_path(model: str, ablation: str):
    return ROOT / "configs" / f"gbm_best_{model}_{ablation}.yaml"


def load_hparams(model: str, ablation: str, use_best: bool = True, override: dict | None = None):
    hp = dict(gbm_config()["models"][model])
    source = "default"
    if use_best:
        for abl, tag in ((ablation, "best"), ("c", "best_c")):
            p = best_path(model, abl)
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    hp.update(yaml.safe_load(f) or {})
                source = tag
                break
    hp.update(override or {})
    return hp, source


def model_spec(model: str, hp: dict, seed: int):
    hp = dict(hp)
    if model == "ridge":
        from sklearn.linear_model import Ridge

        return (lambda h: Ridge(**hp)), True, None
    if model == "rf":
        from sklearn.ensemble import RandomForestRegressor

        return (lambda h: RandomForestRegressor(random_state=seed, n_jobs=-1, **hp)), True, None
    if model == "lightgbm":
        import lightgbm as lgb

        import inspect

        es = hp.pop("early_stopping_rounds", None)
        new_api = "eval_X" in inspect.signature(lgb.LGBMRegressor.fit).parameters

        def fit_params(h, Xv, yv):
            cb = [lgb.early_stopping(es, verbose=False)] if es else []
            ev = {"eval_X": (Xv,), "eval_y": (yv,)} if new_api else {"eval_set": [(Xv, yv)]}
            return {**ev, "callbacks": cb}

        return (lambda h: lgb.LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1, **hp)), False, fit_params
    if model == "xgboost":
        from xgboost import XGBRegressor

        def fit_params(h, Xv, yv):
            return {"eval_set": [(Xv, yv)], "verbose": False}

        return (lambda h: XGBRegressor(random_state=seed, n_jobs=-1, tree_method="hist", **hp)), False, fit_params
    raise ValueError(f"model={model!r}; cho phép {MODELS}")


def best_iterations(fc: DirectForecaster) -> dict:
    out = {}
    for h, m in fc.models.items():
        it = getattr(m, "best_iteration_", None)
        if it is None:
            it = getattr(m, "best_iteration", None)
        if it is not None:
            out[h] = int(it)
    return out


def val_score(model: str, hp: dict, sets: dict, P, seed: int, horizons=DEFAULT_HORIZONS):
    make_model, linear, fp = model_spec(model, hp, seed)
    seed_everything(seed)
    fc = DirectForecaster(make_model, horizons, linear=linear, fit_params=fp).fit(sets["train"], sets["val"])
    ts = sets["val"]
    preds = wide_to_long(ts.meta, ts.y_true_ug, fc.predict_ug(ts, P.params), horizons, model=model)
    table = evaluate_grouped(preds, ["horizon"])
    return float(table["MAE"].mean()), table, fc


def _suggest(trial, name: str, s: dict):
    if s["type"] == "int":
        return trial.suggest_int(name, int(s["low"]), int(s["high"]), log=bool(s.get("log", False)))
    return trial.suggest_float(name, float(s["low"]), float(s["high"]), log=bool(s.get("log", False)))


def hpo(model: str, ablation: str = "c", n_trials: int | None = None, write: bool = True):
    import optuna

    if model not in TUNABLE:
        raise ValueError(f"HPO chỉ cho {TUNABLE}")
    cfg = load_config()
    gc = gbm_config()
    seed = cfg["seed"]
    n_trials = n_trials or gc["hpo"]["n_trials"]
    space = gc["hpo"]["space"][model]
    base, _ = load_hparams(model, ablation, use_best=False)
    P = prepare("hcm", neighbors=(ablation == "d"), cfg=cfg)
    sets = build_all(P, ablation, splits=("train", "val"))
    print(f"[{model}/{ablation}] {n_trials} trial, trial 0 = siêu tham số mặc định")

    def objective(trial):
        hp = dict(base)
        for k, s in space.items():
            hp[k] = _suggest(trial, k, s)
        t0 = time.time()
        score, table, fc = val_score(model, hp, sets, P, seed)
        trial.set_user_attr("mae_by_h", {int(r.horizon): round(float(r.MAE), 4) for r in table.itertuples()})
        trial.set_user_attr("best_iter", best_iterations(fc))
        print(f"  trial {trial.number:2d}: val MAE = {score:.4f} ({time.time() - t0:.1f}s)")
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({k: base[k] for k in space})
    study.optimize(objective, n_trials=n_trials)
    best = {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in study.best_params.items()}
    trials = study.trials_dataframe()
    trials.insert(0, "model", model)
    trials.insert(1, "ablation", ablation)
    if write:
        with open(best_path(model, ablation), "w", encoding="utf-8") as f:
            yaml.safe_dump(best, f, allow_unicode=True, sort_keys=True)
        trials.to_csv(ROOT / "results" / f"hpo_{model}_{ablation}.csv", index=False)
    bt = study.best_trial
    base_score = study.trials[0].value
    print(f"\nTốt nhất (trial {bt.number}): val MAE = {study.best_value:.4f} (mặc định {base_score:.4f})")
    print("MAE theo tầm:", bt.user_attrs["mae_by_h"], "| số cây:", bt.user_attrs["best_iter"])
    print("Siêu tham số:", best)
    if write:
        print("Đã lưu ->", best_path(model, ablation).relative_to(ROOT))
    return study


def show_val(model: str, ablation: str, use_best: bool = True) -> None:
    cfg = load_config()
    hp, source = load_hparams(model, ablation, use_best)
    P = prepare("hcm", neighbors=(ablation == "d"), cfg=cfg)
    sets = build_all(P, ablation, splits=("train", "val"))
    t0 = time.time()
    score, table, fc = val_score(model, hp, sets, P, cfg["seed"])
    ts = sets["val"]
    pers = np.repeat(ts.y0_ug[:, None], ts.H, axis=1)
    pt = evaluate_grouped(wide_to_long(ts.meta, ts.y_true_ug, pers, DEFAULT_HORIZONS), ["horizon"])
    out = pd.concat([pt.assign(model="persistence"), table.assign(model=f"{model} ({source})")])
    print(f"\nVAL, ablation {ablation}, fit {time.time() - t0:.1f}s, số cây {best_iterations(fc) or '-'}:")
    print(out[["model", "horizon", "n", "MAE", "RMSE", "R2", "MAE_high"]].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))


def train(model: str, ablation: str = "c", folds: bool = False, use_best: bool = True, write: bool = True,
          seeds=None, train_frac: float = 1.0) -> pd.DataFrame:
    cfg = load_config()
    seeds = list(seeds or [cfg["seed"]])
    hp, source = load_hparams(model, ablation, use_best)
    name = display_name(model, use_best)
    t0 = time.time()
    parts = []
    for seed in seeds:
        make_model, linear, fp = model_spec(model, hp, seed)
        parts.append(run_direct(make_model, name, ablation, linear=linear, fit_params=fp, folds=folds, hparams=hp,
                                seed=seed, train_frac=train_frac, write=write, notes=f"hp={source}",
                                file_name=model))
    res = pd.concat(parts, ignore_index=True)
    allrow = res[res["station"] == "ALL"]
    tab = allrow.pivot_table(index="eval_set", columns="horizon", values="MAE", aggfunc="mean")
    print(f"\n{name} | ablation {ablation} | train_frac {train_frac} | hp={source} | seeds {seeds} | "
          f"{time.time() - t0:.1f}s")
    print("MAE (µg/m³), station=ALL" + (", TB qua seed" if len(seeds) > 1 else "") + ":")
    print(tab.round(3).to_string())
    if write:
        print(f"Đã ghi -> results/{model}.csv")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS) + ["all"])
    ap.add_argument("--ablation", default="c", choices=["a", "b", "c", "d", "c_oracle"])
    ap.add_argument("--folds", action="store_true")
    ap.add_argument("--default", action="store_true")
    ap.add_argument("--val", action="store_true")
    ap.add_argument("--hpo", action="store_true")
    ap.add_argument("--n-trials", type=int, default=None)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--train-frac", type=float, default=1.0)
    a = ap.parse_args()
    models = MODELS if a.model == "all" else (a.model,)
    if a.hpo:
        models = tuple(m for m in models if m in TUNABLE)
    for m in models:
        if a.hpo:
            hpo(m, a.ablation, a.n_trials, write=not a.no_write)
        elif a.val:
            show_val(m, a.ablation, use_best=not a.default)
        else:
            train(m, a.ablation, folds=a.folds, use_best=not a.default, write=not a.no_write, seeds=a.seeds,
                  train_frac=a.train_frac)


if __name__ == "__main__":
    main()
