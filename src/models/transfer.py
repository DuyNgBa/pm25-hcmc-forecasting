from __future__ import annotations

import argparse
import time

import pandas as pd

from src.data.pipeline import prepare
from src.eval.metrics import wide_to_long
from src.eval.results import append_results, make_run_id, results_rows, save_predictions
from src.features.tabular import build_all, concat_sets, with_columns
from src.models.direct import DEFAULT_HORIZONS, DirectForecaster
from src.models.gbm import DISPLAY, gbm_config, load_hparams, model_spec, train
from src.utils import load_config, path_of, results_file, seed_everything

STRATEGIES = ("S0", "S1", "S2", "S3")


def beijing_sets(cfg: dict, ablation: str) -> dict:
    Bj = prepare("beijing", cfg=cfg)
    return build_all(Bj, ablation, splits=("train", "val"))


def hcm_sets(cfg: dict, ablation: str, train_frac: float):
    P = prepare("hcm", train_frac=train_frac, cfg=cfg)
    return P, build_all(P, ablation)


def pretrain_beijing(model: str, hp: dict, seed: int, bj: dict) -> DirectForecaster:
    make_model, linear, fp = model_spec(model, hp, seed)
    seed_everything(seed)
    return DirectForecaster(make_model, DEFAULT_HORIZONS, linear=linear, fit_params=fp).fit(bj["train"], bj["val"])


def continue_on_hcm(model: str, hp: dict, seed: int, pre: DirectForecaster, hcm: dict) -> DirectForecaster:
    if model != "lightgbm":
        raise ValueError("S2 (init_model) chỉ cài cho LightGBM")
    make_model, linear, fp = model_spec(model, hp, seed)

    def fit_params(h, Xv, yv):
        return {**fp(h, Xv, yv), "init_model": pre.models[h].booster_}

    seed_everything(seed)
    return DirectForecaster(make_model, DEFAULT_HORIZONS, linear=linear, fit_params=fit_params).fit(hcm["train"],
                                                                                                    hcm["val"])


def joint_fit(model: str, hp: dict, seed: int, bj: dict, hcm: dict, hcm_share: float) -> DirectForecaster:
    nb, nh = len(bj["train"]), len(hcm["train"])
    n = nb + nh
    w_bj, w_hcm = (1 - hcm_share) * n / nb, hcm_share * n / nh
    tr = concat_sets(with_columns(bj["train"], is_hcm=0.0), with_columns(hcm["train"], is_hcm=1.0),
                     weights=(w_bj, w_hcm))
    va = with_columns(hcm["val"], is_hcm=1.0)
    make_model, linear, fp = model_spec(model, hp, seed)
    seed_everything(seed)
    return DirectForecaster(make_model, DEFAULT_HORIZONS, linear=linear, fit_params=fp).fit(tr, va)


def evaluate_and_write(fc: DirectForecaster, P, test, *, model: str, strategy: str, ablation: str, train_frac: float,
                       seed: int, hp: dict, source: str, notes: str, write: bool) -> pd.DataFrame:
    cfg = P.cfg
    name = DISPLAY[model]
    y_pred = fc.predict_ug(test, P.params)
    run_id = make_run_id(model=name, city="hcm", ablation=ablation, train_frac=train_frac, strategy=strategy,
                         seed=seed, hparams=hp, data=cfg["data_version"])
    preds = wide_to_long(test.meta, test.y_true_ug, y_pred, DEFAULT_HORIZONS, model=name, config=run_id)
    trees = {h: getattr(m, "best_iteration_", None) for h, m in fc.models.items()}
    rows = results_rows(preds, member="Duy Ngô", model=name, strategy=strategy, ablation=ablation,
                        train_frac=train_frac, L=0, seed=seed, eval_set="test", run_id=run_id,
                        notes=f"data={cfg['data_version']}; direct; hp={source}; trees={trees}; {notes}".strip("; "))
    if write:
        save_predictions(preds, path_of(cfg, "preds_dir"), run_id, "test")
        append_results(rows, results_file(cfg, model))
    return rows


def run_rq3(strategies=STRATEGIES, train_fracs=None, seeds=None, write: bool = True) -> pd.DataFrame:
    cfg = load_config()
    gc = gbm_config()
    tc = gc["transfer"]
    model, ablation = tc["model"], tc["ablation"]
    train_fracs = list(train_fracs or tc["train_fracs"])
    seeds = list(seeds or gc["seeds"])
    hp, source = load_hparams(model, ablation)
    out = []
    if "S0" in strategies:
        for frac in train_fracs:
            out.append(train(model, ablation, folds=False, write=write, seeds=seeds, train_frac=frac))
    need_bj = [s for s in strategies if s != "S0"]
    if not need_bj:
        return pd.concat(out, ignore_index=True)
    t0 = time.time()
    bj = beijing_sets(cfg, ablation)
    print(f"Bắc Kinh: train {len(bj['train'])} gốc t, val {len(bj['val'])} gốc t ({time.time() - t0:.0f}s)")
    for seed in seeds:
        pre = None
        if {"S1", "S2"} & set(strategies):
            t0 = time.time()
            pre = pretrain_beijing(model, hp, seed, bj)
            print(f"[seed {seed}] pretrain Bắc Kinh xong ({time.time() - t0:.0f}s), số cây "
                  f"{ {h: m.best_iteration_ for h, m in pre.models.items()} }")
        for frac in train_fracs:
            P, hcm = hcm_sets(cfg, ablation, frac)
            jobs = []
            if "S1" in strategies and frac == 1.0:
                jobs.append(("S1", lambda: pre, "zero-shot, train Bắc Kinh, early stopping trên val Bắc Kinh"))
            if "S2" in strategies:
                jobs.append(("S2", lambda: continue_on_hcm(model, hp, seed, pre, hcm),
                             "pretrain Bắc Kinh + init_model, train tiếp TP.HCM"))
            if "S3" in strategies:
                jobs.append(("S3", lambda: joint_fit(model, hp, seed, bj, hcm, tc["hcm_share"]),
                             f"train chung + is_hcm, hcm_share={tc['hcm_share']}"))
            for strategy, fit_fn, note in jobs:
                t0 = time.time()
                fc = fit_fn()
                test = with_columns(hcm["test"], is_hcm=1.0) if strategy == "S3" else hcm["test"]
                rows = evaluate_and_write(fc, P, test, model=model, strategy=strategy, ablation=ablation,
                                          train_frac=frac, seed=seed, hp=hp, source=source, notes=note, write=write)
                a = rows[rows["station"] == "ALL"].set_index("horizon")["MAE"].round(3).to_dict()
                print(f"[seed {seed}] {strategy} frac={frac}: MAE test {a} ({time.time() - t0:.0f}s)")
                out.append(rows)
    res = pd.concat(out, ignore_index=True)
    allr = res[res["station"] == "ALL"]
    print("\nRQ3 — MAE test (µg/m³), TB qua seed:")
    print(allr.pivot_table(index=["strategy", "train_frac"], columns="horizon", values="MAE", aggfunc="mean")
          .round(3).to_string())
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    ap.add_argument("--train-fracs", type=float, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    run_rq3(a.strategies, a.train_fracs, a.seeds, write=not a.no_write)


if __name__ == "__main__":
    main()
