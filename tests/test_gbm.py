from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest
import yaml

from src.features.tabular import add_target_time
from src.models import gbm
from src.models.direct import DirectForecaster

LIBS = {"ridge": "sklearn", "rf": "sklearn", "lightgbm": "lightgbm", "xgboost": "xgboost"}


def fake_sets(n=400, H=24, seed=0):
    rng = np.random.default_rng(seed)

    class TS:
        def __len__(self):
            return len(self.X)

    out = {}
    for name, start in [("train", "2021-03-01"), ("val", "2021-06-01")]:
        ts = TS()
        ts.X = pd.DataFrame({"f": rng.normal(size=n), "g": rng.normal(size=n),
                             "station_code": rng.integers(0, 3, n)})
        ts.X.loc[ts.X.index[::11], "g"] = np.nan
        ts.meta = pd.DataFrame({"city": "hcm", "station_id": "hcm_01",
                                "time_origin": pd.date_range(start, periods=n, freq="h")})
        ts.H = H
        ts.y_z = np.column_stack([np.sin(ts.X["f"]) * h / H for h in range(1, H + 1)])
        ts.y_z[::9, 0] = np.nan
        ts.for_horizon = (lambda t: (lambda h: (add_target_time(t.X, t.meta["time_origin"], h), t.y_z[:, h - 1])))(ts)
        out[name] = ts
    return out


def test_config_has_all_models_and_hpo_space():
    gc = gbm.gbm_config()
    assert set(gc["models"]) == set(gbm.MODELS)
    assert gc["hpo"]["n_trials"] == 30
    for m in gbm.TUNABLE:
        for k in gc["hpo"]["space"][m]:
            assert k in gc["models"][m]


def test_best_file_overrides_default(tmp_path, monkeypatch):
    monkeypatch.setattr(gbm, "best_path", lambda m, a: tmp_path / f"{m}_{a}.yaml")
    hp, src = gbm.load_hparams("lightgbm", "c")
    assert src == "default"
    (tmp_path / "lightgbm_c.yaml").write_text(yaml.safe_dump({"num_leaves": 17}), encoding="utf-8")
    hp2, src2 = gbm.load_hparams("lightgbm", "c")
    assert src2 == "best" and hp2["num_leaves"] == 17 and hp2["learning_rate"] == hp["learning_rate"]
    hp3, src3 = gbm.load_hparams("lightgbm", "c", use_best=False)
    assert src3 == "default" and hp3["num_leaves"] == hp["num_leaves"]


@pytest.mark.parametrize("model", gbm.MODELS)
def test_each_model_fits_one_per_horizon(model):
    if importlib.util.find_spec(LIBS[model]) is None:
        pytest.skip(f"chưa cài {LIBS[model]}")
    hp, _ = gbm.load_hparams(model, "c", use_best=False)
    if "n_estimators" in hp:
        hp["n_estimators"] = 50 if model == "rf" else 200
    if "early_stopping_rounds" in hp:
        hp["early_stopping_rounds"] = 10
    make_model, linear, fp = gbm.model_spec(model, hp, 42)
    sets = fake_sets()
    fc = DirectForecaster(make_model, (1, 6, 24), linear=linear, fit_params=fp).fit(sets["train"], sets["val"])
    assert sorted(fc.models) == [1, 6, 24]
    assert len({id(m) for m in fc.models.values()}) == 3
    z = fc.predict_z(sets["val"])
    assert np.isfinite(z[:, [0, 5, 23]]).all()
    assert np.isnan(z[:, 2]).all()
    if model in gbm.TUNABLE:
        it = gbm.best_iterations(fc)
        assert set(it) == {1, 6, 24} and all(0 <= v <= 200 for v in it.values())


def test_display_names_and_best_c_fallback(tmp_path, monkeypatch):
    assert gbm.display_name("lightgbm") == "LightGBM"
    assert gbm.display_name("lightgbm", use_best=False) == "LightGBM_default"
    assert gbm.display_name("ridge", use_best=False) == "Ridge"
    monkeypatch.setattr(gbm, "best_path", lambda m, a: tmp_path / f"{m}_{a}.yaml")
    (tmp_path / "lightgbm_c.yaml").write_text(yaml.safe_dump({"num_leaves": 21}), encoding="utf-8")
    hp, src = gbm.load_hparams("lightgbm", "a")
    assert src == "best_c" and hp["num_leaves"] == 21


def test_no_station_code_in_common_schema():
    from src.features.tabular import tabular_feature_columns

    for a in "abcd":
        assert "station_code" not in tabular_feature_columns(a)


def test_concat_with_columns_and_weights_reach_model():
    from src.features.tabular import TabularSet, concat_sets, with_columns

    def make(n, seed, city):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame({"f": rng.normal(size=n)})
        meta = pd.DataFrame({"city": city, "station_id": "s", "time_origin": pd.date_range("2021-03-01", periods=n,
                                                                                           freq="h")})
        y = np.column_stack([X["f"].to_numpy()] * 24)
        return TabularSet(X=X, meta=meta, y_true_ug=y, y_z=y, y0_ug=y[:, 0], ablation="c", H=24)

    a, b = with_columns(make(30, 0, "beijing"), is_hcm=0.0), with_columns(make(10, 1, "hcm"), is_hcm=1.0)
    j = concat_sets(a, b, weights=(0.5, 2.0))
    assert len(j) == 40 and list(j.X.columns) == ["f", "is_hcm"]
    assert np.allclose(j.w[:30], 0.5) and np.allclose(j.w[30:], 2.0)
    with pytest.raises(ValueError):
        concat_sets(a, make(5, 2, "hcm"))

    seen = {}

    class Spy:
        def fit(self, X, y, sample_weight=None):
            seen["w"] = sample_weight
            return self

        def predict(self, X):
            return np.zeros(len(X))

    DirectForecaster(lambda h: Spy(), (1,)).fit(j)
    assert seen["w"] is not None and len(seen["w"]) == 40


@pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="chưa cài lightgbm")
def test_s2_init_model_continues_pretrained_trees():
    from src.models import transfer

    hp, _ = gbm.load_hparams("lightgbm", "c", use_best=False)
    hp.update(n_estimators=60, early_stopping_rounds=10, learning_rate=0.1)
    src, dst = fake_sets(seed=1), fake_sets(seed=2)
    pre = transfer.pretrain_beijing("lightgbm", hp, 42, src)
    fc = transfer.continue_on_hcm("lightgbm", hp, 42, pre, dst)
    for h in (1, 6, 24):
        assert fc.models[h].booster_.num_trees() > pre.models[h].booster_.num_trees()
    z = fc.predict_z(dst["val"])
    assert np.isfinite(z[:, [0, 5, 23]]).all()
