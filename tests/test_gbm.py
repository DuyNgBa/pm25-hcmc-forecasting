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
