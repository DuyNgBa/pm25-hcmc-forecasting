"""Kiểm tra phần tối ưu GĐ2 (03/12/2026): loss huber_ug, embedding trạm, dữ liệu phụ (aux) của FastWindows,
hp_for gộp hpo.fixed, S2_head dùng lr/epoch riêng, quy tắc chọn + ghi cấu hình của rnn_pilot.
Chỉ dùng dữ liệu tự tạo, mô hình rất nhỏ, CPU vài giây (không phải train thật)."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.data.windows import make_windows
from src.models.rnn import build_model
from src.models.rnn_data import FastWindows, batches, station_vocab
from src.models.rnn_experiments import Runner, Spec, hp_for, load_rnn_config
from src.models.rnn_pilot import COMBOS, apply_choice, choose, summarize
from src.models.train_rnn import TrainConfig, fit, loss_terms, predict_z, z_to_ug
from src.utils import ROOT, load_config

L, H = 12, 6
VOCAB = {("hcm", "s1"): 0, ("hcm", "s2"): 1, ("beijing", "b1"): 2}


def toy_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for k, s in enumerate(("s1", "s2")):
        t = pd.date_range("2021-01-01", periods=n, freq="h")
        pm = 20 + 5 * np.sin(np.arange(n) / 4) + rng.normal(0, 1, n) + 30 * k
        lp = np.log1p(pm)
        parts.append(pd.DataFrame({"city": "hcm", "station_id": s, "time": t, "pm25": pm, "is_imputed": 0,
                                   "pm25_z": (lp - lp.mean()) / lp.std(), "f1": rng.normal(size=n),
                                   "_mu": lp.mean(), "_sg": lp.std()}))
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def data():
    df = toy_df()
    ws = make_windows(df, ["pm25_z", "f1"], L=L, H=H)
    params = {"pm25": {"hcm": {s: {"mu": float(g["_mu"].iloc[0]), "sigma": float(g["_sg"].iloc[0])}
                               for s, g in df.groupby("station_id")}}}
    return ws, params


def test_aux_station_index_and_scaler(data):
    ws, params = data
    fw = FastWindows([ws], vocab=VOCAB, params=[params])
    meta = ws.meta()
    idx = np.arange(len(fw))
    aux = fw.get_aux(idx)
    assert (aux["s"] == meta["station_id"].map({"s1": 0, "s2": 1}).to_numpy()).all()
    mu = meta["station_id"].map(lambda s: params["pm25"]["hcm"][s]["mu"]).to_numpy()
    assert np.allclose(aux["mu"], mu)
    x, y, m, f, a = next(batches(fw, 16, aux=True))
    assert set(a) == {"s", "mu", "sg"} and a["s"].dtype == torch.int64 and len(a["s"]) == 16
    # mặc định (không aux) vẫn trả 4 phần tử như cũ
    assert len(next(batches(fw, 16))) == 4
    with pytest.raises(KeyError):
        FastWindows([ws], vocab={("hcm", "s1"): 0})


def test_station_vocab_fixed_18():
    v = station_vocab(load_config())
    assert len(v) == 18 and v[("hcm", "hcm_01")] == 0
    assert sorted(v.values()) == list(range(18))


def test_huber_ug_matches_manual(data):
    ws, params = data
    fw = FastWindows([ws], vocab=VOCAB, params=[params])
    x, y, m, f, a = next(batches(fw, 32, aux=True))
    pred = y + 0.3 * torch.randn_like(y)
    s_, n_ = loss_terms(pred, y, m, a, "huber_ug", 5.0)
    d = (z_to_ug(pred, a["mu"], a["sg"]) - z_to_ug(y, a["mu"], a["sg"])).abs()
    man = torch.where(d <= 5, 0.5 * d ** 2 / 5, d - 2.5)[m].sum()
    assert torch.isclose(s_, man) and n_ == m.sum()
    # µg/m³ khôi phục đúng
    p = params["pm25"]["hcm"]["s1"]
    assert torch.allclose(z_to_ug(torch.zeros(1, 1), torch.tensor([p["mu"]]), torch.tensor([p["sigma"]])),
                          torch.tensor([[np.expm1(p["mu"])]], dtype=torch.float32))
    # mse_log giữ nguyên như cũ
    s2, n2 = loss_terms(pred, y, m, a, "mse_log")
    assert torch.isclose(s2 / n2, ((pred - y) ** 2)[m].mean())
    with pytest.raises(ValueError):
        loss_terms(pred, y, m, {}, "huber_ug")


@pytest.mark.parametrize("arch", ["direct", "seq2seq"])
def test_station_embedding_model(arch, data):
    ws, params = data
    fw = FastWindows([ws], vocab=VOCAB, params=[params])
    m = build_model(arch, fw.n_features, H, "gru", 8, 1, 0.0, n_stations=len(VOCAB), emb_dim=4)
    x, y, mask, f, a = next(batches(fw, 8, aux=True))
    assert m(x, s=a["s"]).shape == (8, H)
    with pytest.raises(ValueError):
        m(x)
    hp = {id(p) for p in m.head_parameters()}
    assert all(id(p) in hp for p in m.emb.parameters())        # S2_head học được embedding
    # hai trạm khác nhau -> dự báo khác nhau khi cùng đầu vào
    out = m.eval()(x[:1].repeat(2, 1, 1), s=torch.tensor([0, 1]))
    assert not torch.allclose(out[0], out[1])
    m0 = build_model(arch, fw.n_features, H, "gru", 8, 1, 0.0)
    assert m0.emb is None and m0(x, s=a["s"]).shape == (8, H)  # không embedding: bỏ qua s


@pytest.mark.parametrize("loss,emb", COMBOS)
def test_fit_all_combos(loss, emb, data):
    ws, params = data
    fw = FastWindows([ws], vocab=VOCAB, params=[params])
    torch.manual_seed(0)
    model = build_model("direct", fw.n_features, H, "lstm", 8, 1, 0.0, n_stations=len(VOCAB) if emb else 0,
                        emb_dim=emb)
    res = fit(model, fw, fw, TrainConfig(lr=3e-3, max_epochs=3, patience=5, verbose=False, loss=loss,
                                         weight_decay=1e-4), "cpu", seed=1)
    assert np.isfinite(res["best_val_loss"]) and res["epochs_run"] == 3
    assert predict_z(model, fw, "cpu").shape == (len(fw), H)


def test_hp_for_merges_fixed_then_best():
    rc = {"defaults": {"L": 48, "lr": 1e-3, "loss": "mse_log", "station_emb": 0, "weight_decay": 1e-5},
          "hpo": {"fixed": {"gru": {"loss": "huber_ug", "station_emb": 4}}},
          "best": {"gru": {"L": 12, "weight_decay": 1e-4, "val_MAE": 7.0}}}
    hp = hp_for(rc, "gru")
    assert hp == {"L": 12, "lr": 1e-3, "loss": "huber_ug", "station_emb": 4, "weight_decay": 1e-4}
    assert hp_for(rc, "lstm")["loss"] == "mse_log"


def _opt_rcfg():
    """Cấu hình kiểu bản tối ưu (có head_lr_mult, hpo.fixed), dựng từ configs/rnn.yaml hiện tại (cũ hay mới đều được)."""
    rc = load_rnn_config()
    rc["defaults"] = {**rc["defaults"], "weight_decay": 1e-5, "loss": "mse_log", "station_emb": 0}
    rc["finetune"] = {**rc["finetune"], "head_lr_mult": 1.0, "head_max_epochs": 100}
    return rc


def test_old_config_reproduces_old_hp():
    """Cấu hình KHÔNG có khoá mới (bản 9e7cce8) -> hp_for, train_config giống hệt trước khi tối ưu."""
    rc = load_rnn_config()
    for k in ("weight_decay", "loss", "station_emb"):
        rc["defaults"].pop(k, None)
    rc["finetune"].pop("head_lr_mult", None)
    rc["finetune"].pop("head_max_epochs", None)
    (rc.get("hpo") or {}).pop("fixed", None)
    hp = hp_for(rc, "lstm")
    assert not {"weight_decay", "loss", "station_emb"} & set(hp)
    r = Runner.__new__(Runner)
    r.rcfg, r.verbose = rc, False
    tc = r.train_config(Spec(cell="lstm", hp=hp))
    assert tc.loss == "mse_log" and tc.weight_decay == rc["train"]["weight_decay"]
    ft = rc["finetune"]
    assert ft.get("head_lr_mult", ft["lr_mult"]) == ft["lr_mult"] and ft.get("head_max_epochs") is None


def test_train_config_uses_hp_and_head_epochs():
    r = Runner.__new__(Runner)                     # không dựng dữ liệu
    r.rcfg, r.verbose = _opt_rcfg(), False
    sp = Spec(cell="lstm", hp={"lr": 1e-3, "batch_size": 256, "weight_decay": 3e-4, "loss": "huber_ug"})
    tc = r.train_config(sp)
    assert tc.weight_decay == 3e-4 and tc.loss == "huber_ug" and tc.max_epochs == r.rcfg["train"]["max_epochs"]
    ft = r.rcfg["finetune"]
    th = r.train_config(sp, "train", ft["head_lr_mult"], max_epochs=ft["head_max_epochs"])
    assert th.max_epochs == 100 and np.isclose(th.lr, 1e-3 * ft["head_lr_mult"])
    old = r.train_config(Spec(cell="lstm", hp={"lr": 1e-3, "batch_size": 256}))
    assert old.loss == "mse_log" and old.weight_decay == r.rcfg["train"]["weight_decay"]


def _pilot_rows(scores: dict):
    rows = []
    for (cell, loss, emb), base in scores.items():
        for k, s in enumerate((42, 43, 44)):
            rows.append({"cell": cell, "loss": loss, "station_emb": emb, "seed": s, "val_MAE_h1": 3.0,
                         "val_MAE_h6": base + 0.01 * k, "val_MAE_h24": base + 0.01 * k,
                         "val_MAE_avg24": base, "best_epoch": 10, "data_fp": "x"})
    return pd.DataFrame(rows)


def test_pilot_choose_rule():
    sc = {("gru", "mse_log", 0): 7.00, ("gru", "huber_ug", 0): 6.95, ("gru", "mse_log", 4): 6.80,
          ("gru", "huber_ug", 4): 6.75,
          ("lstm", "mse_log", 0): 7.00, ("lstm", "huber_ug", 0): 6.95, ("lstm", "mse_log", 4): 6.97,
          ("lstm", "huber_ug", 4): 6.93}
    ch = choose(summarize(_pilot_rows(sc), 3))
    # gru: tốt nhất 6.76 (huber/4); mse_log/4 = 6.81 nằm trong 0.10 và đơn giản hơn -> chọn mse_log/4
    assert (ch["gru"]["loss"], ch["gru"]["station_emb"]) == ("mse_log", 4)
    # lstm: mọi tổ hợp trong 0.10 so với cách cũ -> giữ cách cũ
    assert (ch["lstm"]["loss"], ch["lstm"]["station_emb"]) == ("mse_log", 0)
    part = _pilot_rows({k: v for k, v in sc.items() if k[0] == "gru"}).iloc[:-1]   # thiếu 1 seed
    assert "error" in choose(summarize(part, 3))["gru"]


def test_pilot_apply_rewrites_only_fixed(tmp_path):
    p = tmp_path / "rnn.yaml"
    text = (ROOT / "configs" / "rnn.yaml").read_text(encoding="utf-8")
    if "\n  fixed:" not in text:                  # cấu hình cũ: thêm khối fixed ở cuối như bản tối ưu
        text = text.rstrip("\n") + ("\n  fixed:\n    lstm:\n      loss: mse_log\n      station_emb: 0\n"
                                    "    gru:\n      loss: mse_log\n      station_emb: 0\n")
    p.write_text(text, encoding="utf-8")
    before = yaml.safe_load(p.read_text(encoding="utf-8"))
    apply_choice({"gru": {"loss": "huber_ug", "station_emb": 4}, "lstm": {"error": "x"}}, p)
    after = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert after["hpo"]["fixed"]["gru"] == {"loss": "huber_ug", "station_emb": 4}
    assert after["hpo"]["fixed"]["lstm"] == before["hpo"]["fixed"]["lstm"]
    after["hpo"]["fixed"] = before["hpo"]["fixed"]
    assert after == before                                  # phần còn lại không đổi
    assert "# Cấu hình LSTM / GRU" in p.read_text(encoding="utf-8")   # giữ chú thích


def test_merge_takes_best_only_from_source_that_ran_cell(tmp_path):
    from src.models.rnn_merge import best_for_cells, write_best
    (tmp_path / "configs").mkdir()
    shutil.copy(ROOT / "configs" / "rnn.yaml", tmp_path / "configs" / "rnn.yaml")
    rc = yaml.safe_load((tmp_path / "configs" / "rnn.yaml").read_text(encoding="utf-8"))
    assert set(best_for_cells(tmp_path, ["gru"])) == {"gru"}              # bỏ best.lstm cũ của nguồn GRU
    assert best_for_cells(tmp_path, []) == {}
    new = {"lstm": {**rc["best"]["lstm"], "L": 12}, "gru": rc["best"]["gru"]}
    write_best(new, tmp_path / "configs" / "rnn.yaml")
    raw = (tmp_path / "configs" / "rnn.yaml").read_bytes()
    after = yaml.safe_load(raw.decode("utf-8"))
    assert after["best"]["lstm"]["L"] == 12 and after["hpo"] == rc["hpo"] and after["seeds"] == rc["seeds"]
    src_crlf = b"\r\n" in (ROOT / "configs" / "rnn.yaml").read_bytes()
    assert (b"\r\n" in raw) == src_crlf                                   # giữ kiểu xuống dòng
