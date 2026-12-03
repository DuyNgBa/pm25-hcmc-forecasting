"""Kiểm tra phần chuẩn bị chạy chính thức GĐ2 (03/12/2026): nhãn chỉ đo thật (target_mask), 3 seed cho mọi nhóm,
chia việc cho 2 GPU, dấu vân tay đổi theo chính sách nhãn, gộp kết quả 2 tài khoản Kaggle. Không train."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.windows import make_windows
from src.models import rnn_merge
from src.models.provenance import hpo_fingerprint, train_fingerprint
from src.models.rnn_data import FastWindows
from src.models.rnn_experiments import GROUPS, PRETRAIN_STRATEGIES, load_rnn_config, shard_specs, specs_for

from test_rnn import H, L, toy_df          # cùng thư mục tests/


def test_target_real_masks_imputed_targets_only():
    ws = make_windows(toy_df(), ["pm25_z", "f1"], L=L, H=H)
    fa, fr = FastWindows([ws]), FastWindows([ws], target="real")
    idx = np.arange(len(fa))
    xa, ya, ma, _ = fa.get(idx)
    xr, yr, mr, _ = fr.get(idx)
    np.testing.assert_array_equal(xa, xr)                   # đầu vào không đổi
    assert len(fa) == len(fr)                               # tập gốc t không đổi -> n bằng persistence
    dropped = ma & ~mr
    assert dropped.sum() > 0 and not (mr & ~ma).any()       # chỉ bớt mục tiêu, không thêm
    # mọi mục tiêu bị bỏ đúng là giờ nội suy (hàng 120 của mỗi trạm trong toy_df)
    imputed_times = set(toy_df().loc[lambda d: d["is_imputed"] == 1, "time"])
    meta = ws.meta()
    for i, k in zip(*np.nonzero(dropped)):
        assert meta["time_origin"].iloc[i] + pd.Timedelta(hours=int(k) + 1) in imputed_times
    with pytest.raises(ValueError):
        FastWindows([ws], target="oops")


def test_target_mask_changes_train_and_hpo_fingerprints():
    rc = load_rnn_config()
    assert rc["target_mask"] == "real"
    old = {**rc, "target_mask": "all"}
    assert train_fingerprint(rc) != train_fingerprint(old)
    assert hpo_fingerprint(rc) != hpo_fingerprint(old)
    nokey = {k: v for k, v in rc.items() if k != "target_mask"}
    assert hpo_fingerprint(old) == hpo_fingerprint(nokey)  # mặc định "all" = dấu vân tay cũ


def test_three_seeds_in_every_group():
    rc = load_rnn_config()
    for g in GROUPS:
        sp = specs_for(g, rc, ("lstm",))
        assert sorted({s.seed for s in sp}) == [42, 43, 44], g
    n = sum(len(specs_for(g, rc, ("lstm",))) for g in GROUPS)
    assert n == 66


@pytest.mark.parametrize("n", [1, 2, 3])
def test_shards_partition_and_keep_pretrain_together(n):
    rc = load_rnn_config()
    allspecs = [s for g in GROUPS for s in specs_for(g, rc, ("lstm", "gru"))]
    parts = [shard_specs(allspecs, k, n) for k in range(n)]
    ids = [id(s) for p in parts for s in p]
    assert sorted(ids) == sorted(id(s) for s in allspecs)  # đủ, không trùng
    owner = {}
    for k, p in enumerate(parts):
        for s in p:
            if s.strategy in PRETRAIN_STRATEGIES:
                key = (s.arch, s.cell, s.seed)
                assert owner.setdefault(key, k) == k        # cùng checkpoint pretrain -> cùng GPU
    if n == 2:
        assert all(len(p) > len(allspecs) / 4 for p in parts)     # không lệch quá


def _fake_source(root, cell, data_fp="fp1", best_fp="fp1"):
    (root / "results" / "preds").mkdir(parents=True)
    (root / "configs").mkdir()
    runs = pd.DataFrame({"run_id": [f"{cell.upper()}_1", f"{cell.upper()}_2"], "eval_set": "test", "cell": cell,
                         "data_fp": data_fp})
    runs.to_csv(root / "results" / "rnn_runs.csv", index=False)
    tab = pd.DataFrame({"run_id": runs["run_id"], "eval_set": "test", "horizon": 1, "station": "ALL", "MAE": 1.0})
    tab.to_csv(root / "results" / "rnn.csv", index=False)
    (root / "results" / "preds" / f"{cell.upper()}_1__test.parquet").write_bytes(b"x")
    best = {"best": {cell: {"L": 48, "hidden": 64, "val_MAE": 7.0, "n_trials": 30, "data_fp": best_fp}}}
    (root / "configs" / "rnn.yaml").write_text(yaml.safe_dump(best), encoding="utf-8")
    return root


def _patch_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "results").mkdir(parents=True)
    (repo / "configs").mkdir()
    (repo / "configs" / "rnn.yaml").write_text("residual: true\n# chú thích giữ nguyên\nbest:\n  lstm: {L: 1}\nseeds: [42]\n",
                                                encoding="utf-8")
    pd.DataFrame({"run_id": ["OLD"], "eval_set": ["test"]}).to_csv(repo / "results" / "rnn_runs.csv", index=False)
    monkeypatch.setattr(rnn_merge, "ROOT", repo)
    monkeypatch.setattr(rnn_merge, "RES", repo / "results")
    monkeypatch.setattr(rnn_merge, "load_lock", lambda: {"data_fp": "fp1"})
    return repo


def test_merge_two_accounts(tmp_path, monkeypatch):
    repo = _patch_repo(tmp_path, monkeypatch)
    a = _fake_source(tmp_path / "a", "lstm")
    b = _fake_source(tmp_path / "b", "gru")
    monkeypatch.setattr("sys.argv", ["rnn_merge", str(a), str(b)])
    rnn_merge.main()
    assert not (repo / "results" / "rnn_runs.csv").exists()                           # không còn ở chỗ cũ
    runs = pd.read_csv(repo / "results" / "runs" / "rnn_runs.csv")
    assert set(runs["cell"]) == {"lstm", "gru"} and "OLD" not in set(runs["run_id"])
    assert len(pd.read_csv(repo / "results" / "rnn.csv")) == 4
    assert (repo / "results" / "preds" / "GRU_1__test.parquet").exists()
    text = (repo / "configs" / "rnn.yaml").read_text(encoding="utf-8")
    assert "# chú thích giữ nguyên" in text and "seeds: [42]" in text
    best = yaml.safe_load(text)["best"]
    assert set(best) == {"lstm", "gru"} and best["gru"]["data_fp"] == "fp1"
    assert list((repo / "results" / "archive").glob("before_merge_*/rnn_runs.csv"))   # bảng cũ được cất


def test_merge_refuses_mixed_data(tmp_path, monkeypatch):
    _patch_repo(tmp_path, monkeypatch)
    a = _fake_source(tmp_path / "a", "lstm")
    b = _fake_source(tmp_path / "b", "gru", data_fp="fp2", best_fp="fp2")
    monkeypatch.setattr("sys.argv", ["rnn_merge", str(a), str(b)])
    with pytest.raises(SystemExit):
        rnn_merge.main()
