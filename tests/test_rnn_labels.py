"""Tên Seq2Seq theo cell + nhật ký lần chạy ở results/runs/ (góp ý review PR #11)."""
import pandas as pd
import pytest

from src.models.rnn_experiments import Spec
from src.models.rnn_labels import id_model, migrate, model_label, runs_log_of

HP = {"L": 24, "hidden": 64, "layers": 2, "dropout": 0.1, "lr": 1e-3, "batch_size": 256}


def test_labels_split_seq2seq_but_keep_run_id():
    assert model_label("direct", "gru") == "GRU" and model_label("seq2seq", "lstm") == "Seq2Seq-LSTM"
    assert id_model("seq2seq", "gru") == "Seq2Seq"
    a = Spec(arch="seq2seq", cell="lstm", hp=HP)
    b = Spec(arch="seq2seq", cell="gru", hp=HP)
    assert a.model_name == "Seq2Seq-LSTM" and b.model_name == "Seq2Seq-GRU"
    assert a.run_id("k").startswith("Seq2Seq_") and a.run_id("k") != b.run_id("k")   # run_id giữ quy ước cũ
    assert Spec(cell="gru", hp=HP).run_id("k").startswith("GRU_")


def _old_layout(res):
    (res / "preds").mkdir(parents=True)
    runs = pd.DataFrame({"run_id": ["Seq2Seq_a", "Seq2Seq_b", "GRU_c"], "eval_set": "test",
                         "model": ["Seq2Seq", "Seq2Seq", "GRU"], "arch": ["seq2seq", "seq2seq", "direct"],
                         "cell": ["lstm", "gru", "gru"], "MAE_h1": [3.0, 3.1, 3.2]})
    runs.to_csv(res / "rnn_runs.csv", index=False)
    pd.DataFrame({"run_id": ["Seq2Seq_a", "Seq2Seq_b", "GRU_c"], "model": ["Seq2Seq", "Seq2Seq", "GRU"],
                  "MAE": [3.0, 3.1, 3.2]}).to_csv(res / "rnn.csv", index=False)
    for rid, m in [("Seq2Seq_a", "Seq2Seq"), ("Seq2Seq_b", "Seq2Seq"), ("GRU_c", "GRU")]:
        pd.DataFrame({"model": [m, m], "y_pred": [1.0, 2.0]}).to_parquet(res / "preds" / f"{rid}__test.parquet")


def test_migrate_moves_log_and_renames(tmp_path):
    res = tmp_path / "results"
    _old_layout(res)
    assert runs_log_of(res) == res / "rnn_runs.csv"
    out = migrate(res, verbose=False)
    assert out == {"moved": True, "runs": 2, "rows": 2, "preds": 2}
    assert not (res / "rnn_runs.csv").exists() and runs_log_of(res) == res / "runs" / "rnn_runs.csv"
    runs = pd.read_csv(res / "runs" / "rnn_runs.csv")
    assert list(runs["model"]) == ["Seq2Seq-LSTM", "Seq2Seq-GRU", "GRU"]
    assert list(pd.read_csv(res / "rnn.csv")["model"]) == ["Seq2Seq-LSTM", "Seq2Seq-GRU", "GRU"]
    assert set(pd.read_parquet(res / "preds" / "Seq2Seq_b__test.parquet")["model"]) == {"Seq2Seq-GRU"}
    assert migrate(res, verbose=False) == {"moved": False, "runs": 0, "rows": 0, "preds": 0}   # chạy lại: không đổi gì


def test_migrate_refuses_two_logs(tmp_path):
    res = tmp_path / "results"
    _old_layout(res)
    (res / "runs").mkdir()
    (res / "runs" / "rnn_runs.csv").write_text("run_id\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        migrate(res, verbose=False)
