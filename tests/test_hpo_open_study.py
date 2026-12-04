"""2 worker HPO cùng mở một file Optuna SQLite mới: không được lỗi "table studies already exists" (lỗi Kaggle 03/12)."""
import subprocess
import sys

from src.utils import ROOT

CODE = ("import sys; from pathlib import Path; from src.models.hpo_rnn import open_study; "
        "s = open_study(Path(sys.argv[1]), 'demo', seed=int(sys.argv[2])); "
        "s.optimize(lambda t: t.suggest_float('x', 0, 1), n_trials=2)")


def test_open_study_concurrent(tmp_path):
    for rnd in range(3):
        db = tmp_path / f"s{rnd}.db"
        procs = [subprocess.Popen([sys.executable, "-c", CODE, str(db), str(42 + k)], cwd=ROOT,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for k in range(4)]
        outs = [(p.wait(timeout=180), p.stdout.read()) for p in procs]
        for code, out in outs:
            assert code == 0, out[-2000:]
        import optuna
        study = optuna.load_study(study_name="demo", storage=f"sqlite:///{db.as_posix()}")
        assert len(study.trials) == 8
        assert not (tmp_path / f"s{rnd}.db.lock").exists()
