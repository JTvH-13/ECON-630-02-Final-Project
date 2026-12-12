import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_experiment as rx  # noqa: E402


def test_design_size():
    assert len(rx.all_jobs()) == 44 and len(rx.all_jobs(pilot=True)) == 6
    assert sum(6 * rx.ROUNDS for _ in rx.all_jobs()) == 1584


def test_mock_pilot_then_resume(tmp_path):
    assert rx.main(["--backend", "mock", "--pilot", "--out", str(tmp_path)]) == 0
    files = sorted(tmp_path.glob("*.json"))
    assert len(files) == 6
    rec = json.loads(files[0].read_text())
    assert rec["outcome"]["n_failed_decisions"] == 0
    assert len(rec["decisions"]) == 6 * rx.ROUNDS and len(rec["market_rounds"]) == rx.ROUNDS
    assert rec["clarify"] is True and rec["benchmark"]["c_min"] == 545.0
    # resume: nothing left to do in the pilot, nothing re-run
    mtimes = [f.stat().st_mtime for f in files]
    assert rx.main(["--backend", "mock", "--pilot", "--out", str(tmp_path)]) == 0
    assert [f.stat().st_mtime for f in files] == mtimes


def test_max_sessions_and_budget(tmp_path):
    rx.main(["--backend", "mock", "--max-sessions", "2", "--out", str(tmp_path)])
    assert len(list(tmp_path.glob("*.json"))) == 2
    # a budget below one session's estimate starts nothing new
    rx.main(["--backend", "mock", "--budget", "0.001", "--out", str(tmp_path)])
    assert len(list(tmp_path.glob("*.json"))) == 2
