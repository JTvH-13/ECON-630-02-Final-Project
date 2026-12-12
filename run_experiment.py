"""Run the experiment: model arms x allocation treatments x sessions.

Every finished session is saved as one JSON file in results/. Re-running the
command skips sessions that already exist, so an interrupted run resumes where
it stopped. A budget (API-equivalent USD, as reported per call) stops the run
cleanly before it is exceeded.

Examples
--------
    python3 run_experiment.py --list               # show the plan, run nothing
    python3 run_experiment.py --pilot              # one session per cell
    python3 run_experiment.py --budget 3           # full design, stop near $3
    python3 run_experiment.py --backend mock       # no LLM calls (plumbing test)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from llm_agent import (AnthropicBackend, ClaudeCodeBackend, LLMTrader, MockBackend)
from market import ALLOCATIONS, default_firms, run_session

ROOT = Path(__file__).resolve().parent
CAP = 72
ROUNDS = 6

MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}

# The recommended design agreed on 2026-12-12 (see PROJECT_STATUS.md).
DESIGN = [
    # (model, treatment, sessions)
    ("haiku", "T1_grandfathering", 8),
    ("haiku", "T3_inverted", 8),
    ("haiku", "T4_concentrated", 8),
    ("haiku", "T5_efficient", 8),
    ("sonnet", "T1_grandfathering", 6),
    ("sonnet", "T4_concentrated", 6),
]

# Rough API-equivalent cost per call from the dry runs, used only to decide
# whether the next session still fits inside the budget.
EST_COST_PER_CALL = {"haiku": 0.0009, "sonnet": 0.0100}

FAIL_SHARE_LIMIT = 0.2   # a session with more failed decisions than this is not kept


@dataclass(frozen=True)
class Job:
    model: str
    treatment: str
    index: int

    @property
    def sid(self) -> str:
        return f"{self.model}__{self.treatment}__s{self.index:02d}"

    @property
    def seed(self) -> int:
        return self.index   # same seeds in every cell, so cells differ only by design


def all_jobs(pilot: bool = False) -> list[Job]:
    return [Job(m, t, i) for m, t, n in DESIGN for i in range(1 if pilot else n)]


def make_backend(kind: str, model_key: str):
    model = MODELS[model_key]
    if kind == "claude-code":
        return ClaudeCodeBackend(model=model, effort="low")
    if kind == "api":
        return AnthropicBackend(model=model, effort="low")
    if kind == "mock":
        b = MockBackend()
        b.model = f"mock:{model}"
        return b
    raise ValueError(kind)


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "*.py"], cwd=ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out.stdout.strip() + ("+uncommitted" if dirty else "")
    except Exception:
        return None


def session_cost(record: dict) -> float:
    return sum(
        (a.get("meta") or {}).get("total_cost_usd") or 0.0
        for d in record.get("decisions", []) for a in d["attempts"]
    )


def run_job(job: Job, backend_kind: str, rounds: int, out_dir: Path) -> dict:
    firms = default_firms()
    alloc = ALLOCATIONS[job.treatment](firms, CAP)
    traders = [LLMTrader(make_backend(backend_kind, job.model), clarify=True) for _ in firms]
    started = time.time()
    r = run_session(firms, CAP, alloc, traders, rounds=rounds, seed=job.seed,
                    treatment=job.treatment, parallel=True)
    decisions = [entry for t in traders for entry in t.log]
    n_failed = sum(d["decision"] is None for d in decisions)
    b = r.benchmark
    record = {
        "session_id": job.sid,
        "model_key": job.model,
        "model": MODELS[job.model],
        "backend": backend_kind,
        "treatment": job.treatment,
        "session_index": job.index,
        "seed": job.seed,
        "rounds": rounds,
        "cap": CAP,
        "clarify": True,
        "framing": "ets",
        "code_version": git_commit(),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "duration_s": round(time.time() - started, 1),
        "firms": [{"name": f.name, "sector": f.sector, "baseline": f.baseline,
                   "mac_slope": f.mac[0]} for f in firms],
        "benchmark": {"c_min": b.c_min, "p_star_low": b.p_star_low, "p_star_high": b.p_star_high,
                      "optimal_holdings": b.optimal_holdings},
        "outcome": {
            "initial_holdings": r.initial_holdings,
            "final_holdings": r.final_holdings,
            "cash": r.cash,
            "c_no_trade": r.c_no_trade,
            "c_realized": r.c_realized,
            "efficiency": r.efficiency,
            "deadweight_loss": r.deadweight_loss,
            "total_volume": r.total_volume,
            "firm_abatement_cost": r.firm_abatement_cost,
            "firm_total_cost": r.firm_total_cost,
            "n_rejected_orders": r.n_rejected,
            "n_failed_decisions": n_failed,
        },
        "market_rounds": [
            {"round": i + 1, "price": c.price, "volume": c.volume, "fills": c.fills,
             "accepted": [o.__dict__ for o in c.accepted],
             "rejected": [{"order": o.__dict__, "reason": why} for o, why in c.rejected]}
            for i, c in enumerate(r.rounds)
        ],
        "decisions": decisions,
    }
    record["api_equivalent_cost_usd"] = round(session_cost(record), 4)

    failed = n_failed > FAIL_SHARE_LIMIT * len(decisions)
    target = (out_dir / "failed" if failed else out_dir) / f"{job.sid}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, default=str))
    os.replace(tmp, target)    # atomic: a file in results/ is always a complete session
    record["_failed"] = failed
    return record


def load_done(out_dir: Path) -> dict[str, dict]:
    done = {}
    for p in sorted(out_dir.glob("*.json")):
        try:
            done[p.stem] = json.loads(p.read_text())
        except json.JSONDecodeError:
            print(f"  ! ignoring unreadable {p.name}")
    return done


def summarize(out_dir: Path) -> None:
    done = load_done(out_dir)
    if not done:
        print("No finished sessions yet.")
        return
    print(f"\n{'cell':34} {'done':>5} {'mean eff':>9} {'mean DWL':>9} {'volume':>7} {'cost $':>7}")
    for m, t, n in DESIGN:
        rs = [d for d in done.values() if d["model_key"] == m and d["treatment"] == t]
        if not rs:
            continue
        effs = [d["outcome"]["efficiency"] for d in rs if d["outcome"]["efficiency"] is not None]
        eff = f"{sum(effs) / len(effs):.1%}" if effs else "n/a"
        dwl = sum(d["outcome"]["deadweight_loss"] for d in rs) / len(rs)
        vol = sum(d["outcome"]["total_volume"] for d in rs) / len(rs)
        cost = sum(d["api_equivalent_cost_usd"] for d in rs)
        print(f"{m + ' / ' + t:34} {len(rs):>2}/{n:<2} {eff:>9} {dwl:>9.1f} {vol:>7.1f} {cost:>7.2f}")
    total = sum(d["api_equivalent_cost_usd"] for d in done.values())
    print(f"\nTotal API-equivalent cost of finished sessions: ${total:.2f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["claude-code", "api", "mock"], default="claude-code")
    ap.add_argument("--pilot", action="store_true", help="only the first session of each cell")
    ap.add_argument("--budget", type=float, default=None,
                    help="stop before API-equivalent USD (incl. earlier sessions) would exceed this")
    ap.add_argument("--concurrency", type=int, default=2, help="sessions run at the same time")
    ap.add_argument("--max-sessions", type=int, default=None, help="run at most this many new sessions")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--list", action="store_true", help="show what would run, then exit")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    done = load_done(args.out)
    todo = [j for j in all_jobs(args.pilot) if j.sid not in done]
    if args.max_sessions is not None:
        todo = todo[: args.max_sessions]

    spent = sum(d["api_equivalent_cost_usd"] for d in done.values())
    est = sum(EST_COST_PER_CALL[j.model] * 6 * args.rounds for j in todo)
    print(f"{len(done)} sessions finished, {len(todo)} to run "
          f"(~{len(todo) * 6 * args.rounds} LLM calls, est. ${est:.2f}; spent so far ${spent:.2f}).")
    if args.list:
        for j in todo:
            print("  ", j.sid)
        return 0
    if not todo:
        summarize(args.out)
        return 0

    lock = threading.Lock()
    state = {"spent": spent, "reserved": 0.0, "stop": None, "ran": 0}

    def worker(job: Job):
        est_job = EST_COST_PER_CALL[job.model] * 6 * args.rounds
        with lock:
            if state["stop"]:
                return
            if args.budget is not None and state["spent"] + state["reserved"] + est_job > args.budget:
                state["stop"] = f"budget ${args.budget:.2f} reached"
                return
            state["reserved"] += est_job
        print(f"-> start  {job.sid}", flush=True)
        try:
            rec = run_job(job, args.backend, args.rounds, args.out)
        except Exception as e:   # keep going with other sessions; nothing is saved for this one
            with lock:
                state["reserved"] -= est_job
                state["stop"] = f"{job.sid} crashed: {e!r}"
            print(f"!! {job.sid} crashed: {e!r}", flush=True)
            return
        with lock:
            state["reserved"] -= est_job
            state["spent"] += rec["api_equivalent_cost_usd"]
            state["ran"] += 1
            if rec["_failed"]:
                state["stop"] = (f"{job.sid}: {rec['outcome']['n_failed_decisions']} failed decisions "
                                 f"(usage limit or backend problem?) - saved to failed/")
        o = rec["outcome"]
        eff = "n/a" if o["efficiency"] is None else f"{o['efficiency']:.1%}"
        print(f"<- done   {job.sid}: efficiency {eff}, DWL {o['deadweight_loss']:.0f}, "
              f"volume {o['total_volume']}, {rec['duration_s']:.0f}s, "
              f"${rec['api_equivalent_cost_usd']:.3f}", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(worker, todo))
    except KeyboardInterrupt:
        print("\nInterrupted: finished sessions are saved; re-run the same command to resume.")
        return 130

    if state["stop"]:
        print(f"\nStopped early: {state['stop']}. Re-run the same command to resume.")
    summarize(args.out)
    return 1 if state["stop"] and "crashed" in state["stop"] else 0


if __name__ == "__main__":
    sys.exit(main())
