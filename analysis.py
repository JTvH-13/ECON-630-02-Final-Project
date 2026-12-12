"""Analysis helpers for the permit-market experiment.

Reads the per-session JSON files written by run_experiment.py and turns them
into tidy pandas tables, statistical tests and matplotlib figures. The
notebook (final-project.ipynb) calls these functions and holds the narrative.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from bots import TruthfulBot, ZIBot
from market import ALLOCATIONS, default_firms, run_session

ROOT = Path(__file__).resolve().parent
CAP = 72

TREATMENT_LABELS = {
    "T1_grandfathering": "T1 Grandfathering",
    "T3_inverted": "T3 Inverted",
    "T4_concentrated": "T4 Concentrated",
    "T5_efficient": "T5 Efficient (control)",
}
TREATMENT_ORDER = list(TREATMENT_LABELS)
MODEL_LABELS = {"haiku": "Haiku 5.5", "sonnet": "Sonnet 5.5"}
MODEL_ORDER = list(MODEL_LABELS)

# Validated categorical slots (dataviz reference palette, light mode).
COLORS = {"haiku": "#257de0", "sonnet": "#f47230"}
INK, INK_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_sessions(results_dir: Path | str = ROOT / "results") -> list[dict]:
    """All finished sessions (files in results/, not results/failed/)."""
    return [json.loads(p.read_text()) for p in sorted(Path(results_dir).glob("*.json"))]


def sessions_table(sessions: list[dict]) -> pd.DataFrame:
    """One row per session with the outcome measures."""
    rows = []
    for s in sessions:
        o, b = s["outcome"], s["benchmark"]
        prices = [r["price"] for r in s["market_rounds"] if r["price"] is not None]
        rows.append({
            "session_id": s["session_id"],
            "model": s["model_key"],
            "treatment": s["treatment"],
            "efficiency": o["efficiency"],
            "dwl": o["deadweight_loss"],
            "c_no_trade": o["c_no_trade"],
            "c_realized": o["c_realized"],
            "volume": o["total_volume"],
            "efficient_volume": efficient_volume(o["initial_holdings"], b["optimal_holdings"]),
            "rounds_with_trade": len(prices),
            "last_price": prices[-1] if prices else np.nan,
            "p_star": (b["p_star_low"] + b["p_star_high"]) / 2,
            "rejected_orders": o["n_rejected_orders"],
            "failed_decisions": o["n_failed_decisions"],
            "cost_usd": s.get("api_equivalent_cost_usd", 0.0),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["treatment"] = pd.Categorical(df["treatment"], TREATMENT_ORDER, ordered=True)
        df["model"] = pd.Categorical(df["model"], MODEL_ORDER, ordered=True)
    return df


def efficient_volume(initial: list[int], optimal: list[int]) -> int:
    """Minimum number of permits that must change hands to reach the optimum."""
    return sum(max(0, q0 - q) for q0, q in zip(initial, optimal))


def rounds_table(sessions: list[dict]) -> pd.DataFrame:
    rows = []
    for s in sessions:
        for r in s["market_rounds"]:
            rows.append({"session_id": s["session_id"], "model": s["model_key"],
                         "treatment": s["treatment"], "round": r["round"],
                         "price": r["price"], "volume": r["volume"]})
    return pd.DataFrame(rows)


def firms_table(sessions: list[dict]) -> pd.DataFrame:
    """One row per firm per session: holdings and who pays."""
    rows = []
    for s in sessions:
        o, b = s["outcome"], s["benchmark"]
        for i, f in enumerate(s["firms"]):
            rows.append({
                "session_id": s["session_id"], "model": s["model_key"], "treatment": s["treatment"],
                "firm": f["name"], "sector": f["sector"],
                "initial": o["initial_holdings"][i], "final": o["final_holdings"][i],
                "optimal": b["optimal_holdings"][i],
                "net_cash": o["cash"][i],
                "abatement_cost": o["firm_abatement_cost"][i],
                "total_cost": o["firm_total_cost"][i],
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Agent rationality
# --------------------------------------------------------------------------


def rationality_table(sessions: list[dict]) -> pd.DataFrame:
    """Per decision: how many order units were priced against the firm's own
    interest. Asks are matched lowest-first to the permits they would give up
    (each costing more than the last); bids highest-first to the permits they
    would add (each worth less). A unit is irrational if the ask is below its
    selling cost or the bid is above its value - it could only lose money."""
    firms = default_firms()
    rows = []
    for s in sessions:
        for d in s["decisions"]:
            f, h = firms[d["firm"]], d["holdings"]
            asks = sorted((o for o in d["orders"] if o["side"] == "sell"), key=lambda o: o["price"])
            bids = sorted((o for o in d["orders"] if o["side"] == "buy"), key=lambda o: -o["price"])
            ask_units = bad_asks = bid_units = bad_bids = 0
            k = 0
            for o in asks:
                for _ in range(max(0, int(o["qty"]))):
                    cost = f.cost_of_selling_permit(h - k)
                    ask_units += 1
                    bad_asks += o["price"] < cost and not math.isinf(cost)
                    k += 1
            k = 0
            for o in bids:
                for _ in range(max(0, int(o["qty"]))):
                    bid_units += 1
                    bad_bids += o["price"] > f.value_of_next_permit(h + k)
                    k += 1
            rows.append({
                "session_id": s["session_id"], "model": s["model_key"], "treatment": s["treatment"],
                "round": d["round"], "firm": d["firm"], "holdings": h,
                "no_decision": d["decision"] is None,
                "ask_units": ask_units, "bad_ask_units": bad_asks,
                "bid_units": bid_units, "bad_bid_units": bad_bids,
                "sits_out": not d["orders"],
                "only_buys": bool(bids) and not asks,
                "note": (d["decision"] or {}).get("note", ""),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Bot reference lines (same rounds and seeds as the LLM sessions)
# --------------------------------------------------------------------------


def bot_reference(rounds: int = 6, n_sessions: int = 20) -> pd.DataFrame:
    firms = default_firms()
    rows = []
    for t in TREATMENT_ORDER:
        alloc = ALLOCATIONS[t](firms, CAP)
        r = run_session(firms, CAP, alloc, [TruthfulBot() for _ in firms], rounds=rounds)
        rows.append({"bot": "truthful", "treatment": t, "efficiency": r.efficiency, "dwl": r.deadweight_loss})
        for s in range(n_sessions):
            z = run_session(firms, CAP, alloc, [ZIBot(seed=100 * s + i) for i in range(len(firms))],
                            rounds=rounds, seed=s)
            rows.append({"bot": "zero-intelligence", "treatment": t,
                         "efficiency": z.efficiency, "dwl": z.deadweight_loss})
    return pd.DataFrame(rows).groupby(["bot", "treatment"], as_index=False).mean(numeric_only=True)


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def mean_ci(x, level: float = 0.95, reps: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile-bootstrap confidence interval. Bootstrap rather than
    t-intervals: with small, skewed, bounded samples (efficiency lies in
    [0, 1]) a t-interval can run outside the possible range."""
    x = np.asarray([v for v in x if v is not None and not pd.isna(v)], dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    m = x.mean()
    if len(x) < 2:
        return (m, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(reps, len(x)), replace=True).mean(axis=1)
    a = (1 - level) / 2
    return (m, float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a)))


def summary_by_cell(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (m, t), g in df.groupby(["model", "treatment"], observed=True):
        eff, lo, hi = mean_ci(g["efficiency"])
        dwl, dlo, dhi = mean_ci(g["dwl"])
        out.append({
            "model": MODEL_LABELS[m], "treatment": TREATMENT_LABELS[t], "sessions": len(g),
            "efficiency": eff, "eff_ci_low": lo, "eff_ci_high": hi,
            "dwl_eur": dwl, "dwl_ci_low": dlo, "dwl_ci_high": dhi,
            "volume": g["volume"].mean(), "efficient_volume": g["efficient_volume"].iloc[0],
            "last_price": g["last_price"].mean(),
        })
    return pd.DataFrame(out)


def coase_tests(df: pd.DataFrame) -> pd.DataFrame:
    """H0 (Coase): allocation does not change outcomes. Tested within each
    model with Kruskal-Wallis (non-parametric, small n). Efficiency excludes T5,
    where it is undefined; deadweight loss uses every treatment."""
    rows = []
    for m, g in df.groupby("model", observed=True):
        for measure, sub in (("efficiency", g[g["treatment"] != "T5_efficient"]), ("dwl", g)):
            groups = [x[measure].dropna().to_numpy() for _, x in sub.groupby("treatment", observed=True)]
            groups = [x for x in groups if len(x)]
            if len(groups) < 2:
                continue
            pooled = np.concatenate(groups)
            if np.ptp(pooled) == 0:
                h, p = 0.0, 1.0      # all values identical: no evidence of a difference
            else:
                h, p = stats.kruskal(*groups)
            rows.append({"model": MODEL_LABELS[m], "measure": measure, "treatments": len(groups),
                         "n": len(pooled), "H": h, "p_value": p})
    return pd.DataFrame(rows)


def model_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """H3: Haiku vs Sonnet on the treatments both ran (Mann-Whitney U)."""
    rows = []
    for t, g in df.groupby("treatment", observed=True):
        a = g.loc[g["model"] == "haiku", "efficiency"].dropna()
        b = g.loc[g["model"] == "sonnet", "efficiency"].dropna()
        if len(a) and len(b):
            if np.ptp(np.concatenate([a, b])) == 0:
                u, p = len(a) * len(b) / 2, 1.0
            else:
                u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            rows.append({"treatment": TREATMENT_LABELS[t], "haiku_mean": a.mean(), "sonnet_mean": b.mean(),
                         "n_haiku": len(a), "n_sonnet": len(b), "U": u, "p_value": p})
    return pd.DataFrame(rows)


def ols_efficiency(df: pd.DataFrame):
    """OLS of efficiency on treatment dummies (T1 baseline) within each model,
    with HC3 robust standard errors. Returns {model: statsmodels result}."""
    import statsmodels.formula.api as smf

    out = {}
    d = df[df["treatment"] != "T5_efficient"].copy()
    d["treatment"] = d["treatment"].astype(str)
    for m, g in d.groupby("model", observed=True):
        if g["treatment"].nunique() >= 2 and len(g) > g["treatment"].nunique():
            out[MODEL_LABELS[m]] = smf.ols(
                "efficiency ~ C(treatment, Treatment('T1_grandfathering'))", data=g).fit(cov_type="HC3")
    return out


# --------------------------------------------------------------------------
# Figures (matplotlib; one idea per figure, recessive axes, direct labels)
# --------------------------------------------------------------------------


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_efficiency(df: pd.DataFrame, bots: pd.DataFrame):
    """Efficiency per session (dots) with cell mean and 95% CI, against the
    truthful and zero-intelligence bot references. T5 is omitted (undefined)."""
    import matplotlib.pyplot as plt

    treats = [t for t in TREATMENT_ORDER if t != "T5_efficient"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    offsets = {"haiku": -0.15, "sonnet": 0.15}
    rng = np.random.default_rng(0)
    for x, t in enumerate(treats):
        zi = bots.query("bot == 'zero-intelligence' and treatment == @t")["efficiency"]
        if len(zi):
            ax.hlines(zi.iloc[0] * 100, x - 0.4, x + 0.4, color=REF, linestyle=(0, (3, 2)), linewidth=1.5)
        ax.hlines(100, x - 0.4, x + 0.4, color=REF, linewidth=1.5)
        for m in MODEL_ORDER:
            g = df[(df["treatment"] == t) & (df["model"] == m)]["efficiency"].dropna() * 100
            if g.empty:
                continue
            xs = x + offsets[m] + rng.uniform(-0.04, 0.04, len(g))
            ax.scatter(xs, g, s=36, color=COLORS[m], alpha=0.55, edgecolor="white", linewidth=1, zorder=3)
            mean, lo, hi = mean_ci(g)
            if not np.isnan(lo):
                ax.vlines(x + offsets[m] + 0.09, lo, hi, color=COLORS[m], linewidth=2, zorder=3)
            ax.scatter([x + offsets[m] + 0.09], [mean], s=70, color=COLORS[m], marker="D",
                       edgecolor="white", linewidth=1.5, zorder=4)
    ax.set_xticks(range(len(treats)), [TREATMENT_LABELS[t] for t in treats])
    ax.set_ylabel("Share of possible savings captured (%)", color=INK)
    ax.set_ylim(-5, 108)
    _style(ax)
    ax.text(len(treats) - 0.55, 101.5, "Truthful bots", color=INK_2, fontsize=9, ha="right")
    handles = [plt.Line2D([], [], marker="D", linestyle="", color=COLORS[m], label=MODEL_LABELS[m])
               for m in MODEL_ORDER if m in set(df["model"].astype(str))]
    handles.append(plt.Line2D([], [], color=REF, linestyle=(0, (3, 2)), label="Zero-intelligence bots"))
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.set_title("Efficiency by starting allocation (dots = sessions, diamond = mean, bar = 95% bootstrap CI)",
                 loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    return fig


def fig_dwl(df: pd.DataFrame):
    """Deadweight loss (EUR above the least-cost total), every treatment incl. T5."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.2))
    offsets = {"haiku": -0.15, "sonnet": 0.15}
    for x, t in enumerate(TREATMENT_ORDER):
        for m in MODEL_ORDER:
            g = df[(df["treatment"] == t) & (df["model"] == m)]["dwl"]
            if g.empty:
                continue
            mean, lo, hi = mean_ci(g)
            ax.bar(x + offsets[m], mean, width=0.28, color=COLORS[m], label=MODEL_LABELS[m] if x == 0 else None)
            if not np.isnan(lo):
                ax.vlines(x + offsets[m], lo, hi, color=INK, linewidth=1.2)
    ax.set_xticks(range(len(TREATMENT_ORDER)), [TREATMENT_LABELS[t] for t in TREATMENT_ORDER])
    ax.set_ylabel("Cost above the €545 minimum (€)", color=INK)
    _style(ax)
    ax.legend(frameon=False)
    ax.set_title("Deadweight loss by starting allocation (mean, 95% bootstrap CI)", loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    return fig


def fig_prices(rounds_df: pd.DataFrame, p_low: float = 21.0, p_high: float = 22.0):
    """Mean clearing price by round, one panel per treatment, with the
    competitive price band. Rounds without trade are skipped, not zeroed."""
    import matplotlib.pyplot as plt

    treats = [t for t in TREATMENT_ORDER if t in set(rounds_df["treatment"])]
    n_rounds = int(rounds_df["round"].max())
    fig, axes = plt.subplots(1, len(treats), figsize=(3.2 * len(treats), 3.6), sharey=True, squeeze=False)
    seen = {}
    for ax, t in zip(axes[0], treats):
        ax.axhspan(p_low, p_high, color=REF, alpha=0.35, linewidth=0)
        ax.text(0.98, p_high + 1, "competitive price", color=INK_2, fontsize=8, ha="right",
                transform=ax.get_yaxis_transform())
        for m in MODEL_ORDER:
            g = rounds_df[(rounds_df["treatment"] == t) & (rounds_df["model"] == m)].dropna(subset=["price"])
            if g.empty:
                continue
            for _, sg in g.groupby("session_id"):
                ax.plot(sg["round"], sg["price"], color=COLORS[m], alpha=0.2, linewidth=1)
            mp = g.groupby("round")["price"].mean()
            seen[m] = ax.plot(mp.index, mp.values, color=COLORS[m], linewidth=2, marker="o", markersize=5,
                              label=MODEL_LABELS[m])[0]
        if rounds_df[(rounds_df["treatment"] == t)]["price"].notna().sum() == 0:
            ax.text(0.5, 0.5, "No trades", transform=ax.transAxes, ha="center", color=INK_2, fontsize=11)
        ax.set_xlim(0.7, n_rounds + 0.3)
        ax.set_xticks(range(1, n_rounds + 1))
        ax.set_title(TREATMENT_LABELS[t], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Round", color=INK_2)
        _style(ax)
    axes[0][0].set_ylabel("Clearing price (€)", color=INK)
    if seen:
        fig.legend(handles=[seen[m] for m in MODEL_ORDER if m in seen], frameon=False, fontsize=9,
                   loc="lower center", ncol=len(seen), bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def fig_holdings(firms_df: pd.DataFrame, model: str):
    """Initial, mean final and optimal permit holdings per firm, one panel per treatment."""
    import matplotlib.pyplot as plt

    d = firms_df[firms_df["model"] == model]
    treats = [t for t in TREATMENT_ORDER if t in set(d["treatment"])]
    if not treats:
        return None
    fig, axes = plt.subplots(1, len(treats), figsize=(3.4 * len(treats), 3.6), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], treats):
        g = d[d["treatment"] == t].groupby("firm", sort=True).mean(numeric_only=True)
        x = np.arange(len(g))
        ax.bar(x - 0.2, g["initial"], width=0.38, color=GRID, label="Start")
        ax.bar(x + 0.2, g["final"], width=0.38, color=COLORS[model], label="End (mean)")
        ax.scatter(x, g["optimal"], marker="_", s=260, color=INK, linewidths=2.5, label="Optimal", zorder=4)
        ax.set_xticks(x, [f.replace("Firm ", "") for f in g.index])
        ax.set_title(TREATMENT_LABELS[t], loc="left", fontsize=10, color=INK)
        _style(ax)
    axes[0][0].set_ylabel("Permits held", color=INK)
    axes[0][0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"{MODEL_LABELS[model]}: where the permits ended up", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    return fig


def who_pays(firms_df: pd.DataFrame) -> pd.DataFrame:
    """Mean total cost per firm (abatement + purchases - sales), per cell."""
    t = (firms_df.groupby(["model", "treatment", "firm"], observed=True)["total_cost"].mean()
         .unstack("firm").round(1))
    t.index = [f"{MODEL_LABELS[m]} / {TREATMENT_LABELS[tr]}" for m, tr in t.index]
    return t
