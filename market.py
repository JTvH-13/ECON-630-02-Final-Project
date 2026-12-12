"""Cap-and-trade permit market engine (no LLM code lives here).

Economic environment
--------------------
* Each firm i has baseline emissions e_i and a step marginal abatement cost
  (MAC) schedule: abating its k-th unit costs ``mac[k-1]`` (non-decreasing).
* The regulator issues Q = sum(e_i) - A permits. One permit covers one unit of
  emissions.
* Firms trade permits for R rounds in a uniform-price sealed-bid call market.
* After trading, every firm automatically abates its cheapest units to cover
  any shortfall (e_i - q_i). Emissions therefore always equal the cap; the only
  thing trading can change is *what it costs* to reach the cap.

Benchmarks
----------
* C_no_trade : total abatement cost if firms comply with their initial permits.
* C_min      : least-cost way to abate A units (solved exactly by pooling all
               abatement units and taking the cheapest A; checked against an LP).
* p*         : competitive permit price = MAC of the marginal abatement unit.

Efficiency = (C_no_trade - C_realized) / (C_no_trade - C_min)
"""

from __future__ import annotations

import math
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

# --------------------------------------------------------------------------
# Firms and costs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Firm:
    name: str
    sector: str
    baseline: int            # e_i, baseline emissions (units)
    mac: tuple[float, ...]   # cost of the 1st, 2nd, ... abatement unit

    def __post_init__(self):
        if len(self.mac) != self.baseline:
            raise ValueError(f"{self.name}: need one MAC step per baseline unit")
        if any(b < a for a, b in zip(self.mac, self.mac[1:])):
            raise ValueError(f"{self.name}: MAC schedule must be non-decreasing")

    def required_abatement(self, permits: int) -> int:
        return max(0, self.baseline - permits)

    def abatement_cost(self, permits: int) -> float:
        """Cost of complying while holding ``permits`` permits."""
        return float(sum(self.mac[: self.required_abatement(permits)]))

    def value_of_next_permit(self, permits: int) -> float:
        """Abatement cost saved by buying one more permit (max willingness to pay)."""
        a = self.required_abatement(permits)
        return float(self.mac[a - 1]) if a > 0 else 0.0

    def cost_of_selling_permit(self, permits: int) -> float:
        """Extra abatement cost from selling one permit (min acceptable price)."""
        if permits <= 0:
            return math.inf          # nothing to sell
        a = self.required_abatement(permits)
        if permits > self.baseline:  # surplus permit: worthless to this firm
            return 0.0
        return float(self.mac[a])    # must now abate the (a+1)-th unit


def linear_mac_firm(name: str, sector: str, baseline: int, slope: float) -> Firm:
    """Firm whose k-th abatement unit costs ``slope * k``."""
    return Firm(name, sector, baseline, tuple(slope * k for k in range(1, baseline + 1)))


def default_firms() -> list[Firm]:
    """Six stylized EU ETS installations (EUR per tonne-unit). Heterogeneous
    baselines make grandfathering differ from an equal split; heterogeneous
    slopes create gains from trade."""
    return [
        linear_mac_firm("Firm A", "power generation", 30, 1.0),
        linear_mac_firm("Firm B", "steel",            25, 4.0),
        linear_mac_firm("Firm C", "cement",           20, 8.0),
        linear_mac_firm("Firm D", "chemicals",        20, 3.0),
        linear_mac_firm("Firm E", "oil refining",     15, 6.0),
        linear_mac_firm("Firm F", "pulp and paper",   10, 2.0),
    ]


def total_abatement_cost(firms: list[Firm], holdings: list[int]) -> float:
    return sum(f.abatement_cost(q) for f, q in zip(firms, holdings))


# --------------------------------------------------------------------------
# Exact benchmark
# --------------------------------------------------------------------------


@dataclass
class Benchmark:
    cap: int
    required_abatement: int
    c_min: float
    optimal_abatement: list[int]   # a_i*
    optimal_holdings: list[int]    # q_i* = e_i - a_i*
    p_star_low: float              # competitive price interval
    p_star_high: float

    @property
    def p_star(self) -> float:
        return (self.p_star_low + self.p_star_high) / 2


def solve_benchmark(firms: list[Firm], cap: int) -> Benchmark:
    """Least-cost abatement: pool every abatement unit and take the cheapest A.
    Greedy is exactly optimal because each firm's cost is separable and convex
    (non-decreasing MAC steps), so the cheapest-A pool is always feasible."""
    total_baseline = sum(f.baseline for f in firms)
    A = total_baseline - cap
    if not 0 <= A <= total_baseline:
        raise ValueError("cap must be between 0 and total baseline emissions")

    units = sorted(
        ((cost, i) for i, f in enumerate(firms) for cost in f.mac),
        key=lambda t: t[0],
    )
    taken, rest = units[:A], units[A:]
    abatement = [0] * len(firms)
    for _, i in taken:
        abatement[i] += 1
    c_min = float(sum(cost for cost, _ in taken))

    # Any price between the last unit abated and the first unit not abated
    # supports this allocation as a competitive equilibrium.
    p_low = taken[-1][0] if taken else 0.0
    p_high = rest[0][0] if rest else p_low
    return Benchmark(
        cap=cap,
        required_abatement=A,
        c_min=c_min,
        optimal_abatement=abatement,
        optimal_holdings=[f.baseline - a for f, a in zip(firms, abatement)],
        p_star_low=float(p_low),
        p_star_high=float(p_high),
    )


def solve_benchmark_lp(firms: list[Firm], cap: int) -> float:
    """Independent check of C_min with a linear program (scipy)."""
    from scipy.optimize import linprog

    costs = [c for f in firms for c in f.mac]
    A = sum(f.baseline for f in firms) - cap
    res = linprog(
        c=costs,
        A_eq=[[1.0] * len(costs)],
        b_eq=[A],
        bounds=[(0, 1)] * len(costs),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(res.message)
    return float(res.fun)


# --------------------------------------------------------------------------
# Initial allocations (the treatment variable). All sum exactly to the cap.
# --------------------------------------------------------------------------


def _apportion(weights: list[float], total: int) -> list[int]:
    """Largest-remainder rounding of ``total`` in proportion to ``weights``."""
    s = sum(weights)
    raw = [w / s * total for w in weights]
    out = [math.floor(x) for x in raw]
    order = sorted(range(len(raw)), key=lambda i: (raw[i] - out[i], -i), reverse=True)
    for i in order[: total - sum(out)]:
        out[i] += 1
    return out


def alloc_grandfathering(firms: list[Firm], cap: int) -> list[int]:
    """T1: proportional to baseline (historical) emissions."""
    return _apportion([f.baseline for f in firms], cap)


def alloc_equal(firms: list[Firm], cap: int) -> list[int]:
    """T2: equal split."""
    return _apportion([1.0] * len(firms), cap)


def alloc_inverted(firms: list[Firm], cap: int) -> list[int]:
    """T3: permits proportional to 1/MAC slope, so the *cheapest* abaters get
    the most permits: the opposite of where they belong."""
    slopes = [f.mac[0] for f in firms]
    return _apportion([1.0 / s for s in slopes], cap)


def alloc_concentrated(firms: list[Firm], cap: int, dominant: int = 0,
                       share: float = 0.5) -> list[int]:
    """T4: one firm receives ``share`` of the cap; the rest split equally.
    Tests Hahn (1984) market power."""
    big = round(cap * share)
    rest = _apportion([1.0] * (len(firms) - 1), cap - big)
    rest.insert(dominant, big)
    return rest


def alloc_efficient(firms: list[Firm], cap: int) -> list[int]:
    """T5 (control): already the cost-minimizing allocation; no gains from trade."""
    return solve_benchmark(firms, cap).optimal_holdings


ALLOCATIONS = {
    "T1_grandfathering": alloc_grandfathering,
    "T2_equal": alloc_equal,
    "T3_inverted": alloc_inverted,
    "T4_concentrated": alloc_concentrated,
    "T5_efficient": alloc_efficient,
}


# --------------------------------------------------------------------------
# Orders and the uniform-price call market
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Order:
    firm: int
    side: str        # "buy" or "sell"
    qty: int
    price: float     # limit price per permit


@dataclass
class ClearingResult:
    price: float | None                 # None if nothing traded
    volume: int
    fills: dict[int, int]               # firm -> net permits (+bought / -sold)
    accepted: list[Order]
    rejected: list[tuple[Order, str]]   # order, reason


def validate_orders(orders: list[Order], holdings: list[int]) -> tuple[list[Order], list[tuple[Order, str]]]:
    """Apply market rules. Rejections are logged, never silently fixed."""
    accepted, rejected = [], []
    sell_total: dict[int, int] = {}
    for o in orders:
        if o.side not in ("buy", "sell"):
            rejected.append((o, "unknown side"))
        elif not isinstance(o.qty, int) or isinstance(o.qty, bool) or o.qty <= 0:
            rejected.append((o, "quantity must be a positive integer"))
        elif not (isinstance(o.price, (int, float)) and math.isfinite(o.price) and o.price >= 0):
            rejected.append((o, "price must be a finite number >= 0"))
        elif o.side == "sell" and sell_total.get(o.firm, 0) + o.qty > holdings[o.firm]:
            rejected.append((o, "no short selling: sell quantity exceeds holdings"))
        else:
            if o.side == "sell":
                sell_total[o.firm] = sell_total.get(o.firm, 0) + o.qty
            accepted.append(o)

    # A firm may not bid at or above its own ask (it would trade with itself).
    final, by_firm = [], {}
    for o in accepted:
        by_firm.setdefault(o.firm, []).append(o)
    for firm, os_ in by_firm.items():
        buys = [o.price for o in os_ if o.side == "buy"]
        sells = [o.price for o in os_ if o.side == "sell"]
        if buys and sells and max(buys) >= min(sells):
            rejected.extend((o, "own bid >= own ask (self-crossing)") for o in os_)
        else:
            final.extend(os_)
    return final, rejected


def clear_market(orders: list[Order], holdings: list[int], rng: random.Random) -> ClearingResult:
    """Uniform-price call auction.

    Orders are split into single-permit units. Bids are sorted high-to-low,
    asks low-to-high (random tie-breaking via ``rng``). Volume k is the largest
    k with bid_k >= ask_k. The single clearing price is the midpoint of the
    interval of prices that clears exactly k units:
        [max(ask_k, bid_{k+1}), min(bid_k, ask_{k+1})].
    """
    accepted, rejected = validate_orders(orders, holdings)

    bids = [(o.price, o.firm) for o in accepted if o.side == "buy" for _ in range(o.qty)]
    asks = [(o.price, o.firm) for o in accepted if o.side == "sell" for _ in range(o.qty)]
    rng.shuffle(bids)
    rng.shuffle(asks)
    bids.sort(key=lambda u: -u[0])   # stable sort keeps the random tie order
    asks.sort(key=lambda u: u[0])

    k = 0
    while k < min(len(bids), len(asks)) and bids[k][0] >= asks[k][0]:
        k += 1
    if k == 0:
        return ClearingResult(None, 0, {}, accepted, rejected)

    lo = asks[k - 1][0]
    hi = bids[k - 1][0]
    if k < len(bids):
        lo = max(lo, bids[k][0])
    if k < len(asks):
        hi = min(hi, asks[k][0])
    price = (lo + hi) / 2

    fills: dict[int, int] = {}
    for _, f in bids[:k]:
        fills[f] = fills.get(f, 0) + 1
    for _, f in asks[:k]:
        fills[f] = fills.get(f, 0) - 1
    return ClearingResult(price, k, fills, accepted, rejected)


# --------------------------------------------------------------------------
# What a trader sees, and the trader interface
# --------------------------------------------------------------------------


@dataclass
class RoundRecord:
    round: int
    price: float | None
    volume: int


@dataclass
class TraderView:
    """Everything one firm is allowed to know when placing orders."""
    firm_index: int
    firm: Firm                          # own private costs
    holdings: int
    cash: float                         # net cash from trading so far
    round: int                          # 1-based
    total_rounds: int
    n_firms: int
    cap: int
    public_history: list[RoundRecord]   # past clearing prices and volumes

    def marginal_value_table(self, depth: int = 5) -> list[dict]:
        """Value of buying / cost of selling the next few permits, so traders
        reason about prices rather than arithmetic (induced values)."""
        rows = []
        for j in range(1, depth + 1):
            rows.append({
                "permit": j,
                "buy_saves": self.firm.value_of_next_permit(self.holdings + j - 1),
                "sell_costs": self.firm.cost_of_selling_permit(self.holdings - j + 1),
            })
        return rows


class Trader(Protocol):
    def submit_orders(self, view: TraderView) -> list[Order]: ...


# --------------------------------------------------------------------------
# Running a session
# --------------------------------------------------------------------------


@dataclass
class SessionResult:
    treatment: str
    initial_holdings: list[int]
    final_holdings: list[int]
    cash: list[float]
    rounds: list[ClearingResult]
    benchmark: Benchmark
    c_no_trade: float
    c_realized: float
    firm_abatement_cost: list[float]
    firm_total_cost: list[float] = field(default_factory=list)

    @property
    def efficiency(self) -> float | None:
        """Share of available gains from trade captured. None when there are no
        gains to capture (the efficient-allocation control)."""
        gains = self.c_no_trade - self.benchmark.c_min
        if gains <= 1e-9:
            return None
        return (self.c_no_trade - self.c_realized) / gains

    @property
    def deadweight_loss(self) -> float:
        return self.c_realized - self.benchmark.c_min

    @property
    def total_volume(self) -> int:
        return sum(r.volume for r in self.rounds)

    @property
    def prices(self) -> list[float | None]:
        return [r.price for r in self.rounds]

    @property
    def n_rejected(self) -> int:
        return sum(len(r.rejected) for r in self.rounds)


def run_session(
    firms: list[Firm],
    cap: int,
    initial_holdings: list[int],
    traders: list[Trader],
    rounds: int = 10,
    seed: int = 0,
    treatment: str = "",
    parallel: bool = False,
) -> SessionResult:
    if sum(initial_holdings) != cap:
        raise ValueError("initial allocation must sum to the cap")
    if len(traders) != len(firms):
        raise ValueError("need one trader per firm")

    rng = random.Random(seed)
    holdings = list(initial_holdings)
    cash = [0.0] * len(firms)
    history: list[RoundRecord] = []
    results: list[ClearingResult] = []

    for r in range(1, rounds + 1):
        views = [TraderView(i, firms[i], holdings[i], cash[i], r, rounds,
                            len(firms), cap, list(history)) for i in range(len(firms))]
        # Orders are sealed, so firms can decide simultaneously (LLM calls are slow).
        if parallel:
            with ThreadPoolExecutor(max_workers=len(traders)) as pool:
                submitted = list(pool.map(lambda tv: tv[0].submit_orders(tv[1]), zip(traders, views)))
        else:
            submitted = [t.submit_orders(v) for t, v in zip(traders, views)]
        orders: list[Order] = []
        for i, firm_orders in enumerate(submitted):
            for o in firm_orders:
                if o.firm != i:   # a trader may only place orders for itself
                    o = Order(i, o.side, o.qty, o.price)
                orders.append(o)

        res = clear_market(orders, holdings, rng)
        for f, net in res.fills.items():
            holdings[f] += net
            cash[f] -= net * res.price
        results.append(res)
        history.append(RoundRecord(r, res.price, res.volume))

        # Accounting identities: permits and money are conserved every round.
        assert sum(holdings) == cap, "permits not conserved"
        assert all(h >= 0 for h in holdings), "negative holdings"
        assert abs(sum(cash)) < 1e-6, "cash not conserved"

    bench = solve_benchmark(firms, cap)
    abate = [f.abatement_cost(q) for f, q in zip(firms, holdings)]
    return SessionResult(
        treatment=treatment,
        initial_holdings=list(initial_holdings),
        final_holdings=holdings,
        cash=cash,
        rounds=results,
        benchmark=bench,
        c_no_trade=total_abatement_cost(firms, initial_holdings),
        c_realized=sum(abate),
        firm_abatement_cost=abate,
        firm_total_cost=[a - c for a, c in zip(abate, cash)],
    )
