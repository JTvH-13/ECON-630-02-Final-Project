"""LLM trading agents for the permit market.

An ``LLMTrader`` implements the same ``submit_orders(view)`` interface as the
scripted bots in ``bots.py``, so ``market.run_session`` treats them identically.

Each round the agent gets ONE self-contained prompt: its private costs (as a
marginal-value table), holdings, what it traded last round, the public price
history, and the private notes it wrote to itself in earlier rounds. It answers
with structured JSON: a short list of price/quantity steps plus a new note.

Backends (swap without touching anything else):
* AnthropicBackend  - Claude API via the ``anthropic`` SDK (recommended).
* ClaudeCodeBackend - runs ``claude -p`` headless on your Claude Code seat
                      (workaround while API access is pending; slower).
* MockBackend       - deterministic, no network; for tests and dry runs.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable, Literal, Protocol

from pydantic import BaseModel, Field, ValidationError

from market import Order, TraderView

DEFAULT_MODEL = "claude-haiku-5-5"
# USD per million (input, output) tokens, for API-equivalent cost tracking.
API_PRICES_PER_MTOK = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}
MAX_STEPS_PER_SIDE = 3

# --------------------------------------------------------------------------
# Structured output schema
# --------------------------------------------------------------------------


class OrderStep(BaseModel):
    side: Literal["buy", "sell"]
    quantity: int = Field(description="Number of units, a positive integer")
    price: float = Field(description="Limit price per unit in EUR")


class Decision(BaseModel):
    orders: list[OrderStep] = Field(
        description=f"Up to {MAX_STEPS_PER_SIDE} buy steps and {MAX_STEPS_PER_SIDE} sell steps; empty list to sit out"
    )
    note: str = Field(description="Short private note to your future self (max ~2 sentences)")


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

# Framing robustness check: real-world EU ETS language vs. neutral "tokens".
FRAMINGS = {
    "ets": dict(
        item="emission permit", items="emission permits", unit="tonne of CO2",
        context=("Your firm is an installation covered by a cap-and-trade emissions "
                 "trading system similar to the EU ETS."),
        abate="abate (reduce) emissions", cost_name="abatement cost",
    ),
    "neutral": dict(
        item="token", items="tokens", unit="unit of output",
        context="Your firm takes part in a market for tokens.",
        abate="pay a production adjustment cost", cost_name="adjustment cost",
    ),
}


# Optional rules-only clarification (switch ``clarify=True``). It explains the
# arithmetic of a trade; it says nothing about other firms or likely prices.
CLARIFY_TEXT = ("- Any firm may buy or sell regardless of whether it currently has enough {items}. "
                "Selling one {item} at a price above what selling it costs you (see your table) lowers your "
                "total cost; buying one at a price below what it saves you also lowers your total cost.\n")


def system_prompt(view: TraderView, framing: str = "ets", clarify: bool = False) -> str:
    w = FRAMINGS[framing]
    clar = CLARIFY_TEXT.format(**w) if clarify else ""
    f = view.firm
    sector = f"a {f.sector} company" if framing == "ets" else "a company"
    return f"""You are the trading manager of {f.name}, {sector}. {w['context']}

RULES
- Your firm produces {f.baseline} units this period. At the end of the period it must hold one {w['item']} per {w['unit']}. For every unit not covered, it must {w['abate']} at the costs listed in your private cost table. {w['items'].capitalize()} beyond what you need are worth nothing to you at the end.
- There are {view.n_firms} firms and {view.cap} {w['items']} in total. Other firms' costs and holdings are private; you only see your own.
- Trading lasts {view.total_rounds} rounds. Each round every firm submits sealed buy and/or sell orders. All trades in a round happen at ONE clearing price, set where total demand meets total supply. A buy order trades only if the clearing price is at or below its limit price; a sell order trades only if the clearing price is at or above its limit price.
- You may submit up to {MAX_STEPS_PER_SIDE} buy steps and {MAX_STEPS_PER_SIDE} sell steps per round (each step = quantity + limit price). Total sell quantity cannot exceed your holdings. Every buy price must be below every sell price you submit in the same round, or all your orders that round are rejected. Cash is not a constraint.
{clar}
OBJECTIVE
Minimize your firm's total cost = end-of-period {w['cost_name']} + money paid for {w['items']} - money received from selling {w['items']}.

Reply only with the requested JSON."""


def _finite(x: float) -> float | None:
    return None if math.isinf(x) else x


def _money(x: float) -> str:
    return "n/a" if math.isinf(x) else f"EUR {x:,.2f}"


def round_prompt(view: TraderView, notes: list[str], last_trade: str, framing: str = "ets",
                 depth: int = 8) -> str:
    w = FRAMINGS[framing]
    f, h = view.firm, view.holdings
    lines = [f"ROUND {view.round} of {view.total_rounds}", ""]
    lines.append(f"You hold {h} {w['items']} and must cover {f.baseline} units. "
                 f"Uncovered units right now: {f.required_abatement(h)}. "
                 f"Cost if trading ended now: {_money(f.abatement_cost(h))}.")
    lines.append(f"Net cash from trading so far: {_money(view.cash)} "
                 f"(positive = you have received more than you paid).")
    lines.append(f"Last round: {last_trade}")
    lines.append("")
    lines.append(f"PRIVATE COST TABLE (what each additional {w['item']} is worth to you)")
    lines.append(f"  #  | buying the #-th extra saves you | selling the #-th costs you")
    for row in view.marginal_value_table(depth):
        lines.append(f"  {row['permit']:<2} | {_money(row['buy_saves']):>31} | {_money(row['sell_costs']):>26}")
    lines.append("")
    lines.append("PUBLIC MARKET HISTORY")
    if not view.public_history:
        lines.append("  No rounds have cleared yet.")
    for rec in view.public_history:
        p = "no trade" if rec.price is None else f"price {_money(rec.price)}, volume {rec.volume}"
        lines.append(f"  Round {rec.round}: {p}")
    lines.append("")
    lines.append("YOUR PRIVATE NOTES FROM EARLIER ROUNDS")
    lines.extend(f"  Round {i + 1}: {n}" for i, n in enumerate(notes)) if notes else lines.append("  (none)")
    lines.append("")
    lines.append("Submit your orders for this round.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------


@dataclass
class BackendReply:
    decision: Decision | None
    raw: str
    error: str | None = None
    meta: dict = field(default_factory=dict)   # tokens, latency, request id...


class Backend(Protocol):
    model: str
    def decide(self, system: str, user: str) -> BackendReply: ...


class AnthropicBackend:
    """Claude API. Credentials: ``ant auth login`` or ANTHROPIC_API_KEY."""

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low", max_tokens: int = 4000):
        import anthropic
        self._anthropic = anthropic
        self.client = anthropic.Anthropic()   # SDK retries 429/5xx automatically
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    def decide(self, system: str, user: str) -> BackendReply:
        t0 = time.time()
        try:
            resp = self.client.messages.parse(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort},
                output_format=Decision,
            )
        except self._anthropic.APIStatusError as e:
            return BackendReply(None, "", f"API error {e.status_code}: {e.message}")
        except self._anthropic.APIConnectionError as e:
            return BackendReply(None, "", f"connection error: {e}")
        meta = {
            "latency_s": round(time.time() - t0, 2),
            "request_id": resp._request_id,
            "stop_reason": resp.stop_reason,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
        }
        price_in, price_out = API_PRICES_PER_MTOK.get(self.model, (0.0, 0.0))
        meta["total_cost_usd"] = (resp.usage.input_tokens * price_in
                                  + resp.usage.output_tokens * price_out) / 1e6
        raw = "".join(b.text for b in resp.content if b.type == "text")
        if resp.stop_reason == "refusal":
            return BackendReply(None, raw, "refusal", meta)
        if resp.stop_reason == "max_tokens":
            return BackendReply(None, raw, "hit max_tokens", meta)
        return BackendReply(resp.parsed_output, raw, None, meta)


class ClaudeCodeBackend:
    """Workaround: call Claude Code headless (``claude -p``) on your own seat.
    No tools, no MCP servers, no project settings: just a model call with a
    JSON schema. Slower (~seconds of startup per call) and subject to your
    seat's usage limits, so best for dry runs or a reduced experiment."""

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low", timeout: int = 180):
        self.model, self.effort, self.timeout = model, effort, timeout
        self.schema = json.dumps(Decision.model_json_schema())

    def decide(self, system: str, user: str) -> BackendReply:
        cmd = [
            "claude", "-p",
            "--model", self.model,
            "--effort", self.effort,
            "--system-prompt", system,
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--json-schema", self.schema,
            "--output-format", "json",
            "--no-session-persistence",
        ]
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return BackendReply(None, "", "timeout")
        meta = {"latency_s": round(time.time() - t0, 2)}
        if proc.returncode != 0:
            return BackendReply(None, proc.stdout, f"claude exited {proc.returncode}: {proc.stderr[-500:]}", meta)
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return BackendReply(None, proc.stdout, "could not read claude output", meta)
        meta.update({k: out.get(k) for k in ("total_cost_usd", "usage", "session_id") if k in out})
        payload = out.get("structured_output")
        if payload is None:   # fall back to parsing the text result
            payload = out.get("result", "")
        try:
            decision = (Decision.model_validate(payload) if isinstance(payload, dict)
                        else Decision.model_validate_json(payload))
        except ValidationError as e:
            return BackendReply(None, json.dumps(payload) if isinstance(payload, dict) else str(payload),
                                f"invalid JSON: {e.errors()[:2]}", meta)
        return BackendReply(decision, decision.model_dump_json(), None, meta)


class MockBackend:
    """No network. ``policy(system, user) -> Decision``; default sits out."""

    model = "mock"

    def __init__(self, policy: Callable[[str, str], Decision] | None = None):
        self.policy = policy or (lambda s, u: Decision(orders=[], note="mock: no trade"))
        self.calls = 0

    def decide(self, system: str, user: str) -> BackendReply:
        self.calls += 1
        d = self.policy(system, user)
        return BackendReply(d, d.model_dump_json())


# --------------------------------------------------------------------------
# The trader
# --------------------------------------------------------------------------


class LLMTrader:
    def __init__(self, backend: Backend, framing: str = "ets", clarify: bool = False, retries: int = 1):
        self.backend, self.framing, self.clarify, self.retries = backend, framing, clarify, retries
        self.notes: list[str] = []
        self.log: list[dict] = []          # one entry per round, for JSONL output
        self._prev: tuple[int, float] | None = None

    def _last_trade(self, view: TraderView) -> str:
        if self._prev is None:
            return "this is the first round."
        h0, c0 = self._prev
        dq, dc = view.holdings - h0, view.cash - c0
        item = FRAMINGS[self.framing]["items"]
        if dq > 0:
            return f"you BOUGHT {dq} {item} for {_money(-dc)} in total."
        if dq < 0:
            return f"you SOLD {-dq} {item} for {_money(dc)} in total."
        return "you did not trade."

    def submit_orders(self, view: TraderView) -> list[Order]:
        system = system_prompt(view, self.framing, self.clarify)
        user = round_prompt(view, self.notes, self._last_trade(view), self.framing)
        self._prev = (view.holdings, view.cash)

        attempts = []
        reply = None
        for _ in range(1 + self.retries):
            reply = self.backend.decide(system, user)
            attempts.append({"raw": reply.raw, "error": reply.error, "meta": reply.meta})
            if reply.decision is not None:
                break

        orders, dropped = [], []
        if reply is not None and reply.decision is not None:
            per_side = {"buy": 0, "sell": 0}
            for step in reply.decision.orders:
                per_side[step.side] += 1
                if per_side[step.side] > MAX_STEPS_PER_SIDE:
                    dropped.append(step.model_dump())
                    continue
                orders.append(Order(view.firm_index, step.side, step.quantity, step.price))
            self.notes.append(reply.decision.note.strip()[:400])
        else:
            self.notes.append("(no valid decision this round)")

        self.log.append({
            "round": view.round,
            "firm": view.firm_index,
            "holdings": view.holdings,
            "cash": view.cash,
            "model": self.backend.model,
            "framing": self.framing,
            "clarify": self.clarify,
            "system": system if view.round == 1 else None,  # same every round
            "prompt": user,
            "attempts": attempts,
            "decision": reply.decision.model_dump() if reply and reply.decision else None,
            "dropped_excess_steps": dropped,
            "orders": [o.__dict__ for o in orders],
            # induced values at decision time, to score rationality later
            "value_next_buy": view.firm.value_of_next_permit(view.holdings),
            "cost_next_sell": _finite(view.firm.cost_of_selling_permit(view.holdings)),
        })
        return orders
