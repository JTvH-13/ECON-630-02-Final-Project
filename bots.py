"""Scripted (non-LLM) traders used to validate the market and as reference
lines for the LLM results.

* NoTradeBot    - never trades; reproduces C_no_trade.
* TruthfulBot   - bids/asks exactly its marginal value for every unit. In a
                  uniform-price call market this reaches the competitive
                  equilibrium, so efficiency should be ~100%.
* ZIBot         - Gode & Sunder (1993) "zero-intelligence constrained" trader:
                  random prices, but never trades at a loss. A no-reasoning floor.
"""

from __future__ import annotations

import random

from market import Order, TraderView


class NoTradeBot:
    def submit_orders(self, view: TraderView) -> list[Order]:
        return []


class TruthfulBot:
    def submit_orders(self, view: TraderView) -> list[Order]:
        f, h, i = view.firm, view.holdings, view.firm_index
        asks = [
            Order(i, "sell", 1, f.cost_of_selling_permit(h - j))
            for j in range(h)
        ]
        lowest_ask = min((o.price for o in asks), default=float("inf"))
        bids = []
        for j in range(f.required_abatement(h)):
            value = f.value_of_next_permit(h + j)
            # skip worthless bids and bids that would cross our own asks
            if value > 0 and value < lowest_ask:
                bids.append(Order(i, "buy", 1, value))
        return bids + asks


class ZIBot:
    def __init__(self, seed: int = 0, max_price: float = 200.0):
        self.rng = random.Random(seed)
        self.max_price = max_price

    def submit_orders(self, view: TraderView) -> list[Order]:
        f, h, i = view.firm, view.holdings, view.firm_index
        value = f.value_of_next_permit(h)
        cost = f.cost_of_selling_permit(h)
        can_buy = value > 0
        can_sell = h > 0 and cost < self.max_price
        if not (can_buy or can_sell):
            return []
        side = self.rng.choice([s for s, ok in (("buy", can_buy), ("sell", can_sell)) if ok])
        if side == "buy":
            return [Order(i, "buy", 1, self.rng.uniform(0, value))]
        return [Order(i, "sell", 1, self.rng.uniform(cost, self.max_price))]
