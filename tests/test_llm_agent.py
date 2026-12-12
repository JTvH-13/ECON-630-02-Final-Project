import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_agent import (  # noqa: E402
    BackendReply, Decision, LLMTrader, MockBackend, OrderStep, round_prompt, system_prompt,
)
from market import ALLOCATIONS, TraderView, default_firms, run_session  # noqa: E402

FIRMS = default_firms()
CAP = 72


def view_for(i=0, holdings=12, rnd=1):
    return TraderView(i, FIRMS[i], holdings, 0.0, rnd, 10, len(FIRMS), CAP, [])


def test_prompt_contains_private_values_not_textbook_answer():
    v = view_for(i=2, holdings=12)            # cement: MAC 8k, baseline 20
    sys_p, user_p = system_prompt(v), round_prompt(v, [], "this is the first round.")
    assert "cement" in sys_p and "72 emission permits" in sys_p
    assert "Uncovered units right now: 8" in user_p
    assert "EUR 64.00" in user_p              # 1st extra permit saves the 8th unit: 8*8
    assert "EUR 72.00" in user_p              # selling 1 forces the 9th unit: 8*9
    for word in ("Coase", "efficien", "social", "welfare", "equilibrium"):
        assert word.lower() not in (sys_p + user_p).lower()


def test_neutral_framing_hides_emissions():
    v = view_for()
    text = system_prompt(v, "neutral") + round_prompt(v, [], "", "neutral")
    assert "emission" not in text.lower() and "ETS" not in text and "power" not in text


def test_mock_no_trade_session():
    alloc = ALLOCATIONS["T1_grandfathering"](FIRMS, CAP)
    traders = [LLMTrader(MockBackend()) for _ in FIRMS]
    r = run_session(FIRMS, CAP, alloc, traders, rounds=3)
    assert r.efficiency == 0.0
    assert all(len(t.log) == 3 and t.notes == ["mock: no trade"] * 3 for t in traders)


def test_mock_trade_reported_back_to_agent():
    seller = lambda s, u: Decision(orders=[OrderStep(side="sell", quantity=2, price=10)], note="sell")
    buyer = lambda s, u: Decision(orders=[OrderStep(side="buy", quantity=2, price=30)], note="buy")
    traders = [LLMTrader(MockBackend(seller if i == 0 else buyer if i == 2 else None)) for i in range(6)]
    alloc = ALLOCATIONS["T2_equal"](FIRMS, CAP)
    r = run_session(FIRMS, CAP, alloc, traders, rounds=2)
    assert r.rounds[0].volume == 2 and r.rounds[0].price == 20.0
    assert "you SOLD 2" in traders[0].log[1]["prompt"]
    assert "you BOUGHT 2" in traders[2].log[1]["prompt"]
    assert "price EUR 20.00, volume 2" in traders[0].log[1]["prompt"]


def test_excess_steps_dropped_and_bad_orders_rejected_by_market():
    many = lambda s, u: Decision(
        orders=[OrderStep(side="buy", quantity=1, price=p) for p in (1, 2, 3, 4)]
        + [OrderStep(side="sell", quantity=0, price=50)],
        note="x")
    t = LLMTrader(MockBackend(many))
    orders = t.submit_orders(view_for())
    assert len(orders) == 4 and len(t.log[0]["dropped_excess_steps"]) == 1
    traders = [t] + [LLMTrader(MockBackend()) for _ in range(5)]
    r = run_session(FIRMS, CAP, ALLOCATIONS["T2_equal"](FIRMS, CAP), traders, rounds=1)
    assert any("positive integer" in why for _, why in r.rounds[0].rejected)


class FailingBackend:
    model = "failing"

    def __init__(self):
        self.calls = 0

    def decide(self, system, user):
        self.calls += 1
        return BackendReply(None, "garbage", "invalid JSON")


def test_retry_then_sit_out():
    b = FailingBackend()
    t = LLMTrader(b, retries=1)
    assert t.submit_orders(view_for()) == []
    assert b.calls == 2 and len(t.log[0]["attempts"]) == 2
    assert t.notes == ["(no valid decision this round)"]


def test_clarify_switch():
    v = view_for()
    off, on = system_prompt(v), system_prompt(v, clarify=True)
    assert "regardless of whether" not in off and "regardless of whether" in on
    assert "OBJECTIVE" in on and on.count("\n- ") == off.count("\n- ") + 1
    assert "token" in system_prompt(v, "neutral", clarify=True).split("OBJECTIVE")[0]
