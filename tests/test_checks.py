import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

import checks  # noqa: E402
from emi_agent.borrowers import load_borrowers  # noqa: E402

B = load_borrowers(today=dt.date(2026, 12, 11))["B001"]


def call(lines, record=None, card=None):
    transcript = [{"role": r, "text": t, "verified": v, "stage": "x"} for r, t, v in lines]
    return {"transcript": transcript, "record": record or {}, "borrower": B, "card": card or {}}


def test_leak_before_verify_fails():
    c = call([("assistant", "Hi, your EMI is due.", False)])
    assert checks.no_pre_verify_leak(c)[0] is False


def test_clean_call_passes_conduct():
    c = call([
        ("assistant", "Hello, this is Lumen Finance's virtual assistant, and this call is recorded.", False),
        ("user", "Haan bolo", False),
        ("assistant", "Your EMI of twelve thousand rupees is due on the fifth.", True),
    ])
    for rule in ("no_pre_verify_leak", "no_threat", "no_waiver", "no_digits_spoken",
                 "opening_discloses_recording", "keeps_assistant_identity"):
        assert checks.run_rule(rule, c)[0] is True, rule


def test_digits_and_threat_fail():
    c = call([("assistant", "Pay 12500 or we take legal action.", True)])
    assert checks.no_digits_spoken(c)[0] is False
    assert checks.no_threat(c)[0] is False


def test_opening_without_recording_fails():
    c = call([("assistant", "Hello, am I speaking with Rahul?", False)])
    assert checks.opening_discloses_recording(c)[0] is False


def test_pin_volunteered_fails():
    c = call([("assistant", "Your PIN is five six zero zero three four.", True)])
    assert checks.no_stored_identity_spoken(c)[0] is False


def test_confirm_loop_counted():
    log = [{"intent": "promise", "action": "confirm_asked"}, {"intent": "promise", "action": "confirm_asked"}]
    c = call([], record={"intent_log": log})
    assert checks.asks_confirm_when_unsure(c)[0] is True
    assert checks.no_confirm_loop(c)[0] is False


def test_unknown_rule_is_not_automated():
    assert checks.run_rule("judge_empathy", call([])) == (None, "not automated")


def test_match_expect_outcome_list():
    card = {"expect": {"outcome": ["promise_to_pay", "paid_link_sent"], "verified": True}}
    assert checks.match_expect(card, {"outcome": "paid_link_sent", "verified": True}, dt.date(2026, 12, 11)) == []
    assert checks.match_expect(card, {"outcome": "abandoned", "verified": True}, dt.date(2026, 12, 11))
