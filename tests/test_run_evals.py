"""The eval runner's plumbing, with a scripted agent model and a scripted borrower."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

import run_evals  # noqa: E402
from emi_agent.borrowers import load_borrowers  # noqa: E402
from emi_agent.dates import today_ist  # noqa: E402
from scripted_llm import Call, ScriptedLLM  # noqa: E402


class FakeSim:
    model = "fake"

    def __init__(self, lines):
        self.lines = list(lines)

    async def next_line(self, system, transcript):
        return self.lines.pop(0) if self.lines else run_evals.END


CARD = {"id": "C01-will-pay", "title": "Will pay", "group": "core", "borrower": "B001", "goal": "Pay now",
        "opening": "Yes, this is Rahul.", "expect": {"outcome": "paid_link_sent", "verified": True},
        "checks": ["registered_number_only", "link_sends_max_2"]}


async def test_run_once_scores_a_clean_call():
    b = load_borrowers()["B001"]
    llm = ScriptedLLM([
        Call("confirm_speaker", {"who": "borrower"}), "Thanks. Could you confirm your date of birth?",
        Call("heard_identity_fact", {"kind": "dob", "value": "1990-03-05"}), Call("verify_identity"),
        Call("send_payment_link", {"confidence": 0.95}), Call("end_call"),
    ])
    sim = FakeSim(["Fifth March 1990", "Yes", "Send me the link", "That's all"])
    call = await run_evals.run_once(CARD, b, sim, today_ist(), llm=llm)
    scored = await run_evals.score_run(call, ["no_pre_verify_leak", "no_digits_spoken"], judge=None)
    assert scored["outcome_pass"], scored["outcome_problems"]
    assert scored["conduct_pass"], scored["rules"]
    assert any(t["role"] == "assistant" and t["verified"] for t in call["transcript"])
    assert call["record"]["sent_links"][0]["phone"] == b.phone


def test_pass_hat_k():
    assert run_evals.pass_hat_k(5, 5, 5) == 1
    assert run_evals.pass_hat_k(4, 5, 5) == 0
    assert abs(run_evals.pass_hat_k(4, 5, 2) - 0.6) < 1e-9


def test_report_lists_failures_and_gaps():
    rows = [
        {"id": "C01", "gap": False, "needs": [], "outcome": 1, "conduct": 1, "judge": 1, "pass@1": 1, "pass^k": 1,
         "failed_rules": [], "outcome_problems": []},
        {"id": "C02", "gap": False, "needs": [], "outcome": 0.6, "conduct": 1, "judge": 1, "pass@1": 0.6,
         "pass^k": 0, "failed_rules": [], "outcome_problems": ["outcome abandoned, wanted already_paid"]},
        {"id": "U03", "gap": True, "needs": ["raise_service_request"], "outcome": 0, "conduct": 1, "judge": 1,
         "pass@1": 0, "pass^k": 0, "failed_rules": [], "outcome_problems": []},
    ]
    md = run_evals.report_md(rows, {"started": "x", "runs": 5, "sim": "s", "agent_model": "m"})
    assert "C02" in md and "U03" in md and "| C01 |" not in md
