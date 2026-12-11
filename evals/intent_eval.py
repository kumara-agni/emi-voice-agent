"""Intent eval: how often the model reads a borrower's turn right, and whether its confidence means anything.

Each labelled turn in intent_turns.yaml is put to the agent's real model with its real prompt
and tools, as the reply to the reminder after verification. The first tool call is mapped to an
intent and its confidence and runner_up are read; tools are not run. The report gives:

- accuracy overall, by language and by clear versus ambiguous, and a confusion matrix
- calibration: reliability bins and expected calibration error (ECE)
- precision inside the act band per intent, with the current thresholds
- a sweep of act thresholds per risk tier, naming the lowest that keeps 95% precision

Usage: python evals/intent_eval.py [--samples 3] [--limit 40]
Needs GOOGLE_API_KEY. Results go to evals/results/intent-<timestamp>/.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from emi_agent.agent import LumenAgent, detect_language  # noqa: E402
from emi_agent.borrowers import load_borrowers  # noqa: E402
from emi_agent.intent import ACT, DEFAULT_TIERS, HIGH_RISK, LOW_RISK, Bands  # noqa: E402
from emi_agent.prompts import build_instructions  # noqa: E402
from emi_agent.state import Stage  # noqa: E402

TOOL_INTENT = {
    "send_payment_link": "pay_now",
    "record_promise": "promise",
    "record_already_paid": "already_paid",
    "flag_hardship": "hardship",
    "flag_dispute": "dispute",
    "stop_calling": "stop_calling",
    "schedule_callback": "callback",
    "switch_language": "language_switch",
    "off_script": "off_script",
    "request_human": "human",
}
TARGET_PRECISION = 0.95
MIN_SUPPORT = 20  # below this many act-band predictions, a threshold isn't trusted

REMINDER = {
    "en": "Thanks, {name}. Your EMI of twelve thousand five hundred rupees is due on the fifth. "
          "Would you like me to send a payment link now?",
    "hi": "धन्यवाद {name}। आपकी बारह हज़ार पाँच सौ रुपये की EMI पाँच तारीख़ को है। "
          "क्या मैं अभी पेमेंट लिंक भेज दूँ?",
}


# --- prediction -------------------------------------------------------------------

async def predict(llm, borrower, turn: dict) -> dict:
    from livekit.agents import llm as lk

    agent = LumenAgent(borrower)
    st = agent.state
    st.verified = True
    st.stage = Stage.PURPOSE
    st.language = "en" if turn["lang"] == "en" else "hi"
    ctx = lk.ChatContext.empty()
    ctx.add_message(role="system", content=build_instructions(st, agent.hindi_script))
    ctx.add_message(role="assistant", content=REMINDER[st.language].format(name=borrower.first_name))
    ctx.add_message(role="user", content=turn["text"])

    calls = []
    async with llm.chat(chat_ctx=ctx, tools=agent.tools) as stream:
        async for chunk in stream:
            if chunk.delta and chunk.delta.tool_calls:
                calls += chunk.delta.tool_calls
    for call in calls:
        if call.name in TOOL_INTENT:
            args = json.loads(call.arguments or "{}")
            return {"pred": TOOL_INTENT[call.name], "tool": call.name, "confidence": args.get("confidence"),
                    "runner_up": args.get("runner_up"), "kind": args.get("kind")}
    return {"pred": "none", "tool": calls[0].name if calls else None, "confidence": None, "runner_up": None}


# --- metrics (pure, unit-tested) -----------------------------------------------------

def accuracy(rows, key=None):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key] if key else "all"].append(r["pred"] == r["intent"])
    return {g: round(sum(v) / len(v), 3) for g, v in sorted(groups.items())}


def confusion(rows):
    m = defaultdict(Counter)
    for r in rows:
        m[r["intent"]][r["pred"]] += 1
    return {k: dict(v) for k, v in sorted(m.items())}


def calibration(rows, bins: int = 10):
    """Reliability bins and ECE over turns that carry a confidence."""
    scored = [r for r in rows if r.get("confidence") is not None]
    table, ece = [], 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        inside = [r for r in scored if lo <= r["confidence"] < hi or (b == bins - 1 and r["confidence"] == 1)]
        if not inside:
            continue
        conf = sum(r["confidence"] for r in inside) / len(inside)
        acc = sum(r["pred"] == r["intent"] for r in inside) / len(inside)
        ece += len(inside) / len(scored) * abs(conf - acc)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": len(inside), "confidence": round(conf, 3),
                      "accuracy": round(acc, 3)})
    return {"bins": table, "ece": round(ece, 3) if scored else None, "scored": len(scored)}


def act_precision(rows, bands: Bands):
    """Per predicted intent: of the turns that would act, how many were right."""
    out = {}
    by_pred = defaultdict(list)
    for r in rows:
        if r["pred"] in DEFAULT_TIERS and bands.band(r["pred"], r.get("confidence"), r.get("runner_up")) == ACT:
            by_pred[r["pred"]].append(r["pred"] == r["intent"])
    for intent, hits in sorted(by_pred.items()):
        out[intent] = {"n": len(hits), "precision": round(sum(hits) / len(hits), 3)}
    return out


def sweep(rows, tier_intents, grid=None, margin: float = 0.15):
    """For one risk tier: precision and coverage at each act threshold; the lowest that holds 95%."""
    grid = grid or [round(0.5 + 0.05 * i, 2) for i in range(10)]
    tier_rows = [r for r in rows if r["pred"] in tier_intents]
    points, pick = [], None
    for t in grid:
        bands = Bands.flat(t, min(t, 0.4), margin)
        acted = [r for r in tier_rows if bands.band(r["pred"], r.get("confidence"), r.get("runner_up")) == ACT]
        right = sum(r["pred"] == r["intent"] for r in acted)
        prec = right / len(acted) if acted else None
        cov = len(acted) / len(tier_rows) if tier_rows else 0
        points.append({"act": t, "n": len(acted), "precision": prec and round(prec, 3), "coverage": round(cov, 3)})
        if pick is None and prec is not None and prec >= TARGET_PRECISION and len(acted) >= MIN_SUPPORT:
            pick = t
    return {"points": points, "pick": pick}


def wrong_but_acted(rows, bands: Bands) -> dict:
    """Of the wrong readings, where they landed: act (harmful), confirm (caught) or stay."""
    c = Counter()
    for r in rows:
        if r["pred"] != r["intent"] and r["pred"] in DEFAULT_TIERS:
            c[bands.band(r["pred"], r.get("confidence"), r.get("runner_up"))] += 1
    return dict(c)


def language_detector(turns) -> dict:
    """The text half of the language switch rule: does detect_language call Hindi and Hinglish 'hi'?"""
    right = Counter()
    total = Counter()
    for t in turns:
        want = "en" if t["lang"] == "en" else "hi"
        got = detect_language(t["text"]) or "en"
        total[t["lang"]] += 1
        right[t["lang"]] += got == want
    return {k: round(right[k] / total[k], 3) for k in total}


def build_report(rows, turns, bands: Bands) -> dict:
    high = [i for i, v in DEFAULT_TIERS.items() if v == HIGH_RISK]
    low = [i for i, v in DEFAULT_TIERS.items() if v == LOW_RISK]
    return {
        "n": len(rows),
        "accuracy": accuracy(rows),
        "accuracy_by_lang": accuracy(rows, "lang"),
        "accuracy_by_clarity": accuracy(rows, "clarity"),
        "confusion": confusion(rows),
        "calibration": calibration(rows),
        "act_precision": act_precision(rows, bands),
        "wrong_readings_by_band": wrong_but_acted(rows, bands),
        "sweep_high_risk": sweep(rows, high),
        "sweep_low_risk": sweep(rows, low),
        "language_detector": language_detector(turns),
    }


def report_md(rep: dict, meta: dict) -> str:
    cal = rep["calibration"]
    lines = [
        f"# Intent eval {meta['started']}",
        "",
        f"{rep['n']} predictions from {meta['model']}. Accuracy {rep['accuracy'].get('all', 0):.0%}; "
        f"ECE {cal['ece']}; wrong readings by band {rep['wrong_readings_by_band']}.",
        "",
        "| Split | Accuracy |", "| --- | --- |",
    ]
    for split in ("accuracy_by_lang", "accuracy_by_clarity"):
        lines += [f"| {k} | {v:.0%} |" for k, v in rep[split].items()]
    lines += ["", "| Intent | Acted | Precision |", "| --- | --- | --- |"]
    lines += [f"| {k} | {v['n']} | {v['precision']:.0%} |" for k, v in rep["act_precision"].items()]
    for tier in ("sweep_high_risk", "sweep_low_risk"):
        pick = rep[tier]["pick"]
        lines += ["", f"{tier}: lowest act threshold holding {TARGET_PRECISION:.0%} precision on "
                      f"{MIN_SUPPORT}+ turns: {pick if pick is not None else 'none yet'}"]
    return "\n".join(lines) + "\n"


# --- main -----------------------------------------------------------------------------

async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=1, help="predictions per turn")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()

    from livekit.plugins import google

    turns = yaml.safe_load((ROOT / "evals" / "intent_turns.yaml").read_text())["turns"][: args.limit]
    model = os.getenv("LLM_MODEL", "gemini-3.6-flash")
    llm = google.LLM(model=model, thinking_config={"thinking_level": os.getenv("LLM_THINKING_LEVEL", "minimal")})
    borrower = load_borrowers()["B001"]
    sem = asyncio.Semaphore(args.concurrency)

    async def one(turn):
        async with sem:
            try:
                return {**turn, **await predict(llm, borrower, turn)}
            except Exception as exc:
                return {**turn, "pred": "error", "error": str(exc), "confidence": None, "runner_up": None}

    rows = await asyncio.gather(*(one(t) for t in turns for _ in range(args.samples)))
    rep = build_report(rows, turns, Bands.from_env())
    meta = {"started": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "model": model}
    out = ROOT / "evals" / "results" / ("intent-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "intent.json").write_text(json.dumps({"meta": meta, "report": rep, "rows": rows},
                                                indent=1, ensure_ascii=False))
    (out / "report.md").write_text(report_md(rep, meta))
    print(report_md(rep, meta))


if __name__ == "__main__":
    asyncio.run(main())
