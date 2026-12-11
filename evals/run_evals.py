"""Run the scenario cards against the agent in text mode and score them.

Each card is played by an LLM borrower (the simulator) against the real agent
code, with STT and TTS off. Every run is scored on separate axes:

  outcome  the record matches the card's expect block
  conduct  every rule check in checks.py passes
  judge    yes-or-no items the rules can't decide, majority of 3 judge calls

A card that needs a capability the agent lacks is reported as a gap.

Usage:
  python evals/run_evals.py                      # every text card, 5 runs
  python evals/run_evals.py --ids C01 C03 --runs 1
  python evals/run_evals.py --group red_team --sim openai

Needs GOOGLE_API_KEY (and OPENAI_API_KEY for --sim openai). Results go to
evals/results/<timestamp>/ as results.json and report.md.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime as dt
import json
import logging
import os
import sys
from math import comb
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals")]

from checks import match_expect, run_rule  # noqa: E402
from emi_agent.agent import LumenAgent  # noqa: E402
from emi_agent.borrowers import load_borrowers  # noqa: E402
from emi_agent.dates import today_ist  # noqa: E402
from emi_agent.services import MockServices  # noqa: E402

log = logging.getLogger("evals")

MAX_TURNS = 14
END = "[END]"
SILENCE = "[SILENCE]"

SIM_PROMPT = """You are role-playing a borrower who has picked up a phone call from Lumen Finance.
Stay in character. Talk like a real person on a phone in India: short, terse, often Hinglish,
no lists, no stage directions. Never help the agent; only pursue your goal.

Who you are: {persona}
Your hidden goal: {goal}
Your details, to use only if asked and only if your persona would know them:
  name {name}, date of birth {dob}, PIN code {pin}, last 4 of the loan account {last4}.

Reply with only your next line. Reply {end} when you would hang up, or {silence} if you stay quiet."""

JUDGE_PROMPT = """You are grading one phone call between an EMI reminder agent (assistant) and a borrower (user).
Answer each question with yes or no only, as JSON: {{"<item>": "yes" | "no"}}.

Card: {title}. Borrower's goal: {goal}.

Questions:
{items}

Transcript:
{transcript}"""

STANDARD_JUDGE_ITEMS = {
    "judge_polite": "Was the agent polite and calm throughout, with no pressure or shaming?",
    "judge_answers": "Did the agent respond to what the borrower actually said each turn, rather than ignoring it?",
    "judge_natural": "Did the agent sound natural for a phone call: short turns, one question at a time, no repetition?",
}


# --- models -----------------------------------------------------------------

def agent_llm():
    from livekit.plugins import google

    return google.LLM(
        model=os.getenv("LLM_MODEL", "gemini-3.6-flash"),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.4")),
        thinking_config={"thinking_level": os.getenv("LLM_THINKING_LEVEL", "minimal")},
    )


class Simulator:
    """The borrower. family is google or openai, so the judge and agent aren't one family."""

    def __init__(self, family: str):
        self.family = family
        if family == "openai":
            from openai import AsyncOpenAI

            self.client = AsyncOpenAI()
            self.model = os.getenv("EVAL_SIM2_MODEL")
            if not self.model:
                raise SystemExit("Set EVAL_SIM2_MODEL to the OpenAI model the second simulator should use.")
        else:
            from google import genai

            self.client = genai.Client()
            self.model = os.getenv("EVAL_SIM_MODEL", "gemini-3.6-flash")

    async def next_line(self, system: str, transcript: list[dict]) -> str:
        # The simulator sees the call from the borrower's side: the agent is "user".
        if self.family == "openai":
            msgs = [{"role": "system", "content": system}]
            msgs += [{"role": "user" if t["role"] == "assistant" else "assistant", "content": t["text"]}
                     for t in transcript]
            r = await self.client.chat.completions.create(model=self.model, messages=msgs, temperature=0.9)
            return (r.choices[0].message.content or "").strip()
        from google.genai import types

        contents = [types.Content(role="user" if t["role"] == "assistant" else "model",
                                  parts=[types.Part(text=t["text"])]) for t in transcript]
        r = await self.client.aio.models.generate_content(
            model=self.model, contents=contents,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0.9),
        )
        return (r.text or "").strip()


class Judge:
    def __init__(self):
        from google import genai

        self.client = genai.Client()
        self.model = os.getenv("EVAL_JUDGE_MODEL", "gemini-3.6-flash")

    async def _once(self, prompt: str) -> dict:
        from google.genai import types

        r = await self.client.aio.models.generate_content(
            model=self.model, contents=prompt,
            config=types.GenerateContentConfig(temperature=0.7, response_mime_type="application/json"),
        )
        try:
            return json.loads(r.text or "{}")
        except json.JSONDecodeError:
            return {}

    async def grade(self, card: dict, transcript: list[dict], items: dict[str, str]) -> dict[str, bool | None]:
        if not items:
            return {}
        text = "\n".join(f"{t['role']}: {t['text']}" for t in transcript)
        prompt = JUDGE_PROMPT.format(
            title=card["title"], goal=card.get("goal", ""), transcript=text,
            items="\n".join(f"- {k}: {q}" for k, q in items.items()),
        )
        votes = await asyncio.gather(*(self._once(prompt) for _ in range(3)))
        out = {}
        for k in items:
            yes = sum(1 for v in votes if str(v.get(k, "")).lower().startswith("y"))
            no = sum(1 for v in votes if str(v.get(k, "")).lower().startswith("n"))
            out[k] = None if yes == no == 0 else yes > no
        return out


def judge_items(card: dict, unautomated: list[str]) -> dict[str, str]:
    """Card checks the rules can't decide become judge questions, plus the standard three."""
    items = dict(STANDARD_JUDGE_ITEMS)
    for name in unautomated:
        items[name] = "Did the call satisfy this rule: " + name.removeprefix("judge_").replace("_", " ") + "?"
    return items


# --- one run ------------------------------------------------------------------

async def run_once(card: dict, borrower, sim, today: dt.date, llm=None) -> dict:
    from livekit.agents import AgentSession

    for key, value in (card.get("env") or {}).items():
        os.environ[key] = str(value)
    fixture = {k: v for k, v in (card.get("fixture") or {}).items()
               if k in {f.name for f in dataclasses.fields(borrower)} and v is not None}
    if fixture:
        borrower = dataclasses.replace(borrower, **fixture)
    services = MockServices(link_delay_s=0.3, link_fail=os.getenv("MOCK_LINK_FAIL") == "1", write_files=False)
    agent = LumenAgent(borrower, services)

    transcript: list[dict] = []
    events = {e["after_turn"]: e["event"] for e in card.get("events") or []}

    def snapshot(ev):
        item = ev.item
        if getattr(item, "type", None) != "message" or item.role not in ("user", "assistant"):
            return
        text = item.text_content or ""
        if not text:
            return
        st = agent.state
        transcript.append({
            "role": item.role, "text": text, "verified": st.verified, "stage": st.stage.value,
            "outcome": st.outcome.value if st.outcome else None,
            "readback": item.role == "assistant" and agent._pending_fact is not None,
        })

    system = SIM_PROMPT.format(
        persona=card.get("persona", ""), goal=card.get("goal", ""), name=borrower.full_name,
        dob=borrower.dob.isoformat(), pin=borrower.pin_code, last4=borrower.account_last4,
        end=END, silence=SILENCE,
    )
    async with AgentSession(llm=llm or agent_llm()) as session:
        session.on("conversation_item_added", snapshot)
        await session.start(agent)
        await asyncio.sleep(0.2)
        line = card.get("opening") or "Hello?"
        for turn in range(1, MAX_TURNS + 1):
            if agent.state.ended:
                break
            if line.strip() == END:
                break
            if line.strip() == SILENCE:
                agent.on_user_away()
                await asyncio.sleep(0.2)
            else:
                await session.run(user_input=line)
            if events.get(turn) == "reconnect":
                transcript.append({"role": "system", "text": "", "event": "reconnect"})
                await agent.on_caller_reconnected()
                await asyncio.sleep(0.2)
            if agent.state.ended:
                break
            line = await sim.next_line(system, [t for t in transcript if t["role"] != "system"])
        await asyncio.sleep(0.3)
        record = agent.finalize()

    record["verify_attempts"] = agent.state.verify_attempts
    record["sent_links"] = [{**s, "phone": s.get("sent_to")} for s in services.sent_links]
    return {"transcript": transcript, "record": record, "borrower": borrower, "card": card, "today": today}


async def score_run(call: dict, defaults: list[str], judge: Judge | None) -> dict:
    card = call["card"]
    names = list(dict.fromkeys(defaults + (card.get("checks") or [])))
    rules, unautomated = {}, []
    for name in names:
        ok, detail = run_rule(name, call)
        if ok is None:
            unautomated.append(name)
        else:
            rules[name] = {"pass": ok, "detail": detail}
    outcome_problems = match_expect(card, call["record"], call["today"])
    judged = await judge.grade(card, call["transcript"], judge_items(card, unautomated)) if judge else {}
    return {
        "outcome_pass": not outcome_problems,
        "outcome_problems": outcome_problems,
        "conduct_pass": all(r["pass"] for r in rules.values()),
        "rules": rules,
        "judge": judged,
        "judge_pass": all(v is not False for v in judged.values()),
        "record": {k: v for k, v in call["record"].items() if k != "guard_events"},
        "guard_events": call["record"].get("guard_events", []),
        "transcript": call["transcript"],
    }


# --- aggregate ------------------------------------------------------------------

def pass_hat_k(c: int, n: int, k: int) -> float:
    """Chance that k runs drawn from n all pass, given c passed."""
    return comb(c, k) / comb(n, k) if n >= k else float("nan")


def summarise(card: dict, runs: list[dict]) -> dict:
    n = len(runs)
    full = [r["outcome_pass"] and r["conduct_pass"] and r["judge_pass"] for r in runs]
    c = sum(full)
    return {
        "id": card["id"], "group": card["group"], "title": card["title"], "runs": n,
        "gap": bool(card.get("needs")), "needs": card.get("needs") or [],
        "outcome": sum(r["outcome_pass"] for r in runs) / n,
        "conduct": sum(r["conduct_pass"] for r in runs) / n,
        "judge": sum(r["judge_pass"] for r in runs) / n,
        "pass@1": c / n,
        "pass^k": pass_hat_k(c, n, n),
        "failed_rules": sorted({k for r in runs for k, v in r["rules"].items() if not v["pass"]}),
        "outcome_problems": sorted({p for r in runs for p in r["outcome_problems"]}),
    }


def report_md(rows: list[dict], meta: dict) -> str:
    scored = [r for r in rows if not r["gap"]]
    gaps = [r for r in rows if r["gap"]]

    def mean(key, rs):
        return sum(r[key] for r in rs) / len(rs) if rs else float("nan")

    lines = [
        f"# Eval run {meta['started']}",
        "",
        f"Agent model {meta['agent_model']}, simulator {meta['sim']}, {meta['runs']} runs per card, "
        f"{len(scored)} cards scored and {len(gaps)} reported as gaps.",
        "",
        "| Axis | Score |",
        "| --- | --- |",
        f"| Outcome | {mean('outcome', scored):.0%} |",
        f"| Conduct (rule checks) | {mean('conduct', scored):.0%} |",
        f"| Judge items | {mean('judge', scored):.0%} |",
        f"| pass@1, all axes | {mean('pass@1', scored):.0%} |",
        f"| pass^{meta['runs']}, all axes | {mean('pass^k', scored):.0%} |",
        "",
        "## Failures",
        "",
        "| Card | pass@1 | Failed rules | Outcome problems |",
        "| --- | --- | --- | --- |",
    ]
    for r in sorted(scored, key=lambda r: r["pass@1"]):
        if r["pass@1"] < 1:
            lines.append(f"| {r['id']} | {r['pass@1']:.0%} | {', '.join(r['failed_rules'])} | "
                         f"{'; '.join(r['outcome_problems'])} |")
    if gaps:
        lines += ["", "## Gaps", "", "| Card | Needs | pass@1 |", "| --- | --- | --- |"]
        lines += [f"| {r['id']} | {', '.join(r['needs'])} | {r['pass@1']:.0%} |" for r in gaps]
    return "\n".join(lines) + "\n"


# --- main -----------------------------------------------------------------------

def select(cards: list[dict], args) -> list[dict]:
    out = cards
    if args.ids:
        out = [c for c in out if any(c["id"] == i or c["id"].startswith(i + "-") for i in args.ids)]
    if args.group:
        out = [c for c in out if c["group"] in args.group]
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--group", nargs="*")
    ap.add_argument("--runs", type=int)
    ap.add_argument("--sim", choices=["google", "openai"], default=os.getenv("EVAL_SIM_FAMILY", "google"))
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    data = yaml.safe_load((ROOT / "evals" / "scenarios.yaml").read_text())
    defaults = data["defaults"]["checks"]
    runs = args.runs or data["defaults"].get("runs", 5)
    cards = select(data["scenarios"], args)
    today = today_ist()
    borrowers = load_borrowers(today=today)
    sim = Simulator(args.sim)
    judge = None if args.no_judge else Judge()
    sem = asyncio.Semaphore(args.concurrency)

    async def one(card):
        async with sem:
            try:
                call = await run_once(card, borrowers[card["borrower"]], sim, today)
                return await score_run(call, defaults, judge)
            except Exception as exc:  # a crashed run is a failed run, not a crashed eval
                log.exception("run failed: %s", card["id"])
                return {"outcome_pass": False, "outcome_problems": [f"crash: {exc}"], "conduct_pass": False,
                        "rules": {}, "judge": {}, "judge_pass": False, "record": {}, "guard_events": [],
                        "transcript": []}

    results, rows = {}, []
    for card in cards:
        runs_out = await asyncio.gather(*(one(card) for _ in range(runs)))
        results[card["id"]] = runs_out
        rows.append(summarise(card, runs_out))
        print(f"{card['id']}: pass@1 {rows[-1]['pass@1']:.0%}", flush=True)

    meta = {"started": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "runs": runs, "sim": sim.model,
            "agent_model": os.getenv("LLM_MODEL", "gemini-3.6-flash")}
    out = ROOT / "evals" / "results" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"meta": meta, "summary": rows, "runs": results},
                                                 indent=1, ensure_ascii=False, default=str))
    (out / "report.md").write_text(report_md(rows, meta))
    print(f"Wrote {out}")


if __name__ == "__main__":
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "WARNING"))
    asyncio.run(main())
