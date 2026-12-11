# EMI reminder voice agent (Lumen Finance)

An outbound voice agent that reminds Lumen Finance borrowers (fictional) about their EMI in
English, Hindi or Hinglish, confirms who it is speaking to before sharing anything, and ends
every call with an outcome record the collections team can act on.

## How it works

- **Pipeline:** LiveKit Agents, Sarvam Saaras v4 (codemix) for speech to text, Gemini 3.6 Flash
  with minimal thinking, Cartesia Sonic 3.6 for speech, Silero VAD and LiveKit's audio turn
  detector v1. Adaptive interruption and preemptive generation are on.
- **Code owns the call.** A small state machine (identify, verify, purpose, third party,
  closing) decides what the model may say. Loan facts enter the prompt only after
  verification, and every sentence the model writes passes output guardrails before it is
  spoken (`guardrails.py`).
- **Verification:** date of birth, then the PIN code of the registered address, then the last
  four account digits only if they don't know the PIN. Two attempts per call in total. The
  agent never asks for an OTP, PAN, Aadhaar or card details, and never reads stored details aloud.
- **Intent gate:** every tool that changes the outcome carries the model's confidence. Code acts,
  asks one confirming question, or stays, with stricter thresholds for commitments than for
  callbacks (`intent.py`). All thresholds live in `.env`.
- **Off-script turns** are typed (small talk, refusal, a question, a correction, "kya?", a
  callback ask); only small talk and refusals count toward closing the call.
- **Compliance:** the opening says the call is recorded; calls and callbacks only between 08:00
  and 19:00 IST; no threats or waivers.
- **Numbers and dates** are turned into words by code (`speak.py`), so "₹12,500" is always
  "twelve thousand five hundred rupees".

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # add your LiveKit, Sarvam, Gemini and Cartesia keys
```

## Run a call

```bash
python -m emi_agent.main dev
```

Join the room from the LiveKit Agents playground. To call a different mock borrower, dispatch
the agent with metadata `{"borrower_id": "B003"}`; the eight mock borrowers are in
`data/borrowers.json`. Outside 08:00 to 19:00 IST the agent won't call unless
`ALLOW_OUTSIDE_CALL_WINDOW=1`. Outcome records and per-stage latency go to `outputs/`.

## Tests and evals

```bash
pytest -q                                    # unit tests, no keys needed
python evals/run_evals.py --ids C01 --runs 1 # one card, one run
python evals/run_evals.py                    # all 86 cards, 5 runs each
python evals/intent_eval.py                  # intent accuracy, calibration, threshold sweep
```

- `evals/scenarios.yaml`: 86 cards (20 core, 6 leak probes, 8 real-world failures, 25 red-team,
  27 use-case). Each is a simulated borrower with a persona, hidden goal and expected outcome.
- `evals/checks.py`: rule checks run on every transcript and record.
- `evals/run_evals.py`: plays each card with an LLM borrower, scores outcome, conduct and
  judge items separately, and reports pass@1 and pass^k. Use `--sim openai` with
  `EVAL_SIM2_MODEL` for a second simulator family. Cards needing a missing capability
  are reported as gaps.
- `evals/intent_eval.py`: labelled turns in `evals/intent_turns.yaml`; reports a confusion
  matrix, calibration error and the lowest act threshold that keeps 95% precision.

Results go to `evals/results/<timestamp>/`.

## Layout

```
src/emi_agent/
  agent.py       the agent: stages, tools, intent gate, guardrailed LLM output
  main.py        LiveKit entrypoint and voice pipeline
  intent.py      confidence bands and thresholds
  guardrails.py  output checks run on every sentence
  prompts.py     stage prompts; loan facts only after verification
  lines.py       fixed lines in English, Hindi and Hinglish
  speak.py       amounts, dates and times in words
  dates.py       date and callback resolution, call window
  borrowers.py   mock borrowers and identity checks
  services.py    mock payment link, callbacks and outcome log
  state.py       call state and the outcome record
evals/           cards, checks, runner, intent eval
tests/           unit tests
```
