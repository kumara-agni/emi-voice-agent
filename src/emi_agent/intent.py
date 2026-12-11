"""Intent confidence bands: the LLM names the intent and how sure it is, code decides.

Each state-changing tool carries a confidence from 0 to 1. Code puts it in a band:

- act: at or above ACT, the tool runs.
- confirm: between CONFIRM and ACT, code speaks one confirming question and holds
  the action until the caller answers (confirm_pending).
- stay: below CONFIRM, nothing changes and the model asks an open question.

The confirm loop is bounded: one confirm per intent, then one rephrase, then the
safe default (a colleague calls back).

Thresholds are set by risk. Gemini 3 gives no token probabilities, so the score is
the model's own estimate, which runs high. Steps that commit the borrower or change
how they are treated (promise, dispute, hardship, paying, already paid, stop calling)
act at 0.8, and the tools add a valid slot and a read-back. Steps that are cheap to
undo (callback, language, off-script handling) act at 0.6. When the runner-up reading
is within MARGIN of the top one, the call is too close and code asks instead of acting.
Every number can be tuned from the environment after the eval sweep.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

INTENTS = (
    "pay_now",
    "promise",
    "already_paid",
    "hardship",
    "dispute",
    "stop_calling",
    "callback",
    "language_switch",
    "off_script",
)

ACT, CONFIRM, STAY = "act", "confirm", "stay"

HIGH_RISK = (0.8, 0.5)
LOW_RISK = (0.6, 0.4)
DEFAULT_TIERS: dict[str, tuple[float, float]] = {
    "pay_now": HIGH_RISK,
    "promise": HIGH_RISK,
    "already_paid": HIGH_RISK,
    "hardship": HIGH_RISK,
    "dispute": HIGH_RISK,
    "stop_calling": HIGH_RISK,
    "callback": LOW_RISK,
    "language_switch": LOW_RISK,
    "off_script": LOW_RISK,
}
MARGIN = 0.15


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Bands:
    tiers: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_TIERS))
    margin: float = MARGIN

    @classmethod
    def from_env(cls) -> "Bands":
        tiers = dict(DEFAULT_TIERS)
        for intent in INTENTS:
            act, confirm = tiers.get(intent, HIGH_RISK)
            key = intent.upper()
            tiers[intent] = (_env_float(f"INTENT_ACT_{key}", act), _env_float(f"INTENT_CONFIRM_{key}", confirm))
        return cls(tiers=tiers, margin=_env_float("INTENT_MARGIN", MARGIN))

    @classmethod
    def flat(cls, act: float, confirm: float, margin: float = 0.0) -> "Bands":
        """One pair of thresholds for every intent, for the threshold sweep."""
        return cls(tiers={i: (act, confirm) for i in INTENTS}, margin=margin)

    def thresholds(self, intent: str) -> tuple[float, float]:
        return self.tiers.get(intent, HIGH_RISK)

    def band(self, intent: str, confidence: float | None, runner_up: float | None = None) -> str:
        if confidence is None:
            return STAY  # no score means not sure
        act, confirm = self.thresholds(intent)
        if confidence >= act:
            if runner_up is not None and confidence - runner_up < self.margin:
                return CONFIRM  # two readings too close to call
            return ACT
        if confidence >= confirm:
            return CONFIRM
        return STAY
