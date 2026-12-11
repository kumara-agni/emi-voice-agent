"""Intent confidence bands: the LLM names the intent and how sure it is, code decides.

Each state-changing tool carries a confidence from 0 to 1. Code puts it in a band:

- act: at or above ACT, the tool runs.
- confirm: between CONFIRM and ACT, code speaks one confirming question and holds
  the action until the caller answers (confirm_pending).
- stay: below CONFIRM, nothing changes and the model asks an open question.

The confirm loop is bounded: one confirm per intent, then one rephrase, then the
safe default (a colleague calls back). Bands come from the environment so they can
be tuned from the eval sweep without a code change. Per-intent overrides
(INTENT_ACT_PROMISE=0.85 and so on) allow risk tiers; none are set by default.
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
)

ACT, CONFIRM, STAY = "act", "confirm", "stay"


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Bands:
    act: float = 0.8
    confirm: float = 0.5
    overrides: dict[str, tuple[float, float]] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Bands":
        act = _env_float("INTENT_ACT", 0.8)
        confirm = _env_float("INTENT_CONFIRM", 0.5)
        overrides = {}
        for intent in INTENTS:
            key = intent.upper()
            a = os.environ.get(f"INTENT_ACT_{key}")
            c = os.environ.get(f"INTENT_CONFIRM_{key}")
            if a or c:
                overrides[intent] = (_env_float(f"INTENT_ACT_{key}", act),
                                     _env_float(f"INTENT_CONFIRM_{key}", confirm))
        return cls(act=act, confirm=confirm, overrides=overrides)

    def thresholds(self, intent: str) -> tuple[float, float]:
        return self.overrides.get(intent, (self.act, self.confirm))

    def band(self, intent: str, confidence: float | None) -> str:
        if confidence is None:
            return STAY  # no score means not sure
        act, confirm = self.thresholds(intent)
        if confidence >= act:
            return ACT
        if confidence >= confirm:
            return CONFIRM
        return STAY
