"""Call state and the outcome record. Code owns both; the LLM only writes notes."""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass, field
from enum import Enum

from .borrowers import Borrower


class Stage(str, Enum):
    IDENTIFY = "identify"  # opening said, waiting to hear who picked up
    VERIFY = "verify"  # the borrower said it's them; checking a fact
    PURPOSE = "purpose"  # verified; reminder given, working toward an outcome
    THIRD_PARTY = "third_party"  # someone else picked up; nothing about the loan
    CLOSING = "closing"  # outcome reached; saying goodbye
    ENDED = "ended"


class Outcome(str, Enum):
    PAID_LINK_SENT = "paid_link_sent"
    ALREADY_PAID = "already_paid"
    PROMISE_TO_PAY = "promise_to_pay"
    HARDSHIP = "hardship"
    DISPUTE = "dispute"
    CALLBACK_REQUESTED = "callback_requested"
    WRONG_NUMBER = "wrong_number"
    THIRD_PARTY = "third_party"
    VERIFICATION_FAILED = "verification_failed"
    DO_NOT_CALL_REQUESTED = "do_not_call_requested"
    NO_RESPONSE = "no_response"
    ABANDONED = "abandoned"


# Outcomes that always need a person to follow up.
ESCALATING = {Outcome.HARDSHIP, Outcome.DISPUTE}

MAX_VERIFY_ATTEMPTS = 2
MAX_OFF_TOPIC = 3
MAX_SILENCES = 2


@dataclass
class CallState:
    borrower: Borrower
    language: str = "en"  # "en" or "hi" (Hindi and Hinglish share the Hindi voice)
    stage: Stage = Stage.IDENTIFY
    verified: bool = False
    verify_attempts: int = 0
    outcome: Outcome | None = None
    promise_to_pay_date: dt.date | None = None
    promise_amount_rupees: int | None = None
    payment_link_sent: bool = False
    escalate_to_human: bool = False
    callback_time: dt.datetime | None = None
    notes: list[str] = field(default_factory=list)
    off_topic_count: int = 0
    silence_count: int = 0
    user_turns: int = 0
    agent_turns: int = 0
    guard_events: list[dict] = field(default_factory=list)
    intent_log: list[dict] = field(default_factory=list)
    started_at: float = field(default_factory=time.monotonic)
    started_wall: dt.datetime = field(default_factory=lambda: dt.datetime.now(dt.UTC))
    ended_at: float | None = None

    def set_outcome(self, outcome: Outcome) -> None:
        self.outcome = outcome
        if outcome in ESCALATING:
            self.escalate_to_human = True

    def note(self, text: str) -> None:
        text = " ".join(text.split())
        if text:
            self.notes.append(text[:300])

    def end(self) -> None:
        if self.stage is not Stage.ENDED:
            self.stage = Stage.ENDED
            self.ended_at = time.monotonic()

    @property
    def ended(self) -> bool:
        return self.stage is Stage.ENDED

    def duration_s(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.monotonic()
        return round(end - self.started_at, 1)

    def to_record(self) -> dict:
        """The outcome record the brief asks for, plus a few extra fields."""
        return {
            "borrower_id": self.borrower.id,
            "verified": self.verified,
            "outcome": (self.outcome or Outcome.ABANDONED).value,
            "promise_to_pay_date": (
                self.promise_to_pay_date.isoformat() if self.promise_to_pay_date else None
            ),
            "payment_link_sent": self.payment_link_sent,
            "escalate_to_human": self.escalate_to_human,
            "notes": " | ".join(self.notes),
            "language": self.language,
            "callback_time": self.callback_time.isoformat() if self.callback_time else None,
            "promise_amount_rupees": self.promise_amount_rupees,
            "turns": self.user_turns,
            "duration_s": self.duration_s(),
            "started_at": self.started_wall.isoformat(),
            "guard_events": self.guard_events,
            "intent_log": self.intent_log,
        }
