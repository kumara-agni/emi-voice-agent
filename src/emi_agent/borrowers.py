"""Mock borrower records and the identity check.

Verification happens here, in code. The LLM only passes what the caller said;
it never sees the stored date of birth or account digits.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .dates import today_ist
from .speak import amount_from_float

DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "borrowers.json"


@dataclass(frozen=True)
class Borrower:
    id: str
    first_name: str
    last_name: str
    phone: str
    dob: dt.date
    pin_code: str  # PIN code of the registered address
    account_last4: str
    preferred_language: str  # "en", "hi" or "hinglish"
    loan_type: str
    emi_rupees: int
    emi_paise: int
    due_date: dt.date

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}"

    def days_overdue(self, today: dt.date | None = None) -> int:
        today = today or today_ist()
        return max(0, (today - self.due_date).days)


def load_borrowers(path: Path = DATA_FILE, today: dt.date | None = None) -> dict[str, Borrower]:
    today = today or today_ist()
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, Borrower] = {}
    for row in raw["borrowers"]:
        rupees, paise = amount_from_float(row["emi_amount"])
        out[row["id"]] = Borrower(
            id=row["id"],
            first_name=row["first_name"],
            last_name=row["last_name"],
            phone=row["phone"],
            dob=dt.date.fromisoformat(row["dob"]),
            pin_code=row["pin_code"],
            account_last4=row["account_last4"],
            preferred_language=row["preferred_language"],
            loan_type=row["loan_type"],
            emi_rupees=rupees,
            emi_paise=paise,
            due_date=today + dt.timedelta(days=row["due_in_days"]),
        )
    return out


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s or "")


def check_identity(
    borrower: Borrower, dob: str | None = None, last4: str | None = None, pin_code: str | None = None
) -> bool:
    """True when the given fact matches the record. Exactly one fact is checked.

    Order on a call: date of birth first, then the registered PIN code, with the
    last four account digits only as a last resort, since those digits appear on
    SMSes and statements. Two tries per call, whichever facts they use.
    """
    if dob:
        try:
            return dt.date.fromisoformat(dob.strip()) == borrower.dob
        except ValueError:
            return False
    if pin_code:
        return _digits(pin_code) == borrower.pin_code
    if last4:
        return _digits(last4)[-4:] == borrower.account_last4 and len(_digits(last4)) >= 4
    return False
