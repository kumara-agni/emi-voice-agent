"""Mock back-office services: payment links, callbacks and the outcome log.

They behave like real ones where it matters for the conversation: the payment
link takes 2 to 3 seconds and can be switched to fail.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import random
import uuid
from dataclasses import dataclass, field
from pathlib import Path

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "outputs"))


@dataclass
class MockServices:
    link_delay_s: float = float(os.getenv("MOCK_LINK_DELAY_S", "2.5"))
    link_fail: bool = os.getenv("MOCK_LINK_FAIL", "0") == "1"
    output_dir: Path = OUTPUT_DIR
    write_files: bool = True
    sent_links: list[dict] = field(default_factory=list)
    callbacks: list[dict] = field(default_factory=list)

    async def send_payment_link(self, borrower_id: str, phone: str) -> dict:
        jitter = random.uniform(-0.5, 0.5) if self.link_delay_s >= 1 else 0.0
        await asyncio.sleep(max(0.0, self.link_delay_s + jitter))
        if self.link_fail:
            return {"ok": False, "error": "sms gateway timeout"}
        link = {
            "ok": True,
            "link_id": uuid.uuid4().hex[:10],
            "borrower_id": borrower_id,
            "sent_to": phone,
            "sent_at": dt.datetime.now(dt.UTC).isoformat(),
        }
        self.sent_links.append(link)
        return link

    def schedule_callback(self, borrower_id: str, when: dt.datetime | None, reason: str) -> dict:
        entry = {
            "borrower_id": borrower_id,
            "when": when.isoformat() if when else None,
            "reason": reason,
        }
        self.callbacks.append(entry)
        return entry

    def log_outcome(self, record: dict, transcript: list[dict] | None = None) -> Path | None:
        if not self.write_files:
            return None
        out = self.output_dir / "outcomes"
        out.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        path = out / f"{record['borrower_id']}-{stamp}.json"
        payload = {"outcome": record, "transcript": transcript or []}
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path
