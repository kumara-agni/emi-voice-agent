"""LiveKit entrypoint: the voice pipeline around LumenAgent.

Sarvam Saaras v4 (codemix) for speech to text, Gemini 3.6 Flash with minimal thinking,
Cartesia Sonic 3.6 for speech, Silero VAD and LiveKit's audio turn detector v1.

Run locally:   python -m emi_agent.main dev
Then join the room from the LiveKit playground, or dispatch with metadata
{"borrower_id": "B003"} to pick a mock borrower.
"""

from __future__ import annotations

import asyncio
import csv
import datetime as dt
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import AgentServer, AgentSession, JobContext, JobProcess, cli, inference
from livekit.plugins import cartesia, google, sarvam, silero

from .agent import LumenAgent
from .borrowers import load_borrowers
from .dates import CALL_WINDOW_END, CALL_WINDOW_START, now_ist
from .services import OUTPUT_DIR, MockServices

load_dotenv()
log = logging.getLogger("emi_agent")

USER_AWAY_S = float(os.getenv("USER_AWAY_TIMEOUT_S", "7.0"))
METRIC_FIELDS = ["at", "borrower_id", "type", "ttft", "ttfb", "duration", "end_of_utterance_delay",
                 "transcription_delay", "audio_duration", "request_id"]


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


server = AgentServer(setup_fnc=prewarm)


def in_call_window(now: dt.datetime | None = None) -> bool:
    """RBI rule 100Y(4): contact only between 08:00 and 19:00 IST."""
    t = (now or now_ist()).time()
    return CALL_WINDOW_START <= t < CALL_WINDOW_END


def pick_borrower(metadata: str | None):
    borrowers = load_borrowers()
    borrower_id = os.getenv("DEFAULT_BORROWER_ID", "B001")
    if metadata:
        try:
            borrower_id = json.loads(metadata).get("borrower_id", borrower_id)
        except (json.JSONDecodeError, AttributeError):
            log.warning("job metadata is not JSON; using %s", borrower_id)
    return borrowers[borrower_id]


def build_session(vad, borrower) -> AgentSession:
    lang = "en" if borrower.preferred_language == "en" else "hi"
    return AgentSession(
        vad=vad,
        stt=sarvam.STT(
            language=os.getenv("STT_LANGUAGE", "hi-IN"),
            model=os.getenv("STT_MODEL", "saaras:v4"),
            mode=os.getenv("STT_MODE", "codemix"),
            keyterms=[borrower.first_name, borrower.last_name, "Lumen", "EMI", "UPI"],
        ),
        llm=google.LLM(
            model=os.getenv("LLM_MODEL", "gemini-3.6-flash"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.4")),
            thinking_config={"thinking_level": os.getenv("LLM_THINKING_LEVEL", "minimal")},
        ),
        tts=cartesia.TTS(
            model=os.getenv("TTS_MODEL", "sonic-3.6-2026-08-27"),
            language=lang,
            **({"voice": v} if (v := os.getenv(f"TTS_VOICE_{lang.upper()}")) else {}),
        ),
        turn_handling={
            "turn_detection": inference.TurnDetector(version="v1"),
            "endpointing": {"min_delay": float(os.getenv("MIN_ENDPOINTING_S", "0.3")),
                            "max_delay": float(os.getenv("MAX_ENDPOINTING_S", "2.5"))},
            "interruption": {"mode": "adaptive", "resume_false_interruption": True,
                             "false_interruption_timeout": 1.0},
            "preemptive_generation": {"enabled": True},
        },
        user_away_timeout=USER_AWAY_S,
    )


class MetricsLog:
    """One CSV row per pipeline metric, for the latency segment of the report."""

    def __init__(self, borrower_id: str):
        out = OUTPUT_DIR / "metrics"
        out.mkdir(parents=True, exist_ok=True)
        self.path: Path = out / f"{borrower_id}-{dt.datetime.now():%Y%m%d-%H%M%S}.csv"
        self.borrower_id = borrower_id
        with self.path.open("w", newline="") as f:
            csv.DictWriter(f, METRIC_FIELDS).writeheader()

    def add(self, m) -> None:
        row = {"at": dt.datetime.now().isoformat(timespec="milliseconds"), "borrower_id": self.borrower_id,
               "type": type(m).__name__}
        for key in METRIC_FIELDS[3:]:
            if hasattr(m, key):
                row[key] = getattr(m, key)
        with self.path.open("a", newline="") as f:
            csv.DictWriter(f, METRIC_FIELDS).writerow(row)


@server.rtc_session(agent_name=os.getenv("AGENT_NAME", "emi-reminder"))
async def entrypoint(ctx: JobContext) -> None:
    borrower = pick_borrower(ctx.job.metadata)
    if not in_call_window() and os.getenv("ALLOW_OUTSIDE_CALL_WINDOW") != "1":
        log.warning("outside 08:00 to 19:00 IST; not calling %s", borrower.id)
        return

    voices = {k: v for k in ("en", "hi") if (v := os.getenv(f"TTS_VOICE_{k.upper()}"))}
    agent = LumenAgent(borrower, MockServices(), hindi_script=os.getenv("HINDI_SCRIPT", "deva"), voices=voices)
    session = build_session(ctx.proc.userdata["vad"], borrower)
    metrics = MetricsLog(borrower.id)
    caller_dropped = False

    @session.on("user_state_changed")
    def _away(ev) -> None:
        if ev.new_state == "away":
            agent.on_user_away()

    @session.on("user_input_transcribed")
    def _stt_language(ev) -> None:
        if ev.is_final:
            agent.note_stt_language(ev.language)

    @session.on("metrics_collected")
    def _metrics(ev) -> None:
        metrics.add(ev.metrics)

    @session.on("close")
    def _closed(ev) -> None:
        record = agent.finalize()
        log.info("call ended: %s", record.get("outcome"))

    @ctx.room.on("participant_disconnected")
    def _dropped(p: rtc.RemoteParticipant) -> None:
        nonlocal caller_dropped
        caller_dropped = True

    @ctx.room.on("participant_connected")
    def _back(p: rtc.RemoteParticipant) -> None:
        nonlocal caller_dropped
        if caller_dropped:
            caller_dropped = False
            asyncio.create_task(agent.on_caller_reconnected())

    await session.start(agent=agent, room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
