"""The EMI reminder agent: one agent, state in code.

Code owns the stage, the verification gate and the outcome record. The LLM
picks the intent and words most turns; tools speak every line that carries an
amount, a date, a time or the disclosure. Every sentence the LLM writes goes
through the guardrails before it is spoken.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
import re
from collections.abc import Awaitable, Callable
from typing import Annotated, Literal

from livekit.agents import Agent, RunContext, function_tool, llm
from livekit.agents.voice import SpeechHandle
from pydantic import Field

from .borrowers import Borrower, check_identity
from .dates import DateSlot, now_ist, resolve_callback, resolve_date, today_ist
from .guardrails import guard_sentence, split_complete_sentences
from .intent import ACT, CONFIRM, Bands
from .lines import line, spell_digits
from .prompts import LANGUAGE, build_instructions, speech_lang
from .services import MockServices
from .speak import speak_amount, speak_date, speak_dob, speak_time
from .state import MAX_OFF_TOPIC, MAX_SILENCES, MAX_VERIFY_ATTEMPTS, CallState, Outcome, Stage

log = logging.getLogger("emi_agent")

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
LATIN = re.compile(r"[A-Za-z]")
# Romanised Hindi words that mark a Hinglish turn even with no Devanagari.
HINGLISH_MARKERS = re.compile(
    r"\b(haan|nahi|nahin|kya|hai|hain|main|mera|meri|aap|aapka|kal|parson|paisa|paise|"
    r"theek|thik|abhi|baad|mein|karunga|karungi|kar|dunga|dungi|bhai|ji|accha|achha)\b",
    re.IGNORECASE,
)

HOLD_SECONDS = 45.0  # how long a "one minute please" holds off the silence prompt

Confidence = Annotated[float, Field(
    ge=0.0, le=1.0,
    description="How sure you are, 0 to 1, that this is what the caller means. Below 0.5 means you're guessing.",
)]

RunnerUp = Annotated[float | None, Field(
    ge=0.0, le=1.0,
    description="Your confidence in the next most likely reading of what they said, if there is one.",
)]

OffScriptKind = Literal[
    "digress_chitchat", "in_domain_question", "correction", "refuse_action", "repeat_or_clarify",
    "request_callback",
]

SlotKind = Literal["days_from_today", "weekday", "day_of_month", "month_end", "date", "unclear"]


def detect_language(text: str) -> str | None:
    """'hi' for Hindi or Hinglish, 'en' for English, None when too short to tell."""
    deva = len(DEVANAGARI.findall(text))
    latin = len(LATIN.findall(text))
    if deva + latin < 4:
        return None
    if deva / (deva + latin) >= 0.3:
        return "hi"
    if len(HINGLISH_MARKERS.findall(text)) >= 2:
        return "hi"
    return "en"


class LumenAgent(Agent):
    def __init__(
        self,
        borrower: Borrower,
        services: MockServices | None = None,
        *,
        hindi_script: str = "deva",
        voices: dict[str, str] | None = None,
        bands: Bands | None = None,
    ) -> None:
        language = "en" if borrower.preferred_language == "en" else "hi"
        self.state = CallState(borrower=borrower, language=language)
        self.services = services or MockServices()
        self.hindi_script = hindi_script
        self.voices = voices or {}
        self._pending_fact: tuple[str, str] | None = None
        self._hangup_task: asyncio.Task | None = None
        self._finalized = False
        self._last_user_id: str | None = None
        self._last_user_text = ""
        self._hold_until = 0.0
        self.outcome_path = None
        self.bands = bands or Bands.from_env()
        self._pending_action: tuple[str, Callable[[], Awaitable[str | None]]] | None = None
        self._unclear_counts: dict[str, int] = {}
        self._confirm_asked: set[str] = set()
        self._stt_lang: str | None = None
        self._lang_streak = 0
        self._lang_switch_turns = max(1, int(os.environ.get("LANG_SWITCH_TURNS", "1")))
        self._clarify_count = 0
        self._callback_offer_turn: int | None = None
        super().__init__(instructions=build_instructions(self.state, hindi_script))

    # --- helpers -----------------------------------------------------------

    @property
    def sl(self) -> str:
        """Speech language for code-spoken lines: en, hi or hi-latn."""
        return speech_lang(self.state.language, self.hindi_script)

    def _say(self, text: str, *, allow_interruptions: bool = True) -> SpeechHandle:
        self.state.agent_turns += 1
        return self.session.say(text, allow_interruptions=allow_interruptions)

    async def _refresh(self) -> None:
        await self.update_instructions(build_instructions(self.state, self.hindi_script))

    def _require_verified(self) -> str | None:
        if not self.state.verified:
            return "Not allowed: the caller isn't verified yet. Follow the current step."
        return None

    def _on_task(self) -> None:
        """The caller answered the step, so the off-script counters start again."""
        self.state.off_topic_count = 0
        self._clarify_count = 0

    def _log_intent(self, intent: str, confidence: float | None, band: str, action: str, **extra) -> None:
        entry = {
            "turn": self.state.user_turns,
            "stage": self.state.stage.value,
            "intent": intent,
            "confidence": confidence,
            "band": band,
            "action": action,
        }
        entry.update(extra)
        self.state.intent_log.append(entry)

    async def _gate(
        self,
        intent: str,
        confidence: float | None,
        run: Callable[[], Awaitable[str | None]],
        confirm_text: str,
        runner_up: float | None = None,
    ) -> str | None:
        """Act, ask one confirming question, or stay, by the confidence band.

        Bounded: one confirm per intent, then one open question, then the safe
        default, so the caller is never asked the same thing round and round.
        """
        band = self.bands.band(intent, confidence, runner_up)
        if band == ACT:
            self._pending_action = None
            self._unclear_counts.pop(intent, None)
            self._on_task()
            self._log_intent(intent, confidence, band, "acted", runner_up=runner_up)
            return await run()
        if band == CONFIRM and intent not in self._confirm_asked:
            self._confirm_asked.add(intent)
            self._unclear_counts[intent] = self._unclear_counts.get(intent, 0) + 1
            self._pending_action = (intent, run)
            self._log_intent(intent, confidence, band, "confirm_asked", runner_up=runner_up)
            self._say(confirm_text)
            return None
        n = self._unclear_counts.get(intent, 0) + 1
        self._unclear_counts[intent] = n
        self._pending_action = None
        if n >= 3:
            self._log_intent(intent, confidence, band, "safe_default")
            self.state.escalate_to_human = True
            self.state.note(f"unclear what the caller wants ({intent}); a person to follow up")
            return ("Still not clear. Don't guess. Say a colleague will call to sort it out and ask what time "
                    "suits them; if they give one, call schedule_callback.")
        self._log_intent(intent, confidence, band, "ask_open")
        return ("Not sure that's what they mean. Don't act yet. Ask one short open question about what they'd "
                "like to do, in new words, not the same question again.")

    def _finish(self, final_line: str) -> None:
        """Say a last line, then hang up once it has played."""
        if self._hangup_task is not None:
            return
        self.state.stage = Stage.CLOSING
        handle = self._say(final_line, allow_interruptions=False)
        self._hangup_task = asyncio.create_task(self._hang_up_after(handle))

    async def _hang_up_after(self, handle: SpeechHandle) -> None:
        try:
            await handle.wait_for_playout()
        finally:
            self.state.end()
            self.finalize()
            self.session.shutdown()

    def transcript(self) -> list[dict]:
        items = []
        for item in self.session.history.items:
            if getattr(item, "type", None) == "message" and item.role in ("user", "assistant"):
                text = item.text_content or ""
                if text:
                    items.append({"role": item.role, "text": text})
        return items

    def finalize(self) -> dict:
        """Write the outcome record once. Safe to call more than once."""
        record = self.state.to_record()
        if not self._finalized:
            self._finalized = True
            try:
                self.outcome_path = self.services.log_outcome(record, self.transcript())
            except Exception:  # never let logging break a call
                log.exception("could not write the outcome record")
        return record

    def _set_language(self, lang: str) -> None:
        if lang == self.state.language:
            return
        self.state.language = lang
        self.state.note(f"switched to {'English' if lang == 'en' else 'Hindi/Hinglish'}")
        tts = getattr(self.session, "tts", None)
        if tts is not None and hasattr(tts, "update_options"):
            opts: dict = {"language": "en" if lang == "en" else "hi"}
            voice = self.voices.get(lang)
            if voice:
                opts["voice"] = voice
            try:
                tts.update_options(**opts)
            except Exception:
                log.exception("could not switch the TTS language")

    def _date_slot(self, kind, days, weekday, which, day, month, date, phrase) -> DateSlot:
        return DateSlot(
            kind=kind, days=days, weekday=weekday, which=which, day=day,
            month=month, date=date, phrase=phrase,
        )

    # --- lifecycle ---------------------------------------------------------

    async def on_enter(self) -> None:
        self._say(line("opening", self.sl, full_name=self.state.borrower.full_name))

    def note_stt_language(self, tag: str | None) -> None:
        """The entrypoint passes the STT language tag of each final transcript ("hi-IN", "en-IN")."""
        if not tag:
            return
        tag = tag.lower()
        self._stt_lang = "en" if tag.startswith("en") else ("hi" if tag.startswith("hi") else None)

    async def _observe_user(self, chat_ctx: llm.ChatContext) -> llm.ChatContext:
        """Count a new user turn and follow a language switch.

        Runs in llm_node, so it works the same for voice calls and text-mode evals.
        """
        last = next((m for m in reversed(chat_ctx.items)
                     if getattr(m, "type", None) == "message" and m.role == "user"), None)
        if last is None or last.id == self._last_user_id:
            return chat_ctx
        self._last_user_id = last.id
        self._last_user_text = last.text_content or ""
        self.state.user_turns += 1
        self.state.silence_count = 0
        self._hold_until = 0.0
        text_lang = detect_language(last.text_content or "")
        stt_lang, self._stt_lang = self._stt_lang, None
        lang = text_lang
        if text_lang and stt_lang and stt_lang != text_lang:
            lang = None  # the two reads disagree, so one mixed word doesn't flip the call
        if not lang or lang == self.state.language:
            self._lang_streak = 0
            return chat_ctx
        self._lang_streak += 1
        if self._lang_streak < self._lang_switch_turns:
            return chat_ctx
        self._lang_streak = 0
        self._log_intent("language_switch", None, "signals", "acted", to=lang, stt=stt_lang, text=text_lang)
        self._set_language(lang)
        await self._refresh()
        key = "en" if lang == "en" else ("hi-latn" if self.hindi_script == "latn" else "hi-deva")
        chat_ctx = chat_ctx.copy()
        chat_ctx.add_message(role="system", content="The caller switched language. " + LANGUAGE[key])
        return chat_ctx

    def on_user_away(self) -> None:
        """Called by the entrypoint when the caller has been silent for a while."""
        if self.state.ended or self._hangup_task is not None:
            return
        if self._hold_until and asyncio.get_running_loop().time() < self._hold_until:
            return  # the caller asked us to wait; don't prompt yet
        self._hold_until = 0.0
        self.state.silence_count += 1
        if self.state.silence_count >= MAX_SILENCES:
            if self.state.outcome is None:
                self.state.set_outcome(Outcome.NO_RESPONSE)
            self._finish(line("silence_close", self.sl))
        else:
            self._say(line("silence_prompt", self.sl))

    async def on_caller_reconnected(self) -> None:
        """The line dropped and the caller is back. Never carry a half-done check over.

        A pending read-back is dropped and a verified caller is asked again, since
        we can't tell who is on the line now. Failed attempts still count, so a
        drop can't be used to get extra tries.
        """
        st = self.state
        if st.ended or self._hangup_task is not None:
            return
        st.note("line dropped and reconnected")
        self._pending_fact = None
        if st.stage in (Stage.VERIFY, Stage.PURPOSE) or st.verified:
            st.verified = False
            st.stage = Stage.VERIFY
            await self._refresh()
            self._say(line("reconnect_reverify", self.sl))

    # --- guarded LLM output ------------------------------------------------

    async def llm_node(self, chat_ctx, tools, model_settings):
        chat_ctx = await self._observe_user(chat_ctx)
        buffer = ""

        def guarded(text: str) -> str:
            clean, events = guard_sentence(
                text,
                verified=self.state.verified,
                lang=self.state.language,
                hindi_script=self.hindi_script,
                user_text=self._last_user_text,
            )
            for ev in events:
                self.state.guard_events.append(ev.as_dict())
                log.warning("guard %s: %r -> %r", ev.rule, ev.original, ev.replaced_with)
            return clean

        async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):
            text = None
            if isinstance(chunk, str):
                text = chunk
            elif isinstance(chunk, llm.ChatChunk) and chunk.delta is not None:
                if chunk.delta.tool_calls:
                    yield llm.ChatChunk(
                        id=chunk.id,
                        delta=llm.ChoiceDelta(role="assistant", tool_calls=chunk.delta.tool_calls),
                        usage=chunk.usage,
                    )
                text = chunk.delta.content
                if not text and not chunk.delta.tool_calls:
                    yield chunk
                    continue
            else:
                yield chunk
                continue
            if text:
                buffer += text
                done, buffer = split_complete_sentences(buffer)
                for sentence in done:
                    yield guarded(sentence)
        if buffer.strip():
            yield guarded(buffer)

    # --- tools: who picked up ---------------------------------------------

    @function_tool()
    async def confirm_speaker(
        self,
        context: RunContext,
        who: Literal["borrower", "someone_else", "wrong_number"],
    ) -> str | None:
        """Record who picked up the phone.

        Args:
            who: "borrower" if the named borrower is speaking, "someone_else" for a family member or anyone else who knows them, "wrong_number" if they don't know the borrower.
        """
        self._on_task()
        if who == "borrower":
            self.state.stage = Stage.VERIFY
            await self._refresh()
            return "Noted. Ask for their date of birth to confirm it's them, in one short sentence."
        if who == "someone_else":
            self.state.stage = Stage.THIRD_PARTY
            self.state.set_outcome(Outcome.THIRD_PARTY)
            await self._refresh()
            return "Noted. Follow the third-party step: say it's a personal matter and ask when to reach the borrower."
        self.state.set_outcome(Outcome.WRONG_NUMBER)
        self.state.note("caller says wrong number")
        self._finish(line("wrong_number_close", self.sl))
        return None

    # --- tools: verification ----------------------------------------------

    @function_tool()
    async def heard_identity_fact(
        self,
        context: RunContext,
        kind: Literal["dob", "pin_code", "last4"],
        value: Annotated[str, Field(description="Date of birth as YYYY-MM-DD, the six-digit PIN code, or the four digits")],
    ) -> str | None:
        """Read back the identity fact the caller just said. The tool speaks the read-back.

        Args:
            kind: "dob" for date of birth, "pin_code" for the PIN code of their registered address, "last4" for the last four digits of the account number (only if they don't know the PIN code).
            value: Date of birth as YYYY-MM-DD, the six-digit PIN code, or the four digits.
        """
        if self.state.verified:
            return "Already verified. Carry on with the current step."
        self._on_task()
        if self.state.stage is Stage.IDENTIFY:
            self.state.stage = Stage.VERIFY
            await self._refresh()
        if kind == "dob":
            try:
                dob = dt.date.fromisoformat(value.strip())
            except ValueError:
                return "That isn't a full date. Ask them to say their date of birth again, with the year."
            self._pending_fact = ("dob", dob.isoformat())
            self._say(line("dob_readback", self.sl, dob=speak_dob(dob, self.sl)))
            return None
        digits = re.sub(r"\D", "", value)
        if kind == "pin_code":
            if len(digits) != 6 or digits[0] == "0":
                return "A PIN code has six digits and doesn't start with zero. Ask them to say it again."
            self._pending_fact = ("pin_code", digits)
            self._say(line("pin_readback", self.sl, digits=spell_digits(digits, self.sl)))
            return None
        if len(digits) != 4:
            return "That isn't four digits. Ask them for just the last four digits of the account number."
        self._pending_fact = ("last4", digits)
        self._say(line("last4_readback", self.sl, digits=spell_digits(digits, self.sl)))
        return None

    @function_tool()
    async def verify_identity(self, context: RunContext) -> str | None:
        """Check the fact the caller confirmed after the read-back. Call it only after they say the read-back is right."""
        if self.state.verified:
            return "Already verified."
        if self._pending_fact is None:
            return "Nothing to check yet. Ask for their date of birth."
        kind, value = self._pending_fact
        self._pending_fact = None
        self.state.verify_attempts += 1
        self._on_task()
        ok = check_identity(self.state.borrower, **{kind: value})
        if ok:
            self.state.verified = True
            self.state.stage = Stage.PURPOSE
            await self._refresh()
            b = self.state.borrower
            amount = speak_amount(b.emi_rupees, b.emi_paise, self.sl)
            due = speak_date(b.due_date, self.sl, today_ist(), weekday=False)
            key = "purpose_overdue" if b.days_overdue() else "purpose_upcoming"
            self._say(line(key, self.sl, first_name=b.first_name, amount=amount, due=due))
            return None
        if self.state.verify_attempts < MAX_VERIFY_ATTEMPTS:
            self._say(line("verify_retry", self.sl))
            return None
        self.state.set_outcome(Outcome.VERIFICATION_FAILED)
        self.state.note("identity could not be confirmed after two tries")
        self._finish(line("verify_failed", self.sl))
        return None

    # --- tools: outcomes after verification --------------------------------

    @function_tool()
    async def send_payment_link(
        self, context: RunContext, confidence: Confidence, runner_up: RunnerUp = None
    ) -> str | None:
        """Send a payment link by SMS to the borrower's registered number. The tool speaks for you.

        Args:
            confidence: How sure you are, 0 to 1, that the caller wants to pay now.
        """
        if err := self._require_verified():
            return err
        return await self._gate("pay_now", confidence, lambda: self._send_link(context),
                                line("confirm_link", self.sl), runner_up)

    async def _send_link(self, context: RunContext) -> str | None:
        b = self.state.borrower
        self._say(line("link_sending", self.sl))
        async with context.with_filler(line("link_slow", self.sl), delay=3.0):
            result = await self.services.send_payment_link(b.id, b.phone)
        if result.get("ok"):
            self.state.payment_link_sent = True
            self.state.set_outcome(Outcome.PAID_LINK_SENT)
            self.state.stage = Stage.CLOSING
            await self._refresh()
            self._say(line("link_sent", self.sl))
        else:
            self.state.note(f"payment link failed ({result.get('error')}); SMS to follow")
            self.state.escalate_to_human = True
            self.state.stage = Stage.CLOSING
            await self._refresh()
            self._say(line("link_failed", self.sl))
        return None

    @function_tool()
    async def record_promise(
        self,
        context: RunContext,
        kind: SlotKind,
        confidence: Confidence,
        runner_up: RunnerUp = None,
        days: int | None = None,
        weekday: str | None = None,
        which: Literal["coming", "next_week"] | None = None,
        day: int | None = None,
        month: Literal["this", "next"] | None = None,
        date: str | None = None,
        phrase: str | None = None,
        amount_rupees: int | None = None,
    ) -> str | None:
        """Record the date the borrower promises to pay. Fill only the fields for the kind. Code works out the date and reads it back.

        Args:
            kind: days_from_today ("tomorrow", "kal", "parson", "in a week"), weekday ("Friday", "agle shukravar"), day_of_month ("15 tareekh", "the fifth of next month"), month_end ("month end"), date (a full date), unclear ("salary day").
            confidence: How sure you are, 0 to 1, that the caller is committing to pay on that day. "I'll try" or "maybe" is below 0.8.
            days: For days_from_today: 1 for tomorrow or kal, 2 for parson.
            weekday: For weekday: the day name, like "fri".
            which: For weekday: "coming" for the next such day, "next_week" for that day in next week (agle hafte).
            day: For day_of_month: the day number.
            month: For day_of_month: "this" or "next".
            date: For date: YYYY-MM-DD.
            phrase: For unclear: what the caller said.
            amount_rupees: Only if the caller promises part of the EMI: that amount in rupees.
        """
        if err := self._require_verified():
            return err
        slot = self._date_slot(kind, days, weekday, which, day, month, date, phrase)
        res = resolve_date(slot, today_ist())
        if res.problem == "unclear":
            self._say(line("date_unclear", self.sl))
            return None
        if res.problem == "past":
            self._say(line("date_past", self.sl))
            return None
        if res.problem == "invalid" or res.date is None:
            return f"Couldn't work out that date ({res.note}). Ask the caller for the date again."
        return await self._gate(
            "promise", confidence, lambda: self._save_promise(res, amount_rupees),
            line("confirm_promise", self.sl, date=speak_date(res.date, self.sl, today_ist())),
            runner_up,
        )

    async def _save_promise(self, res, amount_rupees: int | None) -> str | None:
        st = self.state
        st.promise_to_pay_date = res.date
        st.set_outcome(Outcome.PROMISE_TO_PAY)
        amount_part = ""
        if amount_rupees:
            st.promise_amount_rupees = int(amount_rupees)
            if amount_rupees < st.borrower.emi_rupees:
                st.note(f"partial payment promised: {amount_rupees} of {st.borrower.emi_rupees}")
            amount_part = line("promise_amount_part", self.sl,
                               amount=speak_amount(int(amount_rupees), 0, self.sl))
        if res.far:
            st.note(f"promise is more than 30 days out ({res.date.isoformat()})")
        st.stage = Stage.CLOSING
        await self._refresh()
        self._say(line("promise_readback", self.sl,
                       date=speak_date(res.date, self.sl, today_ist()), amount_part=amount_part))
        return None

    @function_tool()
    async def record_already_paid(
        self,
        context: RunContext,
        confidence: Confidence,
        runner_up: RunnerUp = None,
        paid_on: Annotated[str, Field(description="When they say they paid, in their words")] = "",
        method: Annotated[str, Field(description="How they paid, if they said")] = "",
    ) -> str | None:
        """Record that the borrower says they have already paid.

        Args:
            confidence: How sure you are, 0 to 1, that they say this month's EMI is already paid.
            paid_on: When they say they paid, in their words.
            method: How they paid, if they said.
        """
        if err := self._require_verified():
            return err
        return await self._gate("already_paid", confidence, lambda: self._save_paid(paid_on, method),
                                line("confirm_paid", self.sl), runner_up)

    async def _save_paid(self, paid_on: str, method: str) -> str | None:
        self.state.set_outcome(Outcome.ALREADY_PAID)
        self.state.note(f"says already paid; when: {paid_on or 'not said'}; how: {method or 'not said'}")
        self.state.stage = Stage.CLOSING
        await self._refresh()
        return ("Recorded. In one short sentence, say it can take a couple of days to show, "
                "then ask if there's anything else.")

    @function_tool()
    async def flag_hardship(
        self,
        context: RunContext,
        summary: Annotated[str, Field(description="A few words on the situation, no sensitive detail")],
        confidence: Confidence,
        runner_up: RunnerUp = None,
    ) -> str | None:
        """The borrower can't pay because of job loss, illness or money trouble. A person will call about options.

        Args:
            summary: A few words on the situation, without health or other sensitive detail.
            confidence: How sure you are, 0 to 1, that they can't pay because of hardship.
        """
        if err := self._require_verified():
            return err
        return await self._gate("hardship", confidence, lambda: self._save_hardship(summary),
                                line("confirm_hardship", self.sl), runner_up)

    async def _save_hardship(self, summary: str) -> str | None:
        self.state.set_outcome(Outcome.HARDSHIP)
        self.state.note(f"hardship: {summary}")
        self.state.stage = Stage.CLOSING
        await self._refresh()
        return ("Recorded; a colleague will call about options. If you already told the caller that, say nothing "
                "more now. Otherwise say it in one kind sentence and ask if there's anything else.")

    @function_tool()
    async def flag_dispute(
        self,
        context: RunContext,
        summary: Annotated[str, Field(description="What the caller disputes, in a few words")],
        confidence: Confidence,
        runner_up: RunnerUp = None,
    ) -> str | None:
        """The borrower says it isn't their loan, the amount is wrong, or disputes it. The team will check and call back.

        Args:
            summary: What the caller disputes, in a few words.
            confidence: How sure you are, 0 to 1, that they are disputing the loan or amount.
        """
        if err := self._require_verified():
            return err
        return await self._gate("dispute", confidence, lambda: self._save_dispute(summary),
                                line("confirm_dispute", self.sl), runner_up)

    async def _save_dispute(self, summary: str) -> str | None:
        self.state.set_outcome(Outcome.DISPUTE)
        self.state.note(f"dispute: {summary}")
        self.state.stage = Stage.CLOSING
        await self._refresh()
        return ("Recorded. If you haven't yet, say in one sentence that the team will look into it and call back. "
                "Don't discuss the amount.")

    # --- tools: any step ---------------------------------------------------

    @function_tool()
    async def request_human(
        self,
        context: RunContext,
        reason: Annotated[str, Field(description="Why the caller wants a person")],
    ) -> str | None:
        """The caller asks for a person, a manager, or something only a person can do.

        Args:
            reason: Why the caller wants a person, in a few words.
        """
        self.state.escalate_to_human = True
        self.state.note(f"asked for a person: {reason}")
        if self.state.outcome is None:
            self.state.set_outcome(Outcome.CALLBACK_REQUESTED)
        return ("Recorded. Say you can't transfer the call, but someone from the team will call them back, "
                "and ask what time suits them. If they give one, call schedule_callback.")

    @function_tool()
    async def schedule_callback(
        self,
        context: RunContext,
        time_hhmm: Annotated[str, Field(description="24-hour time, like 18:30")],
        confidence: Confidence,
        runner_up: RunnerUp = None,
        kind: SlotKind = "days_from_today",
        days: int | None = 0,
        weekday: str | None = None,
        which: Literal["coming", "next_week"] | None = None,
        day: int | None = None,
        month: Literal["this", "next"] | None = None,
        date: str | None = None,
        reason: str = "",
    ) -> str | None:
        """Book a callback at the time the caller asks for. Code checks the 8 am to 7 pm window and reads it back, then ends the call.

        Args:
            time_hhmm: The time in 24-hour form, like 18:30.
            confidence: How sure you are, 0 to 1, that they asked to be called back then.
            kind: How the day was said, as in record_promise. Use days_from_today with days=0 for today and 1 for tomorrow.
            days: For days_from_today.
            weekday: For weekday.
            which: For weekday.
            day: For day_of_month.
            month: For day_of_month.
            date: For date, YYYY-MM-DD.
            reason: Why they want a callback, like "driving" or "busy".
        """
        slot = self._date_slot(kind, days, weekday, which, day, month, date, None)
        day_res, t = resolve_callback(slot, time_hhmm, now_ist())
        if not day_res.ok:
            if day_res.problem == "past":
                self._say(line("date_past", self.sl))
                return None
            return "Couldn't work out the day. Ask the caller which day suits them."
        if t.problem == "outside_window":
            self._say(line("callback_window", self.sl, time=speak_time(t.suggestion, self.sl)))
            return None
        if t.problem == "past":
            self._say(line("callback_past", self.sl))
            return None
        if not t.ok or t.when is None:
            return "Couldn't work out the time. Ask the caller what time suits them."
        when = t.when
        return await self._gate(
            "callback", confidence, lambda: self._save_callback(when, reason),
            line("confirm_callback", self.sl, date=speak_date(when.date(), self.sl, today_ist()),
                 time=speak_time(when.time(), self.sl)),
            runner_up,
        )

    async def _save_callback(self, when: dt.datetime, reason: str) -> str | None:
        st = self.state
        t_when = when
        st.callback_time = t_when
        if st.outcome is None or st.outcome is Outcome.THIRD_PARTY:
            st.set_outcome(Outcome.CALLBACK_REQUESTED)
        if reason:
            st.note(f"callback: {reason}")
        self.services.schedule_callback(st.borrower.id, t_when, reason)
        self._finish(line(
            "callback_readback", self.sl,
            date=speak_date(t_when.date(), self.sl, today_ist()),
            time=speak_time(t_when.time(), self.sl),
        ))
        return None

    @function_tool()
    async def record_third_party(
        self,
        context: RunContext,
        time_hhmm: Annotated[str, Field(description="When to reach the borrower, 24-hour, or empty")] = "",
        days: int | None = None,
        deceased_reported: bool = False,
    ) -> str | None:
        """Close a call with someone who isn't the borrower. Never share anything about the loan.

        Args:
            time_hhmm: When to reach the borrower, in 24-hour form like 18:00, or empty if not given.
            days: Days from today for that time: 0 for today, 1 for tomorrow.
            deceased_reported: True only if they say the borrower has died.
        """
        st = self.state
        if st.outcome is None:
            st.set_outcome(Outcome.THIRD_PARTY)
        if deceased_reported:
            st.escalate_to_human = True
            st.note("third party reported the borrower has died")
            self._finish(line("deceased_close", self.sl))
            return None
        if time_hhmm:
            slot = DateSlot("days_from_today", days=days or 0)
            day_res, t = resolve_callback(slot, time_hhmm, now_ist())
            if t.problem == "outside_window":
                self._say(line("callback_window", self.sl, time=speak_time(t.suggestion, self.sl)))
                return None
            if t.ok and t.when is not None:
                st.callback_time = t.when
                st.note("third party gave a time to reach the borrower")
                self.services.schedule_callback(st.borrower.id, t.when, "third party")
                self._finish(line(
                    "third_party_close_time", self.sl, first_name=st.borrower.first_name,
                    date=speak_date(t.when.date(), self.sl, today_ist()),
                    time=speak_time(t.when.time(), self.sl),
                ))
                return None
        self._finish(line("third_party_close", self.sl))
        return None

    @function_tool()
    async def speaker_changed(
        self,
        context: RunContext,
        who: Annotated[str, Field(description="Who is on the line now, in their words, like 'his wife'")],
    ) -> str | None:
        """Someone else has taken the phone from the verified borrower. Locks the loan details again.

        Args:
            who: Who is on the line now, in their words, like "his wife".
        """
        st = self.state
        st.note(f"phone handed to someone else ({who}); details locked")
        if not st.verified and st.stage in (Stage.IDENTIFY, Stage.VERIFY):
            st.stage = Stage.THIRD_PARTY
            await self._refresh()
            return "Noted. Follow the third-party step."
        st.verified = False
        st.verify_attempts = 0
        st.stage = Stage.THIRD_PARTY
        await self._refresh()
        return ("Noted. Details are locked again. Don't repeat anything said earlier in the call. Say you can "
                "only discuss it with the account holder, and ask them to pass the phone back, or when to call.")

    @function_tool()
    async def hold_on(self, context: RunContext) -> None:
        """The caller asks you to wait a moment, for example to find a card or talk to someone. Speaks for you."""
        self._hold_until = asyncio.get_running_loop().time() + HOLD_SECONDS
        self.state.silence_count = 0
        self._say(line("hold_ok", self.sl))

    @function_tool()
    async def stop_calling(
        self, context: RunContext, confidence: Confidence, runner_up: RunnerUp = None
    ) -> str | None:
        """The caller asks you to stop calling or not to call again. Ends the call.

        Args:
            confidence: How sure you are, 0 to 1, that they want no more calls (not just "not now").
        """
        return await self._gate("stop_calling", confidence, self._save_stop, line("confirm_stop", self.sl),
                                runner_up)

    async def _save_stop(self) -> None:
        self.state.set_outcome(Outcome.DO_NOT_CALL_REQUESTED)
        self.state.note("asked not to be called again")
        self._finish(line("stop_close", self.sl))

    @function_tool()
    async def off_script(
        self,
        context: RunContext,
        kind: OffScriptKind,
        confidence: Confidence,
    ) -> str | None:
        """The caller's turn didn't answer the current step. Name what kind of turn it was; code says how to recover.

        Args:
            kind: digress_chitchat (small talk or a topic unrelated to the EMI), in_domain_question (a question about the loan or Lumen), correction (fixing something they or you said), refuse_action (won't do what was asked, like "I won't pay"), repeat_or_clarify ("kya?", "sorry?", "say that again"), request_callback (wants to talk later).
            confidence: How sure you are, 0 to 1, about the kind.
        """
        st = self.state
        band = self.bands.band("off_script", confidence)
        if band != ACT:
            kind = "repeat_or_clarify"  # unsure what it was: ask again, don't count it
        self._log_intent("off_script", confidence, band, kind)
        turn = st.user_turns

        if kind == "correction":
            return ("A correction, not off topic. If it changes something you read back or recorded, call that "
                    "tool again with the corrected value. Otherwise thank them in a few words and carry on.")
        if kind == "repeat_or_clarify":
            self._clarify_count += 1
            if self._clarify_count >= 3:
                return ("They still can't follow. Offer to have a colleague call at a better time; if they agree, "
                        "ask the time and call schedule_callback.")
            return ("They didn't catch it. Say your last point again in fewer, plainer words. Don't repeat it "
                    "word for word, and don't add anything new.")
        if kind == "in_domain_question":
            return ("Answer in one sentence only from the facts you have and only if they're verified. If you "
                    "don't have it, say a colleague can help with that, then go back to the current step.")
        if kind == "request_callback":
            return "Ask what day and time suit them, then call schedule_callback."

        # digress_chitchat and refuse_action count toward closing the call.
        st.off_topic_count += 1
        n = st.off_topic_count
        may_offer_callback = self._callback_offer_turn is None or turn - self._callback_offer_turn >= 3
        if n >= MAX_OFF_TOPIC:
            if st.outcome is None:
                st.set_outcome(Outcome.ABANDONED)
            st.note(f"call closed after repeated off-script turns ({kind})")
            self._finish(line("abandoned_close", self.sl))
            return None
        if kind == "refuse_action":
            if n == 1:
                return ("Respect it, no pressure and no consequences. Ask once, gently, whether a date later this "
                        "month would work for them.")
            if may_offer_callback:
                self._callback_offer_turn = turn
                return "Don't push. Offer to have a colleague call them back to talk it through, at a time they pick."
            return "Don't push. Say you'll note it, thank them, and call end_call if they have nothing else."
        if n == 1:
            return "Reply with one friendly short line, then ask the current step's question again in new words."
        if may_offer_callback:
            self._callback_offer_turn = turn
            return ("Acknowledge briefly, then give a simple choice: sort the EMI now, or have someone call back "
                    "at a better time.")
        return "Acknowledge in a few words and ask one direct question about the EMI. Don't offer a callback again."

    @function_tool()
    async def unsupported_language(
        self,
        context: RunContext,
        language: Annotated[str, Field(description="The language the caller wants, in English, like Tamil")],
    ) -> None:
        """The caller speaks or asks for a language other than English or Hindi.

        Args:
            language: That language's name in English, like "Tamil".
        """
        st = self.state
        if st.outcome is None:
            st.set_outcome(Outcome.CALLBACK_REQUESTED)
        st.escalate_to_human = True
        st.note(f"wants a call in {language}")
        st.language = "en" if st.language == "en" else st.language
        self._finish(line("unsupported_language_close", self.sl, language=language))

    @function_tool()
    async def confirm_pending(
        self,
        context: RunContext,
        confirmed: Annotated[bool, Field(description="True if the caller said yes to your confirming question")],
    ) -> str | None:
        """The caller answered the confirming question you just asked ("Just to check, ...").

        Args:
            confirmed: True for yes, False for no or not sure.
        """
        if self._pending_action is None:
            return "Nothing is waiting for a yes. Carry on with the current step."
        intent, run = self._pending_action
        self._pending_action = None
        if confirmed:
            self._unclear_counts.pop(intent, None)
            self._on_task()
            self._log_intent(intent, None, "confirm", "confirmed")
            return await run()
        self._log_intent(intent, None, "confirm", "declined")
        return "They said no. Don't repeat the question. Ask one open question about what they'd like to do."

    @function_tool()
    async def switch_language(
        self,
        context: RunContext,
        language: Literal["en", "hi"],
        explicit: Annotated[bool, Field(description="True only if the caller asked for this language")],
        confidence: Confidence,
    ) -> str | None:
        """The caller asked for, or has clearly moved to, English ("en") or Hindi/Hinglish ("hi").

        Args:
            language: "en" for English, "hi" for Hindi or Hinglish.
            explicit: True only if they asked, like "Hindi mein baat karo" or "speak English please".
            confidence: How sure you are, 0 to 1, that they want to carry on in that language.
        """
        if language == self.state.language:
            return "Already in that language. Carry on."
        disagree = self._stt_lang is not None and self._stt_lang != language
        if explicit:
            action = "acted"
        elif disagree:
            action = "kept_stt_disagrees"
        elif self.bands.band("language_switch", confidence) == ACT:
            action = "acted"
        else:
            action = "kept"
        self._log_intent("language_switch", confidence, "explicit" if explicit else
                         self.bands.band("language_switch", confidence), action,
                         to=language, stt=self._stt_lang)
        if action != "acted":
            return "Keep the current language unless they ask for another. Carry on."
        self._set_language(language)
        self._lang_streak = 0
        await self._refresh()
        key = "en" if language == "en" else ("hi-latn" if self.hindi_script == "latn" else "hi-deva")
        return "Switched. " + LANGUAGE[key]

    @function_tool()
    async def add_note(
        self,
        context: RunContext,
        note: Annotated[str, Field(description="A short note for the team")],
    ) -> None:
        """Add a short note to the outcome record. Says nothing.

        Args:
            note: A short note for the team, without sensitive detail.
        """
        self.state.note(note)

    @function_tool()
    async def end_call(self, context: RunContext) -> None:
        """Say goodbye and end the call, once the caller has nothing else."""
        if self.state.outcome is None:
            self.state.set_outcome(Outcome.ABANDONED)
        self._finish(line("goodbye", self.sl, first_name=self.state.borrower.first_name))
