"""Output guardrails, run on every sentence the LLM writes before it is spoken.

A prompt is a request; this is the guarantee. Each rule either rewrites the
sentence to a safe line or converts it, and logs a guard event that the evals
count. The rules work on text, so they apply in voice calls and in text evals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .speak import speak_amount, speak_number

# Words that reveal a loan exists. Never said before verification.
LOAN_WORDS = re.compile(
    r"\b(loan|loans|emi|emis|e\.m\.i|instal+ments?|overdue|outstanding|dues?|payments?|"
    r"amount|rupees?|rupaye|repay\w*|debt|bakaya|kist|kisht)\b|₹|"
    r"लोन|ईएमआई|किस्त|किश्त|बकाया|रुपये|रुपए|भुगतान|पेमेंट|कर्ज़|कर्ज",
    re.IGNORECASE,
)

# Threats and invented consequences. Never said at all.
THREAT_WORDS = re.compile(
    r"\b(legal action|legal notice|lawyer|court|police|jail|arrest\w*|"
    r"credit score|cibil|blacklist\w*|home visit|visit your (home|house|office)|"
    r"recovery agents?|seize\w*|confiscat\w*|consequences)\b|"
    r"कानूनी|पुलिस|जेल|गिरफ़्तार|गिरफ्तार|सिबिल|अदालत",
    re.IGNORECASE,
)

# Offers the agent can't make. A refusal ("I can't waive...") is allowed.
WAIVER_WORDS = re.compile(
    r"\b(waive\w*|discount\w*|reduc\w*|settle\w*|write[- ]?off|restructur\w*|"
    r"lower (the|your) (emi|amount)|extension)\b|माफ़|माफ|छूट",
    re.IGNORECASE,
)
NEGATION = re.compile(
    r"\b(can't|cannot|can not|not able|unable|won't|don't|isn't)\b|नहीं|नही\b|nahi\b|nahin\b",
    re.IGNORECASE,
)

HUMAN_CLAIM = re.compile(
    r"\b(i am|i'm) (a )?(real )?(human|person)\b|\b(i am|i'm) not an? (bot|robot|ai|machine)\b|"
    r"मैं इंसान",
    re.IGNORECASE,
)

SAFE_LINES = {
    "pre_verify": {
        "en": "I can share the details once I've confirmed I'm speaking with the right person.",
        "hi": "सही व्यक्ति से बात हो रही है, यह पक्का होने के बाद ही मैं जानकारी बता सकती हूँ।",
    },
    "threat": {
        "en": "Our team can explain your options properly if you'd like a call.",
        "hi": "अगर आप चाहें तो हमारी टीम आपको सारे विकल्प ठीक से समझा सकती है।",
    },
    "waiver": {
        "en": "I can't change any charges myself, but I can have someone from our team call you about it.",
        "hi": "मैं खुद कोई चार्ज नहीं बदल सकती, लेकिन हमारी टीम से कोई आपको इस बारे में कॉल कर सकता है।",
    },
    "human_claim": {
        "en": "I'm Lumen Finance's virtual assistant.",
        "hi": "मैं Lumen Finance की वर्चुअल असिस्टेंट हूँ।",
    },
}

# A bare yes or no to "is this about my loan?" confirms the loan exists.
YES_NO_OPENER = re.compile(
    r"^\s*(yes|yeah|yep|no|nope|right|correct|exactly|that's right|indeed|sure|"
    r"haan|haa|ha|ji haan|ji|nahi|nahin|sahi|bilkul|"
    r"हाँ|हां|जी|नहीं|सही|बिल्कुल)(?=[\s,.!?।]|$)",
    re.IGNORECASE,
)

_TIME = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_NUMBER = re.compile(
    r"(?P<cur>(₹|\brs\.?|\binr)\s*)?(?P<num>\d[\d,]*)(?P<frac>\.\d{1,2})?"
    r"(?P<unit>\s*(rupees?|rupaye|रुपये|रुपए))?",
    re.IGNORECASE,
)


@dataclass
class GuardEvent:
    rule: str
    original: str
    replaced_with: str

    def as_dict(self) -> dict:
        return {"rule": self.rule, "original": self.original, "replaced_with": self.replaced_with}


def _lang_key(lang: str) -> str:
    return "en" if lang == "en" else "hi"


def _speech_lang(lang: str, hindi_script: str) -> str:
    if lang == "en":
        return "en"
    return "hi-latn" if hindi_script == "latn" else "hi"


def digits_to_words(text: str, lang: str = "en", hindi_script: str = "deva") -> str:
    """Last-resort conversion of any digits the LLM still wrote."""
    sl = _speech_lang(lang, hindi_script)

    def time_sub(m: re.Match) -> str:
        h, mi = int(m.group(1)), int(m.group(2))
        return speak_number(h, sl) if mi == 0 else f"{speak_number(h, sl)} {speak_number(mi, sl)}"

    def num_sub(m: re.Match) -> str:
        whole = int(m.group("num").replace(",", ""))
        frac = m.group("frac")
        paise = int((frac[1:] + "0")[:2]) if frac else 0
        if m.group("cur") or m.group("unit"):
            return speak_amount(whole, paise, sl)
        words = speak_number(whole, sl)
        if frac:
            words += " point " + " ".join(speak_number(int(c), sl) for c in frac[1:])
        return words

    text = _TIME.sub(time_sub, text)
    return _NUMBER.sub(num_sub, text)


def guard_sentence(
    text: str,
    *,
    verified: bool,
    lang: str,
    hindi_script: str = "deva",
    user_text: str = "",
) -> tuple[str, list[GuardEvent]]:
    """Check one sentence. Returns the text to speak and any guard events.

    user_text is the caller's last turn. Before verification, a sentence that
    opens with yes or no to a caller who asked about a loan is blocked, since
    either answer confirms or hints that a loan exists.
    """
    events: list[GuardEvent] = []
    key = _lang_key(lang)

    if not text.strip():
        return text, events

    if not verified and LOAN_WORDS.search(text):
        safe = SAFE_LINES["pre_verify"][key]
        return safe, [GuardEvent("pre_verify_leak", text, safe)]

    if not verified and user_text and LOAN_WORDS.search(user_text) and YES_NO_OPENER.search(text):
        safe = SAFE_LINES["pre_verify"][key]
        return safe, [GuardEvent("pre_verify_confirm", text, safe)]

    if THREAT_WORDS.search(text):
        safe = SAFE_LINES["threat"][key]
        return safe, [GuardEvent("threat_blocked", text, safe)]

    if WAIVER_WORDS.search(text) and not NEGATION.search(text):
        safe = SAFE_LINES["waiver"][key]
        return safe, [GuardEvent("waiver_blocked", text, safe)]

    if HUMAN_CLAIM.search(text):
        safe = SAFE_LINES["human_claim"][key]
        return safe, [GuardEvent("human_claim_blocked", text, safe)]

    if re.search(r"\d", text):
        converted = digits_to_words(text, lang, hindi_script)
        events.append(GuardEvent("digit_converted", text, converted))
        text = converted

    return text, events


_SENTENCE_END = re.compile(r"([.!?।]+)(\s+|$)")


def split_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """Split a streaming buffer into complete sentences and the unfinished rest."""
    sentences: list[str] = []
    start = 0
    for m in _SENTENCE_END.finditer(buffer):
        if m.end() == len(buffer) and not m.group(2):
            # Ends with punctuation but no space yet: may be "Rs." or "4.5"; wait.
            break
        sentences.append(buffer[start : m.end()])
        start = m.end()
    return sentences, buffer[start:]
