"""Turn amounts, dates and times into words a TTS engine reads like a person.

The LLM never writes numbers. Code renders every amount, date and time in the
caller's language, so "₹1,25,000" is always "one lakh twenty-five thousand
rupees" and never "one hundred twenty-five thousand".

Languages:
    "en"      Indian English
    "hi"      Hindi in Devanagari (default for Hindi and Hinglish calls)
    "hi-latn" Hindi in Latin script, for TTS voices that read it better
"""

from __future__ import annotations

import datetime as dt

# --- English ---------------------------------------------------------------

_EN_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()

_EN_ORDINALS = (
    "_ first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth "
    "twenty-first twenty-second twenty-third twenty-fourth twenty-fifth twenty-sixth "
    "twenty-seventh twenty-eighth twenty-ninth thirtieth thirty-first"
).split()

_EN_MONTHS = (
    "_ January February March April May June July August September October November December"
).split()
_EN_WEEKDAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()

# --- Hindi -----------------------------------------------------------------
# Hindi numbers under 100 follow no pattern (39 is उनतालीस, 49 is उनचास),
# so they are a lookup table.

_HI_DEVA = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ "
    "दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस "
    "तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस "
    "चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास "
    "पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ "
    "साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर "
    "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी "
    "अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी "
    "नब्बे इक्यानबे बानबे तिरानबे चौरानबे पंचानबे छियानबे सत्तानबे अट्ठानबे निन्यानबे"
).split()

_HI_LATN = (
    "shunya ek do teen chaar paanch chhah saat aath nau "
    "das gyaarah baarah terah chaudah pandrah solah satrah athaarah unnees "
    "bees ikkees baaees teyees chaubees pachchees chhabbees sattaaees atthaaees untees "
    "tees ikattees battees taintees chauntees paintees chhattees saintees adtees untaalees "
    "chaalees iktaalees bayaalees taintaalees chavaalees paintaalees chhiyaalees saintaalees "
    "adtaalees unchaas "
    "pachaas ikyaavan baavan tirpan chauvan pachpan chhappan sattaavan atthaavan unsath "
    "saath iksath baasath tirsath chausath painsath chhiyaasath sadsath adsath unhattar "
    "sattar ikhattar bahattar tihattar chauhattar pachhattar chhihattar sathattar athhattar unaasi "
    "assi ikyaasi bayaasi tiraasi chauraasi pachaasi chhiyaasi sattaasi atthaasi navaasi "
    "nabbe ikyaanbe baanbe tiraanbe chauraanbe panchaanbe chhiyaanbe sattaanbe atthaanbe ninyaanbe"
).split()

assert len(_HI_DEVA) == 100 and len(_HI_LATN) == 100

_HI_UNITS = {
    "hi": {"sau": "सौ", "hazaar": "हज़ार", "lakh": "लाख", "crore": "करोड़"},
    "hi-latn": {"sau": "sau", "hazaar": "hazaar", "lakh": "lakh", "crore": "crore"},
}
_HI_WORDS = {
    "hi": {
        "rupees": "रुपये", "paise": "पैसे", "and": "और", "today": "आज", "tomorrow": "कल",
        "date": "तारीख़", "baje": "बजे", "morning": "सुबह", "afternoon": "दोपहर",
        "evening": "शाम", "sava": "सवा", "saadhe": "साढ़े", "paune": "पौने",
        "dedh": "डेढ़", "dhaai": "ढाई",
    },
    "hi-latn": {
        "rupees": "rupaye", "paise": "paise", "and": "aur", "today": "aaj", "tomorrow": "kal",
        "date": "tareekh", "baje": "baje", "morning": "subah", "afternoon": "dopahar",
        "evening": "shaam", "sava": "sava", "saadhe": "saadhe", "paune": "paune",
        "dedh": "dedh", "dhaai": "dhaai",
    },
}
_HI_MONTHS = {
    "hi": "_ जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split(),
    "hi-latn": (
        "_ January February March April May June July August September October November December"
    ).split(),
}
_HI_WEEKDAYS = {
    "hi": "सोमवार मंगलवार बुधवार गुरुवार शुक्रवार शनिवार रविवार".split(),
    "hi-latn": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
}

SUPPORTED = ("en", "hi", "hi-latn")


def _check_lang(lang: str) -> str:
    if lang not in SUPPORTED:
        raise ValueError(f"unsupported language {lang!r}; use one of {SUPPORTED}")
    return lang


# --- Numbers ---------------------------------------------------------------


def _en_below_100(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    tens, ones = divmod(n, 10)
    return _EN_TENS[tens] + (f"-{_EN_ONES[ones]}" if ones else "")


def _en_below_1000(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    parts = []
    if hundreds:
        parts.append(f"{_EN_ONES[hundreds]} hundred")
    if rest:
        parts.append(_en_below_100(rest))
    return " ".join(parts)


def _hi_below_100(n: int, lang: str) -> str:
    return (_HI_DEVA if lang == "hi" else _HI_LATN)[n]


def _hi_below_1000(n: int, lang: str) -> str:
    hundreds, rest = divmod(n, 100)
    parts = []
    if hundreds:
        parts.append(f"{_hi_below_100(hundreds, lang)} {_HI_UNITS[lang]['sau']}")
    if rest:
        parts.append(_hi_below_100(rest, lang))
    return " ".join(parts)


def speak_number(n: int, lang: str = "en") -> str:
    """A whole number in the Indian system: crore, lakh, thousand."""
    _check_lang(lang)
    if n < 0:
        raise ValueError("negative numbers are not spoken")
    if n == 0:
        return _EN_ONES[0] if lang == "en" else _hi_below_100(0, lang)

    crore, rest = divmod(n, 10_000_000)
    lakh, rest = divmod(rest, 100_000)
    thousand, rest = divmod(rest, 1_000)

    parts: list[str] = []
    if lang == "en":
        if crore:
            parts.append(f"{speak_number(crore, lang)} crore")
        if lakh:
            parts.append(f"{_en_below_100(lakh)} lakh")
        if thousand:
            parts.append(f"{_en_below_100(thousand)} thousand")
        if rest:
            parts.append(_en_below_1000(rest))
    else:
        units = _HI_UNITS[lang]
        if crore:
            parts.append(f"{speak_number(crore, lang)} {units['crore']}")
        if lakh:
            parts.append(f"{_hi_below_100(lakh, lang)} {units['lakh']}")
        if thousand:
            parts.append(f"{_hi_below_100(thousand, lang)} {units['hazaar']}")
        if rest:
            parts.append(_hi_below_1000(rest, lang))
    return " ".join(parts)


def speak_amount(rupees: int, paise: int = 0, lang: str = "en") -> str:
    """Money, never rounded. Paise are said only when there are some."""
    _check_lang(lang)
    if not 0 <= paise <= 99:
        raise ValueError("paise must be between 0 and 99")
    if lang == "en":
        text = f"{speak_number(rupees, lang)} {'rupee' if rupees == 1 else 'rupees'}"
        if paise:
            text += f" and {speak_number(paise, lang)} paise"
        return text
    words = _HI_WORDS[lang]
    text = f"{speak_number(rupees, lang)} {words['rupees']}"
    if paise:
        text += f" {words['and']} {speak_number(paise, lang)} {words['paise']}"
    return text


def amount_from_float(value: float) -> tuple[int, int]:
    """Split 8749.5 into (8749, 50) without float rounding errors."""
    total_paise = round(value * 100)
    return divmod(total_paise, 100)


# --- Dates -----------------------------------------------------------------


def speak_date(
    date: dt.date,
    lang: str = "en",
    today: dt.date | None = None,
    weekday: bool = True,
) -> str:
    """A date the way people say it.

    Read-backs keep the weekday so a wrong guess is easy to catch. Due dates in
    the purpose line pass ``weekday=False``.
    """
    _check_lang(lang)
    today = today or dt.date.today()
    delta = (date - today).days

    if weekday and delta == 0:
        return "today" if lang == "en" else _HI_WORDS[lang]["today"]
    if weekday and delta == 1:
        return "tomorrow" if lang == "en" else _HI_WORDS[lang]["tomorrow"]

    same_month = date.year == today.year and date.month == today.month
    show_year = date.year != today.year and abs(delta) > 60

    if lang == "en":
        text = f"the {_EN_ORDINALS[date.day]}"
        if not same_month:
            text += f" of {_EN_MONTHS[date.month]}"
        if show_year:
            text += f", {speak_number(date.year, 'en')}"
        if weekday:
            text = f"{_EN_WEEKDAYS[date.weekday()]}, {text}"
        return text

    day = speak_number(date.day, lang)
    if same_month:
        text = f"{day} {_HI_WORDS[lang]['date']}"
    else:
        text = f"{day} {_HI_MONTHS[lang][date.month]}"
    if show_year:
        text += f" {speak_number(date.year, lang)}"
    if weekday:
        text = f"{_HI_WEEKDAYS[lang][date.weekday()]}, {text}"
    return text


def speak_dob(date: dt.date, lang: str = "en") -> str:
    """A date of birth read back in full, for the verification read-back."""
    _check_lang(lang)
    if lang == "en":
        return (
            f"the {_EN_ORDINALS[date.day]} of {_EN_MONTHS[date.month]}, "
            f"{_speak_year_en(date.year)}"
        )
    return (
        f"{speak_number(date.day, lang)} {_HI_MONTHS[lang][date.month]} "
        f"{speak_number(date.year, lang)}"
    )


def _speak_year_en(year: int) -> str:
    """1990 is "nineteen ninety", 2005 is "two thousand five"."""
    if 2000 <= year < 2010:
        return speak_number(year, "en")
    first, last = divmod(year, 100)
    if last == 0:
        return f"{_en_below_100(first)} hundred"
    if last < 10:
        return f"{_en_below_100(first)} oh {_EN_ONES[last]}"
    return f"{_en_below_100(first)} {_en_below_100(last)}"


# --- Times -----------------------------------------------------------------


def _period(hour: int) -> str:
    if hour < 12:
        return "morning"
    if hour < 16:
        return "afternoon"
    return "evening"


def speak_time(time: dt.time, lang: str = "en") -> str:
    """A callback time. Minutes are expected on a quarter hour.

    Hindi uses its own words: sava (quarter past), saadhe (half past), paune
    (quarter to), and dedh and dhaai for 1:30 and 2:30.
    """
    _check_lang(lang)
    if time.minute % 15:
        raise ValueError("speak_time expects a time snapped to 15 minutes")
    hour12 = time.hour % 12 or 12
    period = _period(time.hour)

    if lang == "en":
        if time.minute == 0:
            spoken = _en_below_100(hour12)
        else:
            spoken = f"{_en_below_100(hour12)} {_en_below_100(time.minute)}"
        return f"{spoken} in the {period}"

    words = _HI_WORDS[lang]

    def hour_word(h: int) -> str:
        return _hi_below_100(h, lang)

    if time.minute == 0:
        spoken = hour_word(hour12)
    elif time.minute == 15:
        spoken = f"{words['sava']} {hour_word(hour12)}"
    elif time.minute == 30:
        if hour12 == 1:
            spoken = words["dedh"]
        elif hour12 == 2:
            spoken = words["dhaai"]
        else:
            spoken = f"{words['saadhe']} {hour_word(hour12)}"
    else:  # 45
        spoken = f"{words['paune']} {hour_word(hour12 % 12 + 1)}"
    return f"{words[period]} {spoken} {words['baje']}"
