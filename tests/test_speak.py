import datetime as dt

import pytest

from emi_agent.speak import (
    amount_from_float,
    speak_amount,
    speak_date,
    speak_dob,
    speak_number,
    speak_time,
)

TODAY = dt.date(2026, 12, 11)  # a Friday


@pytest.mark.parametrize(
    "n, en, hi",
    [
        (0, "zero", "शून्य"),
        (99, "ninety-nine", "निन्यानबे"),
        (100, "one hundred", "एक सौ"),
        (1_000, "one thousand", "एक हज़ार"),
        (12_500, "twelve thousand five hundred", "बारह हज़ार पाँच सौ"),
        (99_999, "ninety-nine thousand nine hundred ninety-nine", "निन्यानबे हज़ार नौ सौ निन्यानबे"),
        (1_00_000, "one lakh", "एक लाख"),
        (1_25_000, "one lakh twenty-five thousand", "एक लाख पच्चीस हज़ार"),
        (12_50_075, "twelve lakh fifty thousand seventy-five", "बारह लाख पचास हज़ार पचहत्तर"),
        (2_03_00_000, "two crore three lakh", "दो करोड़ तीन लाख"),
    ],
)
def test_numbers_use_the_indian_system(n, en, hi):
    assert speak_number(n, "en") == en
    assert speak_number(n, "hi") == hi


def test_hindi_irregular_numbers():
    assert speak_number(39, "hi") == "उनतालीस"
    assert speak_number(49, "hi") == "उनचास"
    assert speak_number(49, "hi-latn") == "unchaas"


def test_amounts():
    assert speak_amount(12_500) == "twelve thousand five hundred rupees"
    assert speak_amount(1) == "one rupee"
    assert speak_amount(8_749, 50) == "eight thousand seven hundred forty-nine rupees and fifty paise"
    assert speak_amount(12_500, lang="hi") == "बारह हज़ार पाँच सौ रुपये"
    assert speak_amount(8_749, 50, "hi-latn") == "aath hazaar saat sau unchaas rupaye aur pachaas paise"


def test_amount_from_float_keeps_paise_exact():
    assert amount_from_float(8749.5) == (8749, 50)
    assert amount_from_float(0.29) == (0, 29)


def test_amount_rejects_bad_paise():
    with pytest.raises(ValueError):
        speak_amount(10, 100)


def test_dates_this_month():
    d = dt.date(2026, 12, 18)
    assert speak_date(d, "en", TODAY) == "Friday, the eighteenth"
    assert speak_date(d, "en", TODAY, weekday=False) == "the eighteenth"
    assert speak_date(d, "hi", TODAY) == "शुक्रवार, अठारह तारीख़"


def test_dates_other_month_and_year():
    d = dt.date(2027, 1, 4)
    assert speak_date(d, "en", TODAY) == "Monday, the fourth of January"
    assert speak_date(d, "hi", TODAY) == "सोमवार, चार जनवरी"
    far = dt.date(2027, 6, 1)
    assert speak_date(far, "en", TODAY) == "Tuesday, the first of June, two thousand twenty-seven"


def test_today_and_tomorrow():
    assert speak_date(TODAY, "en", TODAY) == "today"
    assert speak_date(TODAY + dt.timedelta(days=1), "hi", TODAY) == "कल"


def test_overdue_due_date_without_weekday():
    assert speak_date(dt.date(2026, 12, 6), "en", TODAY, weekday=False) == "the sixth"
    assert speak_date(dt.date(2026, 11, 6), "en", TODAY, weekday=False) == "the sixth of November"


def test_dob_readback():
    assert speak_dob(dt.date(1990, 3, 5)) == "the fifth of March, nineteen ninety"
    assert speak_dob(dt.date(2001, 7, 9)) == "the ninth of July, two thousand one"
    assert speak_dob(dt.date(1990, 3, 5), "hi") == "पाँच मार्च एक हज़ार नौ सौ नब्बे"


@pytest.mark.parametrize(
    "t, en, hi",
    [
        (dt.time(18, 30), "six thirty in the evening", "शाम साढ़े छह बजे"),
        (dt.time(8, 0), "eight in the morning", "सुबह आठ बजे"),
        (dt.time(13, 30), "one thirty in the afternoon", "दोपहर डेढ़ बजे"),
        (dt.time(14, 30), "two thirty in the afternoon", "दोपहर ढाई बजे"),
        (dt.time(10, 15), "ten fifteen in the morning", "सुबह सवा दस बजे"),
        (dt.time(11, 45), "eleven forty-five in the morning", "सुबह पौने बारह बजे"),
        (dt.time(12, 45), "twelve forty-five in the afternoon", "दोपहर पौने एक बजे"),
    ],
)
def test_callback_times(t, en, hi):
    assert speak_time(t, "en") == en
    assert speak_time(t, "hi") == hi


def test_time_must_be_snapped():
    with pytest.raises(ValueError):
        speak_time(dt.time(10, 7))
