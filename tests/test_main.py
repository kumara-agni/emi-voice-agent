import datetime as dt

from emi_agent import main


def test_call_window_is_8_to_7():
    assert not main.in_call_window(dt.datetime(2026, 12, 11, 7, 59))
    assert main.in_call_window(dt.datetime(2026, 12, 11, 8, 0))
    assert main.in_call_window(dt.datetime(2026, 12, 11, 18, 59))
    assert not main.in_call_window(dt.datetime(2026, 12, 11, 19, 0))


def test_borrower_from_metadata_or_default():
    assert main.pick_borrower('{"borrower_id": "B003"}').id == "B003"
    assert main.pick_borrower(None).id == "B001"
    assert main.pick_borrower("not json").id == "B001"


async def test_session_builds_with_keys(monkeypatch):
    for k in ("SARVAM_API_KEY", "GOOGLE_API_KEY", "CARTESIA_API_KEY", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.setenv(k, "test")
    s = main.build_session(None, main.pick_borrower(None))
    assert s.options.user_away_timeout == 7.0
