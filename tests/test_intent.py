from emi_agent.intent import ACT, CONFIRM, STAY, Bands


def test_high_risk_tier():
    b = Bands()
    assert b.band("promise", 0.85) == ACT
    assert b.band("promise", 0.8) == ACT
    assert b.band("promise", 0.65) == CONFIRM
    assert b.band("promise", 0.49) == STAY
    assert b.band("promise", None) == STAY


def test_low_risk_tier_acts_sooner():
    b = Bands()
    assert b.band("callback", 0.65) == ACT
    assert b.band("language_switch", 0.5) == CONFIRM
    assert b.band("off_script", 0.3) == STAY


def test_close_runner_up_forces_confirm():
    b = Bands()
    assert b.band("dispute", 0.85, runner_up=0.75) == CONFIRM
    assert b.band("dispute", 0.85, runner_up=0.6) == ACT


def test_bands_from_env_override(monkeypatch):
    monkeypatch.setenv("INTENT_ACT_PROMISE", "0.9")
    monkeypatch.setenv("INTENT_MARGIN", "0.2")
    b = Bands.from_env()
    assert b.band("promise", 0.85) == CONFIRM
    assert b.band("callback", 0.85, runner_up=0.7) == CONFIRM
