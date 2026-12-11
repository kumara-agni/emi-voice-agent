from emi_agent.intent import ACT, CONFIRM, STAY, Bands


def test_bands_default():
    b = Bands()
    assert b.band("promise", 0.85) == ACT
    assert b.band("promise", 0.8) == ACT
    assert b.band("promise", 0.65) == CONFIRM
    assert b.band("promise", 0.49) == STAY
    assert b.band("promise", None) == STAY


def test_bands_from_env_with_override(monkeypatch):
    monkeypatch.setenv("INTENT_ACT", "0.75")
    monkeypatch.setenv("INTENT_ACT_PROMISE", "0.9")
    b = Bands.from_env()
    assert b.band("callback", 0.78) == ACT
    assert b.band("promise", 0.85) == CONFIRM
