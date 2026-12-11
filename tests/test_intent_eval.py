"""Intent eval metrics on synthetic predictions, and one prediction through a scripted model."""

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

import intent_eval as ie  # noqa: E402
from emi_agent.borrowers import load_borrowers  # noqa: E402
from emi_agent.intent import Bands  # noqa: E402
from scripted_llm import Call, ScriptedLLM  # noqa: E402


def row(intent, pred, conf, lang="en", clarity="clear", runner_up=None):
    return {"intent": intent, "pred": pred, "confidence": conf, "runner_up": runner_up,
            "lang": lang, "clarity": clarity, "text": "x"}


def test_turns_file_is_well_formed():
    turns = yaml.safe_load((Path(ie.ROOT) / "evals" / "intent_turns.yaml").read_text())["turns"]
    allowed = set(ie.TOOL_INTENT.values()) | {"none"}
    assert len(turns) >= 120
    for t in turns:
        assert t["intent"] in allowed and t["clarity"] in ("clear", "ambiguous") and t["lang"] in ("en", "hi", "hinglish")


def test_accuracy_and_confusion():
    rows = [row("promise", "promise", 0.9), row("promise", "pay_now", 0.85, lang="hi"), row("none", "none", None)]
    assert ie.accuracy(rows)["all"] == round(2 / 3, 3)
    assert ie.accuracy(rows, "lang") == {"en": 1.0, "hi": 0.0}
    assert ie.confusion(rows)["promise"] == {"promise": 1, "pay_now": 1}


def test_calibration_perfect_and_overconfident():
    good = [row("promise", "promise", 0.95)] * 10
    assert ie.calibration(good)["ece"] == 0.05
    bad = [row("promise", "pay_now", 0.95)] * 10
    assert ie.calibration(bad)["ece"] == 0.95


def test_wrong_reading_caught_by_margin():
    bands = Bands.from_env()
    rows = [row("promise", "pay_now", 0.9, runner_up=0.85), row("promise", "pay_now", 0.9)]
    assert ie.wrong_but_acted(rows, bands) == {"confirm": 1, "act": 1}


def test_sweep_picks_lowest_safe_threshold():
    rows = [row("promise", "promise", 0.9)] * 30 + [row("dispute", "promise", 0.6)] * 5
    res = ie.sweep(rows, ["promise"])
    assert res["pick"] == 0.65  # 0.5 and 0.6 still act on the wrong 0.6 readings


async def test_predict_maps_tool_to_intent():
    llm = ScriptedLLM([Call("record_promise", {"kind": "weekday", "weekday": "friday", "confidence": 0.82,
                                               "runner_up": 0.3})])
    out = await ie.predict(llm, load_borrowers()["B001"], {"text": "Friday ko kar dunga", "lang": "hinglish"})
    assert out["pred"] == "promise" and out["confidence"] == 0.82 and out["runner_up"] == 0.3
