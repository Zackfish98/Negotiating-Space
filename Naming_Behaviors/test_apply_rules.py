"""Tests for rule_engine.py (7.1's scoring and `when` parsing).

HOW TO USE: press Run (play button). Prints each test and PASS / FAIL; no Terminal input.
(Also runs under pytest.)
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rule_engine as re_

FEATS = ["hip_angle_window", "episode_displacement", "posture_duration", "folded_leg_count",
         "seat_context", "support_contact", "mobility_device", "speed_median", "speed_cv",
         "path_straightness", "enters_site", "exits_site", "visible_leg_count"]


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol


def test_tolerance_fade():
    assert re_.score(130, ">=", 130, 5) == 1.0
    assert approx(re_.score(127.5, ">=", 130, 5), 0.5)
    assert re_.score(125, ">=", 130, 5) == 0.0
    assert re_.score(0.7, "<=", 0.6, 0.2) is not None and approx(re_.score(0.7, "<=", 0.6, 0.2), 0.5)
    assert re_.score(4.99, ">=", 5, 0) == 0.0  # no tolerance: a hard edge


def test_between():
    assert re_.score(80, "between", [30, 125], 10) == 1.0
    assert approx(re_.score(130, "between", [30, 125], 10), 0.5)
    assert approx(re_.score(25, "between", [30, 125], 10), 0.5)
    assert re_.score(140, "between", [30, 125], 10) == 0.0


def test_list_values():
    assert re_.score("improvised", "==", ["furniture", "improvised"]) == 1.0
    assert re_.score("ground", "==", ["furniture", "improvised"]) == 0.0
    assert re_.score(True, "==", True) == 1.0 and re_.score("True", "==", True) == 1.0
    assert re_.score(float("nan"), "==", ["furniture"]) is None


RULE = {
    "conditions": [
        {"feature": "hip_angle_window", "op": "between", "value": [30, 125], "tolerance": 10, "role": "required"},
        {"feature": "posture_duration", "op": ">=", "value": 5, "tolerance": 0, "role": "required"},
        {"feature": "folded_leg_count", "op": ">=", "value": 1, "tolerance": 0, "role": "supporting"},
        {"feature": "seat_context", "op": "==", "value": ["furniture", "improvised"], "role": "supporting"},
    ],
    "exclusions": [{"feature": "mobility_device", "op": "==", "value": ["wheelchair", "bicycle"]}],
    "confidence": {"supporting_weight": 0.5},
}


def test_unknown_supporting():
    r = re_.evaluate(RULE, {"hip_angle_window": 90, "posture_duration": 12, "folded_leg_count": 2,
                            "seat_context": math.nan, "mobility_device": math.nan})
    assert r["status"] == "evaluated" and r["partial"] and r["missing_features"] == ["seat_context"]
    assert approx(r["sup_score"], 0.75)  # (1 + 0.5) / 2
    assert approx(r["confidence"], 1.0 * (0.5 + 0.5 * 0.75))


def test_unknown_required():
    r = re_.evaluate(RULE, {"hip_angle_window": math.nan, "posture_duration": 12, "folded_leg_count": 2})
    assert r["status"] == "cannot_evaluate" and math.isnan(r["confidence"])


def test_exclusion():
    r = re_.evaluate(RULE, {"hip_angle_window": 90, "posture_duration": 12, "folded_leg_count": 2,
                            "seat_context": "furniture", "mobility_device": "wheelchair"})
    assert r["status"] == "excluded" and r["confidence"] == 0.0 and r["excluded_by"] == "mobility_device"
    r = re_.evaluate(RULE, {"hip_angle_window": 90, "posture_duration": 12, "mobility_device": math.nan})
    assert r["excluded_by"] is None  # unknown doesn't fire


def ev(text, values, self_=False, windows=None, name="sitting"):
    return re_.parse_when(text, FEATS, name).ev({"values": values, "self": self_, "windows": windows})


def test_between_and_in_parsing():
    assert ev("episode_displacement <= 0.6 and hip_angle_window between 125 and 160",
              {"episode_displacement": 0.3, "hip_angle_window": 140}) is True
    assert ev("episode_displacement <= 0.6 and hip_angle_window between 125 and 160",
              {"episode_displacement": 0.3, "hip_angle_window": 100}) is False
    assert ev("mobility_device in [bicycle, scooter]", {"mobility_device": "scooter"}) is True
    assert ev("mobility_device in [bicycle, scooter]", {"mobility_device": math.nan}) is None
    assert ev("speed_median < 1.0 and (speed_cv >= 0.35 or path_straightness <= 0.8)",
              {"speed_median": 0.8, "speed_cv": 0.1, "path_straightness": 0.5}) is True
    assert ev("enters_site == false or exits_site == false", {"enters_site": True, "exits_site": False}) is True
    assert ev("hip_angle_window < 125 and folded_leg_count == 0 and duration >= 5",
              {"hip_angle_window": 110, "folded_leg_count": 0, "posture_duration": 6}) is True


def test_strict_comparisons_in_expressions():
    assert ev("visible_leg_count < 2", {"visible_leg_count": 2}) is False
    assert ev("visible_leg_count < 2", {"visible_leg_count": 1}) is True
    assert ev("hip_angle_window > 160", {"hip_angle_window": 160}) is False
    assert ev("hip_angle_window >= 160", {"hip_angle_window": 160}) is True


def test_self_name_and_unknown():
    assert ev("sitting and seat_context == none", {"seat_context": "none"}, self_=True) is True
    assert ev("sitting and seat_context == none", {"seat_context": math.nan}, self_=True) is None
    assert ev("sitting and seat_context == none", {"seat_context": math.nan}, self_=False) is False


def test_unparsed():
    for text in ["sitting judged by height_ratio_to_standing without visible knees",
                 "standing episode inside a traveling_through track's stop"]:
        try:
            re_.parse_when(text, FEATS, "sitting" if text.startswith("sitting") else "standing")
            raise AssertionError(f"should be unparsed: {text}")
        except re_.Unparsed:
            pass


def test_for_n_seconds():
    text = "hip_angle_window between 130 and 160 and support_contact == none for >= 5 s"
    wins = [(0, 5, {"hip_angle_window": 140}), (2.5, 7.5, {"hip_angle_window": 145}), (5, 10, {"hip_angle_window": 170})]
    vals = {"support_contact": "none"}
    assert ev(text, vals, windows=wins, name="standing") is True  # 0-7.5 s holds
    wins_short = [(0, 5, {"hip_angle_window": 170}), (2.5, 7.5, {"hip_angle_window": 145}), (5, 10, {"hip_angle_window": 170})]
    assert ev("hip_angle_window between 130 and 160 for >= 6 s", {}, windows=wins_short, name="standing") is False
    assert ev(text, {"support_contact": math.nan}, windows=wins, name="standing") is None  # unknown: doesn't fire


SIT_FB = {"feature": "shoulder_height_ratio_local", "op": "<=", "value": 0.8, "tolerance": 0.05, "confidence_cap": 0.7}
STAND_FB = {"feature": "shoulder_height_ratio_local", "op": ">=", "value": 0.9, "tolerance": 0.05, "confidence_cap": 0.7}


def fb_rule(hip_cond):
    return {"conditions": [dict(hip_cond, role="required"),
                           {"feature": "posture_duration", "op": ">=", "value": 5, "tolerance": 0, "role": "required"},
                           {"feature": "folded_leg_count", "op": ">=", "value": 1, "tolerance": 0, "role": "supporting"}],
            "confidence": {"supporting_weight": 0.5}}


SIT_FB_RULE = fb_rule({"feature": "hip_angle_window", "op": "between", "value": [30, 125], "tolerance": 10, "fallback": SIT_FB})
STAND_FB_RULE = fb_rule({"feature": "hip_angle_window", "op": ">=", "value": 130, "tolerance": 5, "fallback": STAND_FB})


def test_fallback_primary_known():
    r = re_.evaluate(SIT_FB_RULE, {"hip_angle_window": 90, "posture_duration": 10, "folded_leg_count": 2,
                                   "shoulder_height_ratio_local": 1.0})  # fallback ignored when primary known
    assert r["route"] == "primary" and approx(r["confidence"], 1.0)


def test_fallback_used_and_capped():
    r = re_.evaluate(SIT_FB_RULE, {"hip_angle_window": math.nan, "posture_duration": 10, "folded_leg_count": 2,
                                   "shoulder_height_ratio_local": 0.66})
    assert r["status"] == "evaluated" and r["route"] == "fallback:shoulder_height_ratio_local"
    assert r["scores"]["hip_angle_window"] == 1.0 and approx(r["confidence"], 0.7)  # 1.0 capped at 0.7
    assert "hip_angle_window" not in r["missing_features"]


def test_fallback_both_unknown():
    r = re_.evaluate(SIT_FB_RULE, {"hip_angle_window": math.nan, "posture_duration": 10,
                                   "shoulder_height_ratio_local": math.nan})
    assert r["status"] == "cannot_evaluate" and math.isnan(r["confidence"])


def test_fallback_sitting_op():
    r = re_.evaluate(SIT_FB_RULE, {"hip_angle_window": math.nan, "posture_duration": 10, "folded_leg_count": 2,
                                   "shoulder_height_ratio_local": 0.825})  # halfway through the 0.05 fade
    assert approx(r["scores"]["hip_angle_window"], 0.5) and approx(r["confidence"], 0.5)
    r = re_.evaluate(SIT_FB_RULE, {"hip_angle_window": math.nan, "posture_duration": 10,
                                   "shoulder_height_ratio_local": 0.95})
    assert r["confidence"] == 0.0


def test_fallback_standing_op():
    r = re_.evaluate(STAND_FB_RULE, {"hip_angle_window": math.nan, "posture_duration": 10, "folded_leg_count": 0,
                                     "shoulder_height_ratio_local": 1.0})
    assert r["route"] == "fallback:shoulder_height_ratio_local" and r["scores"]["hip_angle_window"] == 1.0
    assert approx(r["confidence"], 0.5)  # req 1 * (0.5 + 0.5 * 0): folded legs fail the supporting test; under the cap
    r = re_.evaluate(STAND_FB_RULE, {"hip_angle_window": math.nan, "posture_duration": 10, "folded_leg_count": 1,
                                     "shoulder_height_ratio_local": 0.875})
    assert approx(r["scores"]["hip_angle_window"], 0.5)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS  {n}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {n}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed} of {len(tests)} passed")
    raise SystemExit(1 if failed else 0)
