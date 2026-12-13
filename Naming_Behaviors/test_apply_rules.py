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


LEG = {"feature": "leg_tilt_window", "op": ">=", "value": 15, "tolerance": 5}
TORSO = {"feature": "torso_tilt_window", "op": ">=", "value": 15, "tolerance": 5}
ANY_RULE = {"conditions": [{"any_of": [LEG, TORSO], "role": "required"},
                           {"feature": "posture_duration", "op": ">=", "value": 8, "tolerance": 0, "role": "required"}],
            "confidence": {"supporting_weight": 0.5}}


def test_any_of_both_known():
    r = re_.evaluate(ANY_RULE, {"leg_tilt_window": 12.5, "torso_tilt_window": 20, "posture_duration": 10})
    key = "leg_tilt_window_or_torso_tilt_window"
    assert r["status"] == "evaluated" and r["scores"][key] == 1.0  # max(0.5, 1.0)
    assert approx(r["member_scores"]["leg_tilt_window"], 0.5) and r["member_scores"]["torso_tilt_window"] == 1.0
    assert not r["partial"]


def test_any_of_one_unknown():
    r = re_.evaluate(ANY_RULE, {"leg_tilt_window": math.nan, "torso_tilt_window": 12.5, "posture_duration": 10})
    assert r["status"] == "evaluated" and approx(r["scores"]["leg_tilt_window_or_torso_tilt_window"], 0.5)
    assert r["partial"] and "leg_tilt_window" in r["missing_features"]
    assert approx(r["confidence"], 0.5)


def test_any_of_both_unknown():
    r = re_.evaluate(ANY_RULE, {"leg_tilt_window": math.nan, "torso_tilt_window": math.nan, "posture_duration": 10})
    assert r["status"] == "cannot_evaluate" and math.isnan(r["confidence"])


CONTACT = {"feature": "support_contact", "op": "==", "value": ["object", "surface"], "tolerance": 0}
ALL_FB_RULE = {"conditions": [
    {"feature": "balance_offset", "op": ">", "value": 0.05, "tolerance": 0.03, "role": "required",
     "fallback": {"all_of": [TORSO, CONTACT], "confidence_cap": 0.5}},
    {"feature": "posture_duration", "op": ">=", "value": 8, "tolerance": 0, "role": "required"}],
    "confidence": {"supporting_weight": 0.5}}


def test_all_of_fallback_capped():
    r = re_.evaluate(ALL_FB_RULE, {"balance_offset": math.nan, "torso_tilt_window": 20,
                                   "support_contact": "object", "posture_duration": 10})
    assert r["status"] == "evaluated" and r["route"] == "fallback:torso_tilt_window_and_support_contact"
    assert r["scores"]["balance_offset"] == 1.0 and r["confidence"] <= 0.5 and approx(r["confidence"], 0.5)


def test_all_of_fallback_member_unknown():
    r = re_.evaluate(ALL_FB_RULE, {"balance_offset": math.nan, "torso_tilt_window": 20,
                                   "support_contact": math.nan, "posture_duration": 10})
    assert r["status"] == "cannot_evaluate" and math.isnan(r["confidence"])


WHEN_TEXT = "hip_angle_window < 125 and folded_leg_count >= 1"
WHEN_RULE = {"behavior": "leaning",
             "conditions": [{"feature": "posture_duration", "op": ">=", "value": 8, "tolerance": 0, "role": "required"}],
             "exclusions": [{"when": WHEN_TEXT}],
             "needs_features": ["hip_angle_window", "folded_leg_count"],
             "confidence": {"supporting_weight": 0.5}}


def test_when_exclusion():
    r = re_.evaluate(WHEN_RULE, {"posture_duration": 10, "hip_angle_window": 100, "folded_leg_count": 2})
    assert r["status"] == "excluded" and r["excluded_by"] == f"when: {WHEN_TEXT}"
    r = re_.evaluate(WHEN_RULE, {"posture_duration": 10, "hip_angle_window": 140, "folded_leg_count": 2})
    assert r["excluded_by"] is None and r["status"] == "evaluated"
    r = re_.evaluate(WHEN_RULE, {"posture_duration": 10, "hip_angle_window": math.nan, "folded_leg_count": 2})
    assert r["excluded_by"] is None and r["status"] == "evaluated"  # unknown doesn't fire


def test_leaning_unsupported_formats():
    import importlib.util
    import json
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("a71", here / "7.1_apply_rules.py")
    a71 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a71)
    rule = json.load(open(here.parent / "Behaviors" / "Leaning" / "rules.json"))
    assert a71.unsupported_formats(rule) == [], a71.unsupported_formats(rule)
    assert a71.posture_condition(rule) is rule["conditions"][0]  # the any_of tilt group


# ---------------------------------------------------------------- tilts and the posture condition (registry)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Detection" / "features"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import body_geometry as bg  # noqa: E402
import feature_registry as fr  # noqa: E402


def synthetic_camera(pitch_deg):
    """1920 x 1080 pinhole, 6 m above the ground, looking along +y and pitch_deg below the horizon."""
    K = np.array([[1000.0, 0, 960], [0, 1000, 540], [0, 0, 1]])
    a = math.radians(pitch_deg)
    xc, zc = np.array([1.0, 0, 0]), np.array([0, math.cos(a), -math.sin(a)])
    R = np.vstack([xc, np.cross(zc, xc), zc])  # rows: camera x (right), y (down), z (forward) in world
    C = np.array([0, 0, 6.0])
    return bg.Camera(K, R, -R @ C)


def project(cam, P):
    q = (cam.K @ (cam.R @ np.asarray(P, float).T + cam.t[:, None])).T
    return q[:, :2] / q[:, 2:]


def test_tilt_vertical_is_zero():
    cam = synthetic_camera(30)
    base = np.array([[x, y, 0] for x in (-6, 0, 6) for y in (6, 12, 20)], float)
    low, high = project(cam, base), project(cam, base + [0, 0, 1.7])
    assert (low[:, 0].min() < 500) and (low[:, 0].max() > 1400)  # spread across the image
    t = fr._tilts(cam, low, high)
    assert np.all(t < 0.5), t


def test_tilt_lean_across_view():
    # a sideways lean reads as atan(tan(lean) / cos(d)) in the image, d = how steeply the camera
    # looks down at the person; at 30 m from a 6 m camera d ~ 11 deg, so 20 deg reads ~20.4
    cam = synthetic_camera(11)
    lean = math.radians(20)
    base = np.array([[0, 30, 0]], float)
    top = base + 1.7 * np.array([math.sin(lean), 0, math.cos(lean)])
    t = fr._tilts(cam, project(cam, base), project(cam, top))[0]
    assert abs(t - 20) < 1.0, t
    assert math.isnan(fr._tilts(cam, np.array([[np.nan, np.nan]]), project(cam, top))[0])


def test_holds_any_of_tilt():
    cond = {"any_of": [{"feature": "leg_tilt_window", "op": ">=", "value": 15, "tolerance": 5},
                       {"feature": "torso_tilt_window", "op": ">=", "value": 15, "tolerance": 5}], "role": "required"}
    f = pd.DataFrame({"leg_tilt": [np.nan, 10, np.nan, 3], "torso_tilt": [18, np.nan, np.nan, 20],
                      "hip_angle": [170, 170, 170, 170]})
    holds, known = fr._holds(f, {"posture_condition": cond})
    assert holds.tolist() == [True, False, False, True] and known.tolist() == [True, True, False, True]
    # older callers: hip_condition only
    holds, known = fr._holds(f, {"hip_condition": {"op": ">=", "value": 130}})
    assert holds.all() and known.all()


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
