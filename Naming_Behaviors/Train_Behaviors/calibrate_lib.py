"""Review scoring of the rules: loading the answers (Behaviors/<Name>/annotations.csv, from 9.1), the pass line,
right / wrong / missed per behavior, and the small statistics the calibration notebook uses. Used by
Train_Behaviors/calibrate_rules.ipynb and by the experiment bench (Test/experiments/run_study.py), so both score
the same way.

Behavior items (BEHAVIOR_ITEMS) answer "was the behavior really happening?"; at the pass line the rule passes an
instance when its confidence >= pass_line:
    right   passes and yes, or does not pass and no
    wrong   passes but no      (wrongly counted)
    missed  does not pass but yes (a real one missed)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

BEHAVIOR_ITEMS = ["borderline", "confident_pass", "confident_fail", "disagree_overlap"]


def wilson(k, n, z=1.96):
    """95% range for a share k / n (Wilson): honest with few answers."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def share(k, n):
    lo, hi = wilson(k, n)
    return f"{k} of {n} ({k / n:.0%}; likely {lo:.0%}-{hi:.0%})" if n else "no answers"


def auc(yes, no):
    """Chance that a random 'yes' value is above a random 'no' value (0.5 = no separation)."""
    yes, no = np.asarray(yes, float), np.asarray(no, float)
    if not len(yes) or not len(no):
        return np.nan
    r = pd.Series(np.r_[yes, no]).rank().to_numpy()
    return (r[: len(yes)].sum() - len(yes) * (len(yes) + 1) / 2) / (len(yes) * len(no))


def auc_range(yes, no, rng, n_boot):
    yes, no = np.asarray(yes, float), np.asarray(no, float)
    if len(yes) < 2 or len(no) < 2:
        return (np.nan, np.nan)
    b = [auc(rng.choice(yes, len(yes)), rng.choice(no, len(no))) for _ in range(n_boot)]
    return tuple(np.nanpercentile(b, [2.5, 97.5]))


def sep_range(lo, hi):
    # AUC range -> separation range (|2 AUC - 1|)
    if not np.isfinite(lo):
        return ""
    a, b = abs(2 * lo - 1), abs(2 * hi - 1)
    return f"0.00-{max(a, b):.2f}" if lo < 0.5 < hi else f"{min(a, b):.2f}-{max(a, b):.2f}"


def numeric(s):
    return pd.to_numeric(s.map(lambda v: {"True": 1, "False": 0, True: 1, False: 0}.get(v, v)), errors="coerce")


def prepare_answers(a, weighted=True):
    """Clean one behavior's answers and add the weight w: the instances each yes / no answer stands for, within its
    batch and kind of item (pool_n / answers from that pool), when weighted; else 1."""
    a = a.copy()
    a["answer"] = a.answer.astype(str).str.strip().str.lower()
    a["confidence"] = pd.to_numeric(a.get("confidence"), errors="coerce")
    a["pool_n"] = pd.to_numeric(a.get("pool_n"), errors="coerce")
    yn = a.answer.isin(["yes", "no"])
    n_ans = a[yn].groupby(["batch", "item_type"]).size()
    a["w"] = [
        (
            (pn / n_ans.get((b, t), np.nan))
            if (weighted and np.isfinite(pn) and yn_)
            else 1.0
        )
        for b, t, pn, yn_ in zip(a.batch, a.item_type, a.pool_n, yn)
    ]
    a["w"] = a.w.fillna(1.0)
    return a


def load_answers(bdir, behaviors=None, batches=None, weighted=True):
    """{folder name: answers} and {folder name: rules.json} for every Behaviors/<Name>/annotations.csv with answers
    (behaviors / batches: None = all)."""
    A, R = {}, {}
    for p in sorted(Path(bdir).glob("*/annotations.csv")):
        a = pd.read_csv(p, low_memory=False)
        if "answer" not in a or not len(a):
            continue
        if behaviors and p.parent.name not in behaviors:
            continue
        if batches and "batch" in a:
            a = a[a.batch.isin(batches)]
        if not len(a):
            continue
        A[p.parent.name] = prepare_answers(a, weighted)
        rp = p.parent / "rules.json"
        R[p.parent.name] = json.load(open(rp)) if rp.exists() else {}
    return A, R


def behavior_rows(a, pass_line):
    """Behavior items answered yes / no with a confidence; passes = confidence >= pass_line."""
    j = a[
        a.item_type.isin(BEHAVIOR_ITEMS)
        & a.answer.isin(["yes", "no"])
        & a.confidence.notna()
    ].copy()
    j["passes"] = j.confidence >= pass_line
    j["yes"] = j.answer == "yes"
    return j


def rates(j, t, weighted):
    w = j.w if weighted else pd.Series(1.0, index=j.index)
    ps = j.confidence >= t
    tp, fp, fn = w[ps & j.yes].sum(), w[ps & ~j.yes].sum(), w[~ps & j.yes].sum()
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    return prec, rec


def pass_line_counts(j):
    """(tp, fp, fn, tn) answers at the pass line of behavior_rows(j)."""
    tp, fp = int((j.passes & j.yes).sum()), int((j.passes & ~j.yes).sum())
    fn, tn = int((~j.passes & j.yes).sum()), int((~j.passes & ~j.yes).sum())
    return tp, fp, fn, tn


def score_behavior(a, pass_line):
    """Right / wrong / missed at the pass line for one behavior's answers (behavior items, yes / no)."""
    j = behavior_rows(a, pass_line)
    tp, fp, fn, tn = pass_line_counts(j)
    return {"answers": len(j), "right": tp + tn, "wrong": fp, "missed": fn, "errors": fp + fn,
            "passed_yes": tp, "not_passed_no": tn}
