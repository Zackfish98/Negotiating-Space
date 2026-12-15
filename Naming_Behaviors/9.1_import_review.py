"""9.1 Import review: a filled-in 9.0 checklist -> each behavior's annotations.csv (and tracking problems
-> a list for the tracking checks).

HOW TO USE: fill in checklist.csv of a 9.0 batch (reports/review/<date>_batchNN/), set REVIEWER (and
CHECKLIST, or leave it None for the newest batch with answers) in SETTINGS below, then press Run (play
button). No Terminal input. Then open Train_Behaviors/calibrate_rules.ipynb.

Never touches rules.json: a rule changes only through the Describing Behavior skill (a new version).
Running it again on the same batch replaces that batch's rows (so fixing an answer and re-running is fine).

For each answered row (answer yes / no / unsure / tracking_wrong; y and n are read as yes and no):
    tracking_wrong      -> Data/Sites/<SITE>/checks/tracking_from_review.csv (not into annotations)
    anything else       -> Behaviors/<Name>/annotations.csv (created if missing), one row with:
        date (of the import), reviewer, batch, item_type, person_id, clip_id, t_start_s, t_end_s,
        rule_version, confidence, the rule's condition scores and values at that instance (score__*,
        value__*), flags_fired, answer, other_behavior, note, source = "9.0",
        then file, instance_id, pool_n, answer_source, values_version, match_iou, match_dist_m
    The scores and values come from the CURRENT result files (rule_results/<site>_<date>_<camera>_
    <behavior>_v<version>_episodes / routed_tracks / tracks.csv), matched by clip_id and time (time
    overlap >= MIN_IOU) and, where several people fit, by position (within MAX_DIST_M of the reviewed
    instance; batch items.csv): not by person_id, which changes whenever tracking is re-run. Same
    rule_version if that file exists, else the newest version (values_version says which).
Sitting / Standing disagreements (behavior "sitting/standing"):
    disagree_overlap    the answer is about Sitting ("are they sitting?"): a Sitting row with it, and a
                        Standing row derived from it (answer_source = derived): yes -> no; no -> yes when
                        other_behavior is empty or says standing, else no; unsure -> unsure
    disagree_flicker    a row in both, answer as given ("do they really change posture that often?"),
                        no condition values (the run has several instances)

READS   reports/review/<batch>/checklist.csv and items.csv (9.0), Data/Sites/<SITE>/rule_results/*.csv
        (7.1 / 7.3), Behaviors/*/rules.json (behavior name -> folder)
WRITES  Behaviors/<Name>/annotations.csv, Data/Sites/<SITE>/checks/tracking_from_review.csv
"""

from pathlib import Path
import datetime
import importlib.util
import json
import re

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
REVIEWER = "Zach"
CHECKLIST = None  # None = the newest reports/review/*/checklist.csv with any answer; or a path to one
MIN_IOU = 0.5  # time overlap (intersection / union) a result-file row needs to count as the same instance
MAX_DIST_M = 1.5  # ... and, when its position is known, at most this far from the reviewed instance
BEHAVIORS_DIR = None  # None = Behaviors/ (only change to test on a copy)
RULE_RESULTS_DIR = None  # None = Data/Sites/<SITE>/rule_results
CHECKS_DIR = None  # None = Data/Sites/<SITE>/checks
# ===========================================================================

TODAY = datetime.date.today().isoformat()
ANSWERS = {
    "yes": "yes",
    "y": "yes",
    "no": "no",
    "n": "no",
    "unsure": "unsure",
    "tracking_wrong": "tracking_wrong",
}
FRONT = [
    "date",
    "reviewer",
    "batch",
    "item_type",
    "person_id",
    "clip_id",
    "t_start_s",
    "t_end_s",
    "rule_version",
    "confidence",
]
BACK = [
    "flags_fired",
    "answer",
    "other_behavior",
    "note",
    "source",
    "file",
    "instance_id",
    "pool_n",
    "answer_source",
    "values_version",
    "match_iou",
    "match_dist_m",
]
TRACKING_COLS = [
    "date",
    "reviewer",
    "batch",
    "file",
    "item_type",
    "behavior",
    "person_id",
    "clip_id",
    "clip_time",
    "clock_time",
    "t_start_s",
    "t_end_s",
    "instance_id",
    "other_behavior",
    "note",
]
NAME_RE = re.compile(
    r"^(?P<site>[a-z0-9]+)_(?P<date>\d{8})_(?P<camera>[a-z0-9]+)_(?P<behavior>[a-z_]+?)"
    r"_v(?P<version>\d+)_(?P<kind>episodes|routed_tracks|tracks)\.csv$"
)
KIND_ORDER = {
    "episodes": 0,
    "routed_tracks": 1,
    "tracks": 2,
}  # routed_tracks wins over tracks (as 8.0)


def s(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()


def find_checklist():
    if CHECKLIST:
        return Path(CHECKLIST)
    review = ROOT / "Data" / "Sites" / SITE / "reports" / "review"
    for p in sorted(
        review.glob("*/checklist.csv"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        c = pd.read_csv(p, dtype=str).fillna("")
        if (c.answer.str.strip() != "").any():
            return p
    raise SystemExit(
        f"No checklist with answers under {review}: fill one in, or set CHECKLIST"
    )


def behavior_folders(bdir):
    out = {}
    for p in sorted(bdir.glob("*/rules.json")):
        b = json.load(open(p)).get("behavior")
        if b:
            out[b] = p.parent
    return out


class Results:
    """The current result files, by (date tag, camera, behavior): {version: DataFrame}. rr: the rule_results folder
    (the experiment bench passes a scratch one); min_iou / max_dist_m: None = MIN_IOU / MAX_DIST_M.
    """

    def __init__(self, rr, site=None, min_iou=None, max_dist_m=None):
        self.site = site or SITE
        self.min_iou = MIN_IOU if min_iou is None else min_iou
        self.max_dist_m = MAX_DIST_M if max_dist_m is None else max_dist_m
        spec = importlib.util.spec_from_file_location(
            "report_tables_80", HERE / "8.0_build_report_tables.py"
        )
        m80 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m80)
        cov = m80.manifest_clips(
            self.site, []
        )  # clip clock starts, as 9.0 (and 7.0) count them
        self.clip_start = dict(zip(cov.clip_id, cov.clip_start_s))
        self.files = {}
        for p in sorted(rr.glob("*.csv")):
            m = NAME_RE.match(p.name)
            if m and m["site"] == self.site:
                key = (m["date"], m["camera"], m["behavior"])
                v = int(m["version"])
                old = self.files.setdefault(key, {}).get(v)
                if old is None or KIND_ORDER[m["kind"]] < KIND_ORDER[old[0]]:
                    self.files[key][v] = (m["kind"], p)
        self.cache = {}

    def table(self, clip_id, behavior, version):
        site_date_cam = clip_id.split("_")
        key = (site_date_cam[1], site_date_cam[2], behavior)
        vs = self.files.get(key, {})
        if not vs:
            return None, None
        v = version if version in vs else max(vs)
        p = vs[v][1]
        if p not in self.cache:
            d = pd.read_csv(p, low_memory=False)
            cs = d.clip_id.map(self.clip_start)
            d["c0"], d["c1"] = d.window_start_s - cs, d.window_end_s - cs
            self.cache[p] = d
        return self.cache[p], v

    def match(self, clip_id, behavior, version, t0, t1, x, y):
        """(row or None, version used, iou, dist)."""
        d, v = self.table(clip_id, behavior, version)
        if d is None:
            return None, None, np.nan, np.nan
        d = d[d.clip_id == clip_id]
        inter = (np.minimum(d.c1, t1) - np.maximum(d.c0, t0)).clip(lower=0)
        union = np.maximum(d.c1, t1) - np.minimum(d.c0, t0)
        iou = (inter / union.where(union > 0, np.nan)).fillna(0)
        cand = d.assign(iou=iou)[iou >= self.min_iou]
        if not len(cand):
            return None, v, float(iou.max()) if len(iou) else 0.0, np.nan
        if np.isfinite([x, y]).all() and "position_x" in cand:
            dist = np.hypot(cand.position_x - x, cand.position_y - y)
            cand = cand.assign(dist=dist)
            near = cand[cand.dist <= self.max_dist_m]
            if not len(near):
                return None, v, float(cand.iou.max()), float(cand.dist.min())
            best = near.sort_values(["iou", "dist"], ascending=[False, True]).iloc[0]
            return best, v, float(best.iou), float(best.dist)
        best = cand.sort_values("iou", ascending=False).iloc[0]
        return best, v, float(best.iou), np.nan


def merge_into(path, new, key, front=None):
    """Append new rows to a csv, replacing rows with the same key (re-import of a batch). A file with no rows
    (an empty template) is replaced. Columns: the union, front first."""
    if path.exists():
        old = pd.read_csv(path, dtype=str)
        if len(old):
            k_old = old[key].astype(str).agg("|".join, axis=1)
            k_new = set(new[key].astype(str).agg("|".join, axis=1))
            n_replaced = int(k_old.isin(k_new).sum())
            old = old[~k_old.isin(k_new)]
            new = pd.concat([old, new.astype(object)], ignore_index=True)
        else:
            n_replaced = 0
    else:
        n_replaced = 0
    cols = list(new.columns)
    if front:
        cols = [c for c in front if c in cols] + [c for c in cols if c not in front]
    path.parent.mkdir(parents=True, exist_ok=True)
    new[cols].to_csv(path, index=False)
    return n_replaced


def column_order(df):
    cond = sorted([c for c in df.columns if c.startswith("score__")]) + sorted(
        [c for c in df.columns if c.startswith("value__")]
    )
    return FRONT + cond + BACK


def match_answers(C, items, res, folders, batch, reviewer=None, today=None):
    """The answered checklist rows -> annotation rows per behavior, matched to the result files in res (Results):
    by clip_id and time overlap and, where several people fit, by position (not person_id). The experiment bench
    calls this on scratch rule results. Each row also carries _match_confidence / _match_status (the matched result
    row's; NaN / "" when nothing matched), which main() leaves out of annotations.csv.
    Returns (rows {behavior: [row]}, tracking problems, bad answers, log lines)."""
    REVIEWER, TODAY = reviewer or globals()["REVIEWER"], today or globals()["TODAY"]
    log, rows, tracking, bad = [], {}, [], []
    for r in C.itertuples(index=False):
        a = ANSWERS.get(r.answer.strip().lower())
        if not r.answer.strip():
            continue
        if a is None:
            bad.append(
                f"{r.file}: answer '{r.answer}' is not yes / no / unsure / tracking_wrong (skipped)"
            )
            continue
        if a == "tracking_wrong":
            tracking.append(
                {
                    "date": TODAY,
                    "reviewer": REVIEWER,
                    "batch": batch,
                    "file": r.file,
                    "item_type": r.item_type,
                    "behavior": r.behavior,
                    "person_id": r.person_id,
                    "clip_id": r.clip_id,
                    "clip_time": r.clip_time,
                    "clock_time": r.clock_time,
                    "t_start_s": r.t_start_s,
                    "t_end_s": r.t_end_s,
                    "instance_id": r.instance_id,
                    "other_behavior": r.other_behavior,
                    "note": r.note,
                }
            )
            continue
        ids = r.instance_id.split(";")
        base = {
            "date": TODAY,
            "reviewer": REVIEWER,
            "batch": batch,
            "item_type": r.item_type,
            "person_id": r.person_id,
            "clip_id": r.clip_id,
            "t_start_s": r.t_start_s,
            "t_end_s": r.t_end_s,
            "rule_version": r.rule_version,
            "confidence": r.confidence,
            "flags_fired": r.flags_fired,
            "answer": a,
            "other_behavior": r.other_behavior,
            "note": r.note,
            "source": "9.0",
            "file": r.file,
            "instance_id": r.instance_id,
            "pool_n": r.pool_n,
            "answer_source": "direct",
        }
        if r.behavior == "sitting/standing":
            if r.item_type == "disagree_overlap":
                ob = r.other_behavior.strip().lower()
                derived = {"yes": "no", "unsure": "unsure"}.get(a) or (
                    "yes" if (not ob or "stand" in ob) else "no"
                )
                targets = [
                    ("sitting", ids[0], a, "direct"),
                    ("standing", ids[1] if len(ids) > 1 else None, derived, "derived"),
                ]
            else:  # flicker: no single instance to take values from
                targets = [
                    ("sitting", None, a, "direct"),
                    ("standing", None, a, "direct"),
                ]
        else:
            targets = [(r.behavior, ids[0], a, "direct")]
        for beh, iid, ans, src in targets:
            row = dict(base, answer=ans, answer_source=src)
            if iid and items is not None and iid in items.index:
                it = items.loc[iid]
                row.update(
                    instance_id=iid,
                    person_id=it.person_id,
                    rule_version=int(it.rule_version),
                    confidence=(
                        "" if pd.isna(it.confidence) else round(float(it.confidence), 3)
                    ),
                )
                t0, t1, x, y, ver, clip = (
                    float(it.t_start_s),
                    float(it.t_end_s),
                    float(it.x),
                    float(it.y),
                    int(it.rule_version),
                    it.clip_id,
                )
            elif iid:
                t0, t1, x, y, ver, clip = (
                    float(r.t_start_s),
                    float(r.t_end_s),
                    np.nan,
                    np.nan,
                    int(r.rule_version),
                    r.clip_id,
                )
            else:
                t0 = None
            if t0 is not None:
                m, v, iou, dist = res.match(clip, beh, ver, t0, t1, x, y)
                row.update(
                    values_version=v if v is not None else "",
                    match_iou=round(iou, 3) if np.isfinite(iou) else "",
                    match_dist_m=round(dist, 2) if np.isfinite(dist) else "",
                )
                row["_match_confidence"] = (
                    float(m["confidence"])
                    if m is not None and "confidence" in m.index
                    else np.nan
                )
                row["_match_status"] = (
                    str(m["status"]) if m is not None and "status" in m.index else ""
                )
                if m is not None:
                    for c in m.index:
                        if c.startswith(("score__", "value__")):
                            row[c] = m[c]
                else:
                    log.append(
                        f"{r.file} ({beh}): no matching instance in the current {beh} results "
                        f"(best time overlap {iou:.2f}"
                        + (f", {dist:.1f} m away" if np.isfinite(dist) else "")
                        + "): no condition values"
                    )
            if beh not in folders:
                log.append(f"{r.file}: no Behaviors/*/rules.json for '{beh}' (skipped)")
                continue
            rows.setdefault(beh, []).append(row)

    return rows, tracking, bad, log


def main():
    ck = find_checklist()
    batch = ck.parent.name
    bdir = Path(BEHAVIORS_DIR) if BEHAVIORS_DIR else ROOT / "Behaviors"
    rr = (
        Path(RULE_RESULTS_DIR)
        if RULE_RESULTS_DIR
        else ROOT / "Data" / "Sites" / SITE / "rule_results"
    )
    checks = (
        Path(CHECKS_DIR) if CHECKS_DIR else ROOT / "Data" / "Sites" / SITE / "checks"
    )
    C = pd.read_csv(ck, dtype=str).fillna("")
    items = (
        pd.read_csv(ck.parent / "items.csv").set_index("instance_id")
        if (ck.parent / "items.csv").exists()
        else None
    )
    if items is None:
        print(
            "[note] no items.csv next to the checklist (made before 9.0 wrote it): matching by the checklist's "
            "times only, no position"
        )
    folders = behavior_folders(bdir)
    res = Results(rr)
    rows, tracking, bad, log = match_answers(C, items, res, folders, batch)
    print(
        f"Checklist: {ck}  ({len(C)} rows, {sum(C.answer.str.strip() != '')} answered)"
    )
    for beh, rs in rows.items():
        df = pd.DataFrame(rs)
        for c in column_order(df):
            if c not in df:
                df[c] = ""
        df = df[column_order(df)]
        path = folders[beh] / "annotations.csv"
        n_rep = merge_into(path, df, ["batch", "file", "answer_source"], front=FRONT)
        counts = df.answer.value_counts().to_dict()
        print(
            f"  {path.relative_to(path.parents[2]) if len(path.parents) > 2 else path}: {len(df)} rows "
            f"({', '.join(f'{k} {v}' for k, v in counts.items())})"
            + (f", replacing {n_rep} from an earlier import" if n_rep else "")
        )
    if tracking:
        path = checks / "tracking_from_review.csv"
        n_rep = merge_into(
            path,
            pd.DataFrame(tracking, columns=TRACKING_COLS),
            ["batch", "file"],
            front=TRACKING_COLS,
        )
        print(
            f"  {path}: {len(tracking)} tracking problems"
            + (f", replacing {n_rep}" if n_rep else "")
        )
    for x in bad + log:
        print("  " + x)
    print(
        "rules.json not touched. Next: Naming_Behaviors/Train_Behaviors/calibrate_rules.ipynb"
    )


if __name__ == "__main__":
    main()
