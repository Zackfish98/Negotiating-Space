"""Scoring of the 9.2 CVAT samples: the hand-corrected answer key (annotations_gt.zip) against what the pipeline
said on the same frames (pipeline_boxes.csv). Used by Test/count_check/count_check.ipynb and by the experiment
bench (Test/experiments/run_study.py), so both count the same way.

Two ways to match a hand box to a pipeline box on the same frame (one to one per frame):
    strict  IoU >= IOU_MIN (0.5); the assignment maximises total overlap, then drops pairs under IOU_MIN.
            The count check's numbers since 2026-12-13.
    fair    strict, or IoU >= FAIR_IOU_MIN (0.2) and each box's centre inside the other box: for small or
            half-hidden seated people, whose visible body (hand box) differs from the detector's box.
            Reported alongside strict, never instead of it.
Switches: along each hand person's frames (in time, unmatched frames skipped), how often the matched
pipeline person_id (7.0) changes (id_switches), and the same for 4.0's track_id (track_switches).
"""
import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

IOU_MIN = 0.5
FAIR_IOU_MIN = 0.2
BOX = ["x1", "y1", "x2", "y2"]


def read_cvat(path, frames):
    """CVAT for video 1.1 (export or pre-fill) -> one row per visible box: clip frame, gt_id, posture, box."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("annotations.xml"))
    rows = []
    for t in root.findall("track"):
        for b in t.findall("box"):
            if b.get("outside") == "1":
                continue
            att = {a.get("name"): (a.text or "").strip() for a in b.findall("attribute")}
            rows.append({"task_frame": int(b.get("frame")), "clip_frame": frames[int(b.get("frame"))],
                         "gt_id": int(t.get("id")), "posture": att.get("posture", "unknown") or "unknown",
                         "occluded": b.get("occluded") == "1",
                         "x1": float(b.get("xtl")), "y1": float(b.get("ytl")), "x2": float(b.get("xbr")), "y2": float(b.get("ybr"))})
    if not rows and root.findall("image"):
        raise SystemExit(f"{path}: exported as images (no track ids): re-export as 'CVAT for video 1.1'")
    return pd.DataFrame(rows)


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def centres_inside(a, b):
    """[i, j] True when the centre of a[i] lies inside b[j] AND the centre of b[j] lies inside a[i]."""
    ca = np.c_[(a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2]
    cb = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]
    a_in_b = ((ca[:, None, 0] >= b[None, :, 0]) & (ca[:, None, 0] <= b[None, :, 2])
              & (ca[:, None, 1] >= b[None, :, 1]) & (ca[:, None, 1] <= b[None, :, 3]))
    b_in_a = ((cb[None, :, 0] >= a[:, None, 0]) & (cb[None, :, 0] <= a[:, None, 2])
              & (cb[None, :, 1] >= a[:, None, 1]) & (cb[None, :, 1] <= a[:, None, 3]))
    return a_in_b & b_in_a


def match(gt, pipe, iou_min=IOU_MIN, fair=False):
    """One-to-one per frame. strict: largest total overlap, IoU >= iou_min. fair: also IoU >= FAIR_IOU_MIN with
    both centres inside the other box (largest total overlap among allowed pairs). Returns gt rows with the matched
    pipeline row (pipe_* columns; p_idx = -1 when unmatched)."""
    out = []
    for f, g in gt.groupby("clip_frame"):
        p = pipe[pipe.clip_frame == f]
        g = g.assign(p_idx=-1)
        if len(p):
            a, b = g[BOX].to_numpy(), p[BOX].to_numpy()
            m = iou(a, b)
            if fair:
                allowed = (m >= iou_min) | ((m >= FAIR_IOU_MIN) & centres_inside(a, b))
                r, c = linear_sum_assignment(-np.where(allowed, m, 0.0))
                ok = allowed[r, c]
            else:
                r, c = linear_sum_assignment(-m)
                ok = m[r, c] >= iou_min
            g.iloc[r[ok], g.columns.get_loc("p_idx")] = p.index[c[ok]]
        out.append(g)
    g = pd.concat(out) if out else gt.assign(p_idx=-1)
    pj = pipe.add_prefix("pipe_")
    return g.join(pj, on="p_idx") if len(g) else g


def md_table(df):
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "-" if np.isnan(v) else (f"{int(v)}" if float(v).is_integer() else f"{v:.2f}")
        return str(v)
    L = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    L += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(L)


def find_samples(rdir, samples=None, need_gt=True):
    """[(folder, manifest)] of the 9.2 samples in rdir (label_manifest.json with "sample"); with need_gt, only those
    with annotations_gt.zip. Also returns the notes on the ones skipped."""
    found, notes = [], []
    for d in sorted(Path(rdir).glob("*/label_manifest.json")):
        man = json.load(open(d))
        if "sample" not in man or (samples and man["sample"] not in samples):
            continue  # not a 9.2 sample (e.g. the capture-settings test's label_S1_2fps)
        if need_gt and not (d.parent / "annotations_gt.zip").exists():
            notes.append(f"{man['sample']}: no annotations_gt.zip yet (follow its README.md): skipped")
            continue
        found.append((d.parent, man))
    return found, notes


def load_gt(folder, man, area):
    """Hand boxes with feet inside the study area (area: matplotlib Path in pixels), and how many were outside."""
    gt = read_cvat(Path(folder) / "annotations_gt.zip", man["frames"])
    feet_in = area.contains_points(np.c_[(gt.x1 + gt.x2) / 2, gt.y2]) if len(gt) else np.array([], bool)
    return gt[feet_in].reset_index(drop=True), int((~feet_in).sum())


def load_pipe(path):
    """pipeline_boxes.csv without 9.2's unscored candidates (pre-fill help, not pipeline sitting calls)."""
    pipe = pd.read_csv(path)
    if "prefill_reason" in pipe.columns:
        pipe = pipe[pipe.prefill_reason.fillna("") != "unscored_candidate"]
    return pipe


def switches(m, col):
    """Times the matched pipeline value (col) changes along each hand person's matched frames, summed."""
    hit = m[m.p_idx >= 0].sort_values(["gt_id", "clip_frame"])
    n = 0
    for _, s in hit.groupby("gt_id")[col]:
        v = s.astype(str).to_numpy()
        n += int((v[1:] != v[:-1]).sum())
    return n


def posture_flickers(m):
    """Times the pipeline posture changes along each hand person's matched frames (unknown frames skipped), summed."""
    hit = m[(m.p_idx >= 0) & (m.pipe_posture != "unknown")].sort_values(["gt_id", "clip_frame"])
    n = 0
    for _, s in hit.groupby("gt_id").pipe_posture:
        v = s.to_numpy()
        n += int((v[1:] != v[:-1]).sum())
    return n


def tracking_row(man, gt, pipe, m, n_out):
    """The count check's tracking measures for one sample (section 1). Returns (row, per person, merged ids)."""
    frames = man["frames"]
    hit = m.p_idx >= 0
    per = m[hit].groupby("gt_id").agg(pieces=("pipe_person_id", "nunique"), tracks=("pipe_track_id", "nunique"))
    per = per.reindex(sorted(gt.gt_id.unique()), fill_value=0)
    pid_people = m[hit].groupby("pipe_person_id").gt_id.nunique()
    merges = pid_people[pid_people >= 2]
    row = {"sample": man["sample"], "kind": man["who"], "frames": len(frames),
           "hand_people": gt.gt_id.nunique(), "hand_boxes": len(gt), "hand_boxes_outside_area": n_out,
           "matched_boxes": int(hit.sum()), "missed_boxes": int((~hit).sum()),
           "people_never_matched": int((per.pieces == 0).sum()),
           "pieces_per_person_mean": per.pieces[per.pieces > 0].mean(),
           "people_in_1_piece": int((per.pieces == 1).sum()), "people_in_2plus": int((per.pieces >= 2).sum()),
           "max_pieces": int(per.pieces.max()) if len(per) else 0,
           "track_pieces_per_person_mean": per.tracks[per.tracks > 0].mean(),
           "merged_ids": len(merges), "people_in_merges": int(m[hit & m.pipe_person_id.isin(merges.index)].gt_id.nunique())}
    if man["who"] == "all":
        extra = pipe[~pipe.index.isin(m.p_idx[hit])]
        row.update(pipeline_people=pipe.person_id.nunique(), extra_boxes=len(extra),
                   pipeline_ids_never_matched=int(len(set(pipe.person_id) - set(m.pipe_person_id.dropna()))))
    return row, per, merges


def posture_rows(man, m):
    """The count check's behavior measures for one sample (section 2): (per-frame row, people-who-sat row,
    hand x pipeline crosstab)."""
    hit = m[m.p_idx >= 0]
    ct = pd.crosstab(hit.posture.rename("hand"), hit.pipe_posture.rename("pipeline"))
    both = hit[(hit.posture != "unknown") & (hit.pipe_posture != "unknown")]
    agree = (both.posture == both.pipe_posture).mean() if len(both) else np.nan
    by_hand = {p: ((g.posture == g.pipe_posture).mean(), len(g)) for p, g in both.groupby("posture")}
    sat_hand = set(m[m.posture == "sitting"].gt_id)
    sat_found = set(hit[(hit.posture == "sitting") & (hit.pipe_posture == "sitting")].gt_id)
    ever_said_sit = set(hit[hit.pipe_posture == "sitting"].gt_id)
    sat_wrong = ever_said_sit - sat_hand
    cant = m.groupby("gt_id").posture.apply(lambda s: (s == "unknown").all())
    pose = {"sample": man["sample"], "matched_frames": len(hit), "both_known": len(both), "agreement": agree,
            "pipeline_unknown_share": (hit.pipe_posture == "unknown").mean() if len(hit) else np.nan,
            "hand_cant_tell_share": (m.posture == "unknown").mean() if len(m) else np.nan,
            **{f"agree_when_hand_{p}": f"{a:.0%} of {n}" for p, (a, n) in by_hand.items()}}
    sat = {"sample": man["sample"], "hand_people": m.gt_id.nunique(), "sat_by_hand": len(sat_hand),
           "found_by_pipeline": len(sat_found), "missed_by_pipeline": len(sat_hand - sat_found),
           "pipeline_sitting_not_by_hand": len(sat_wrong),
           "pipeline_sitter_ids": hit[hit.pipe_posture == "sitting"].pipe_person_id.nunique(),
           "hand_cant_tell_people": int(cant.sum())}
    return pose, sat, ct


def score_sample(folder, man, area, pipe=None, iou_min=IOU_MIN):
    """Every measure for one sample, strict and fair. pipe: pipeline boxes (default: the folder's
    pipeline_boxes.csv, without unscored candidates). Returns {"strict": {...}, "fair": {...}, "n_out": n}, each
    with track / per / merges / pose / sat / crosstab / matched and the switches."""
    gt, n_out = load_gt(folder, man, area)
    if pipe is None:
        pipe = load_pipe(Path(folder) / "pipeline_boxes.csv")
    out = {"n_out": n_out, "gt": gt, "pipe": pipe}
    for name, fair in (("strict", False), ("fair", True)):
        m = match(gt, pipe, iou_min, fair=fair)
        track, per, merges = tracking_row(man, gt, pipe, m, n_out)
        pose, sat, ct = posture_rows(man, m)
        out[name] = {"matched": m, "track": track, "per": per, "merges": merges, "pose": pose, "sat": sat,
                     "crosstab": ct, "id_switches": switches(m, "pipe_person_id"),
                     "track_switches": switches(m, "pipe_track_id"), "posture_flickers": posture_flickers(m)}
    return out


def flat_measures(sc):
    """One flat dict of the numeric measures of a scored sample, strict and fair (for the bench's results.csv)."""
    out = {}
    for name in ("strict", "fair"):
        s = sc[name]
        for k, v in {**s["track"], **s["pose"], **s["sat"]}.items():
            if k in ("sample", "kind") or isinstance(v, str):
                continue
            out[f"{k}_{name}"] = v
        for k in ("id_switches", "track_switches", "posture_flickers"):
            out[f"{k}_{name}"] = s[k]
    return out


SIDE_BY_SIDE = ["hand_people", "hand_boxes", "matched_boxes", "missed_boxes", "people_never_matched",
                "pieces_per_person_mean", "people_in_2plus", "max_pieces", "merged_ids", "people_in_merges",
                "id_switches", "track_switches", "extra_boxes", "matched_frames", "agreement",
                "sat_by_hand", "found_by_pipeline", "missed_by_pipeline", "pipeline_sitting_not_by_hand"]


def side_by_side(scores):
    """Measures x (sample strict, sample fair) table. scores: {sample: score_sample(...)}."""
    cols = {}
    for sample, sc in scores.items():
        for name in ("strict", "fair"):
            s = sc[name]
            vals = {**s["track"], **s["pose"], **s["sat"], "id_switches": s["id_switches"],
                    "track_switches": s["track_switches"]}
            cols[f"{sample} {name}"] = [vals.get(k, np.nan) for k in SIDE_BY_SIDE]
    return pd.DataFrame(cols, index=pd.Index(SIDE_BY_SIDE, name="measure"))


def report_lines(site, camera, today, samples, T, P, S, matched, iou_min=IOU_MIN, scores=None):
    """The count check report (markdown lines). The strict sections are the report as of 2026-12-13; with scores,
    a section with strict and fair side by side (and the switches) follows them."""
    L = [f"# Count check: {site} {camera} ({today})", "",
         "Hand-corrected CVAT samples (9.2) vs the pipeline on the same frames, feet inside the study area; "
         f"boxes matched one to one at IoU >= {iou_min}. Made by `Test/count_check/count_check.ipynb`.", ""]
    for folder, man in samples:
        L.append(f"- `{man['sample']}` ({man['who']}): {man['clip_id']} {man['start']}-{man['end']} at {man['fps_labelled']} fps, "
                 f"{len(man['frames'])} frames; pipeline inputs {man.get('inputs', {})}"
                 + (f"; **stale inputs when built: {man['stale_inputs']}**" if man.get("stale_inputs") else ""))
    L += ["", "## Tracking", "", md_table(T.set_index("sample").T.rename_axis("measure")), "",
          "pieces = pipeline person_ids per real person (1 = kept whole); merged ids = one person_id on two or more real "
          "people; extra boxes (samples of everyone only) = pipeline boxes with no hand box.", "",
          "## Behavior: posture per frame", "", md_table(P.set_index("sample").T.rename_axis("measure")), "",
          "## People who sat", "", md_table(S.set_index("sample").T.rename_axis("measure")), ""]
    for folder, man in samples:
        m = matched[man["sample"]]
        hit = m[m.p_idx >= 0]
        L += [f"### {man['sample']}: hand (rows) x pipeline (columns), frames", "",
              md_table(pd.crosstab(hit.posture.rename("hand"), hit.pipe_posture.rename("pipeline")).rename_axis(index="hand", columns=None)), ""]
    if scores:
        L += ["## Strict and fair matching, side by side", "",
              f"strict = the numbers above (IoU >= {iou_min}). fair = strict, or IoU >= {FAIR_IOU_MIN} with each box's "
              "centre inside the other (small or half-hidden seated people: the hand box covers the visible body, the "
              "detector's box often more or less). id_switches = times the matched pipeline person_id changes along a "
              "hand person's frames (unmatched frames skipped), summed over people; track_switches = the same for 4.0's "
              "track_id.", "",
              md_table(side_by_side(scores)), ""]
    return L
