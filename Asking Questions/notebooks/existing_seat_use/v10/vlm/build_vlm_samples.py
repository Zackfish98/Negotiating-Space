"""Scenario 1 Social Participation / Scenario 2 L3 Activity: sample people at the bench-left1 set for a
vision-language model (Qwen3-VL) and for hand checking.
Sample: per day, people in the provisional bench-left1 zone (x -0.8..2.6, y -1..3 m), stratified by the
pipeline's state at that moment (strict sitting / strict standing / other), one person per clip+track,
spread over clips. Frame: the middle of the person's time in the zone.
Writes vlm/samples/ (git-ignored: images show people):
  <sid>_frame.jpg   full frame, the person in a red box, others in thin grey boxes
  <sid>_crop.jpg    the person with context (box enlarged 2.2x, square)
  manifest.csv      sid, clip, frame, track, ground position, pipeline state, DBSCAN group size, and empty
                    hand_* columns for the hand check (same label set as the model)."""
import argparse, glob, json, os, cv2, numpy as np, pandas as pd
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument('--videos', required=True); p.add_argument('--per_day', type=int, default=24); a = p.parse_args()
V = Path(__file__).resolve().parents[1]; RUN = V / 'full_run'; OUT = V / 'vlm/samples'; OUT.mkdir(parents=True, exist_ok=True)
L = pd.read_csv(RUN / 'processing_ledger.csv').set_index('clip_id')
CF = pd.read_csv(RUN / 'ground/groups_frames_eps2.1_all.csv.gz')
ZX, ZY = (-0.8, 2.6), (-1.0, 3.0); rng = np.random.default_rng(20261214); cand = []
for d in sorted(glob.glob(str(RUN / 'clips/*/ground_tracking'))):
    d = Path(d); clip = d.parent.name
    try: F = pd.read_csv(d / 'features_frames.csv.gz', usecols=['track_id', 'frame', 't_s', 'sx', 'sy', 'position_x', 'position_y'])
    except (FileNotFoundError, pd.errors.EmptyDataError): continue
    F['x'] = F.sx.fillna(F.position_x); F['y'] = F.sy.fillna(F.position_y)
    F = F[F.x.between(*ZX) & F.y.between(*ZY)]
    if F.empty: continue
    F['state'] = 'other'
    for b in ['Standing', 'Sitting']:
        try: E = pd.read_csv(d / f'{b}_episodes.csv')
        except (FileNotFoundError, pd.errors.EmptyDataError): continue
        for e in E[E.status.eq('evaluated') & E.confidence.ge(.5)].itertuples():
            F.loc[(F.track_id == e.track_id) & F.t_s.between(e.window_start_s, e.window_end_s), 'state'] = b.lower()
    for (t, s), g in F.groupby(['track_id', 'state']):
        if len(g) < 10: continue
        r = g.iloc[len(g) // 2]; cand.append(dict(clip_id=clip, folder=clip.split('__')[0], track_id=int(t), state=s, frame=int(r.frame), t_s=r.t_s, x=r.x, y=r.y))
C = pd.DataFrame(cand); pick = []
for f, g in C.groupby('folder'):
    for s in ['sitting', 'standing', 'other']:
        q = g[g.state == s].sample(frac=1, random_state=int(rng.integers(1e9))).drop_duplicates('clip_id')
        pick.append(q.head(a.per_day // 3))
P = pd.concat(pick).reset_index(drop=True); rows = []
for i, r in P.iterrows():
    sid = f'S{i+1:03d}'; T = pd.read_csv(RUN / 'clips' / r.clip_id / 'detections.csv.gz')
    G = pd.read_csv(RUN / 'clips' / r.clip_id / 'ground_tracking/tracks.csv.gz')
    gr = G[(G.frame == r.frame)]; me = gr[gr.track_id == r.track_id]
    if me.empty: continue
    det = int(me.det.iloc[0]); raw = T[T.frame == r.frame].reset_index(drop=True)
    cap = cv2.VideoCapture(str(Path(a.videos) / L.loc[r.clip_id, 'relative_path'])); cap.set(cv2.CAP_PROP_POS_FRAMES, int(raw.source_frame.iloc[0])); ok, img = cap.read()
    if not ok: continue
    vis = img.copy()
    for j, o in raw.iterrows():
        if j != det: cv2.rectangle(vis, (int(o.x1), int(o.y1)), (int(o.x2), int(o.y2)), (170, 170, 170), 1)
    b = raw.iloc[det]; x1, y1, x2, y2 = map(int, [b.x1, b.y1, b.x2, b.y2]); cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
    cv2.imwrite(str(OUT / f'{sid}_frame.jpg'), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, 1.1 * max(x2 - x1, y2 - y1); H, W = img.shape[:2]
    c = vis[max(0, int(cy - s)):min(H, int(cy + s)), max(0, int(cx - s)):min(W, int(cx + s))]
    c = cv2.resize(c, None, fx=max(1, 448 / max(c.shape[:2])), fy=max(1, 448 / max(c.shape[:2])), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(OUT / f'{sid}_crop.jpg'), c, [cv2.IMWRITE_JPEG_QUALITY, 92])
    gs = CF[(CF.clip_id == r.clip_id) & (CF.frame == r.frame)]
    rows.append(dict(sid=sid, **r.to_dict(), det=det, people_in_frame=len(raw), dbscan_max_group_size=int(gs.max_size.iloc[0]) if len(gs) else 0,
                     hand_social_participation='', hand_individual_activity='', hand_human_human='', hand_human_environment='', hand_note=''))
M = pd.DataFrame(rows); M.to_csv(OUT / 'manifest.csv', index=False); print(M.groupby(['folder', 'state']).size())
