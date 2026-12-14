"""ESP32 ground run (v10): the repository's own 4.0 tracking and 5.0 features with the new
ESP32 calibration bundles (Data/Sites/nycmancolumbuspark/cam02a|b|c, 2026-12-14, provisional).

Per clip, reusing v10's cached detections and hue features (no re-detection):
  1. map detections to the position's reference view with the clip's alignment (align_clips_v10.py)
  2. 4.0: shared foot point (bg.foot_point), ground point + covariance (tu.ground_and_cov),
     estimated points (4.0 estimate_points), tu.run_groundbased with 4.0's multi-cue settings and
     GATE_BOX_ONLY, held positions, hue stitching with 4.0's settings
  3. 5.0: position cascade (bg.ground_points) and feature_registry.measure_frames with the bundle camera
     (no study area drawn for ESP32: everyone in view, as 5.0 with USE_STUDY_AREA = False)
  4. 7.1 windowed_rule, unchanged Sitting / Standing rules
Settings are read from 4.0's module, never copied by hand. Shared code is not edited.
Output: <run>/clips/<clip>/ground_tracking/ and <run>/ground/ground_summary.csv."""
import argparse, json, sys, importlib.util, time, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
p = argparse.ArgumentParser(); p.add_argument('--repo', required=True); p.add_argument('--run', required=True)
p.add_argument('--clips', default='all'); a = p.parse_args()
ROOT, RUN = Path(a.repo).resolve(), Path(a.run).resolve()
for sub in ['', 'Detection/processing', 'Detection/features', 'Detection/calibration', 'Naming_Behaviors']:
    sys.path.insert(0, str(ROOT / sub))
import tracking_utils as tu, feature_registry as fr, body_geometry as bg, homography_utils as hu
from project_config import load_calibration
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
P40 = load('p40', ROOT / 'Detection/processing/4.0_process_footage.py')
AR = load('apply_rules', ROOT / 'Naming_Behaviors/7.1_apply_rules.py')
POS = {'cam02_a1127': 'cam02a', 'cam02b_1123': 'cam02b', 'cam02_c1202': 'cam02c'}
CAL = {c: load_calibration(c, site='nycmancolumbuspark') for c in POS.values()}
CAMS = {c: bg.bundle_camera(CAL[c]) for c in CAL}
MULTI = {"held_iou": P40.HELD_IOU_MIN, "held_hue": P40.HELD_HUE_MAX, "held_iou_no_hue": P40.HELD_IOU_NO_HUE,
         "start_untrusted": P40.START_UNTRUSTED_TRACKS, "held_iou_margin": P40.HELD_IOU_MARGIN, "swap_hue_max": P40.SWAP_HUE_MAX,
         "gate_wait_holds": P40.GATE_WAIT_HOLDS, "no_rival_wait": P40.NO_RIVAL_WAIT}
STITCH_KW = dict(max_speed=P40.STITCH_MAX_SPEED_MS, max_gap_s=P40.STITCH_MAX_GAP_S, dist_per_m=P40.STITCH_DIST_PER_M,
                 obst_max_gap_s=P40.OBSTRUCTION_MAX_GAP_S, obst_reach_m=P40.OBSTRUCTION_REACH_M, obst_look_s=P40.OBSTRUCTION_LOOK_S,
                 same_spot_max_m=P40.SAME_SPOT_MAX_M, same_spot_max_gap_s=P40.SAME_SPOT_MAX_GAP_S, same_spot_image=P40.SAME_SPOT_IMAGE,
                 image_iou_min=P40.SAME_SPOT_IMAGE_IOU, same_spot_tau=P40.SAME_SPOT_IMAGE_TAU, same_spot_box_ratio=P40.SAME_SPOT_BOX_RATIO,
                 image_region=P40.SAME_SPOT_IMAGE_REGION)
RULES = {n: json.loads((ROOT / 'Behaviors' / n / 'rules.json').read_text()) for n in ['Sitting', 'Standing']}
AL = pd.read_csv(RUN / 'ground' / 'clip_alignment.csv').set_index('clip_id')
KPC = [f'kp{k}_{s}' for k in range(17) for s in 'xy']

def align(df, r):
    M = np.array([[r.a, r.b, r.tx], [r.c, r.d, r.ty]])
    f = lambda x, y: (M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2])
    xs, ys = [], []
    for cx, cy in [('x1', 'y1'), ('x2', 'y1'), ('x1', 'y2'), ('x2', 'y2')]:
        X, Y = f(df[cx].to_numpy(float), df[cy].to_numpy(float)); xs.append(X); ys.append(Y)
    xs, ys = np.array(xs), np.array(ys)
    out = df.copy(); out['x1'], out['x2'], out['y1'], out['y2'] = xs.min(0), xs.max(0), ys.min(0), ys.max(0)
    for k in range(17):
        X, Y = f(df[f'kp{k}_x'].to_numpy(float), df[f'kp{k}_y'].to_numpy(float)); out[f'kp{k}_x'], out[f'kp{k}_y'] = X, Y
    return out

def one(item):
    d = RUN / 'clips' / item.clip_id; dest = d / 'ground_tracking'; dest.mkdir(exist_ok=True)
    cam = POS[item.folder]; calib = CAL[cam]; W, H = calib['fitted_image_size']; fps = float(item.process_fps)
    try:
        raw = pd.read_csv(d / 'detections.csv.gz')
    except pd.errors.EmptyDataError:
        return dict(clip_id=item.clip_id, position=cam, detections=0)
    hue = pd.read_csv(d / 'shared_tracking' / 'hue_features.csv.gz').drop(columns=['frame', 'source_frame'])
    raw = raw.drop(columns=[c for c in ['track_id', 'position_x', 'position_y'] if c in raw])
    raw['conf'] = raw['confidence']; raw['det'] = raw.groupby('frame').cumcount(); raw['t_s'] = raw['frame'] / fps
    df = align(raw, AL.loc[item.clip_id]).reset_index(drop=True)
    df['foot_x'], df['foot_y'] = (df.x1 + df.x2) / 2, df.y2
    offset, _ = bg.ankle_offset_frac(df)
    foot, df['ground_source'] = bg.foot_point(df, offset)
    g, R = tu.ground_and_cov(foot, (df.y2 - df.y1).to_numpy(), calib, (W, H))
    try:
        P40.estimate_points(df, g, calib, (W, H), fps); est_note = 'ok'
    except Exception as ex:
        df['est_x'] = df['est_y'] = df['est_sigma_m'] = np.nan; est_note = f'failed: {ex}'
    dh = pd.concat([df, hue.reset_index(drop=True)], axis=1)
    sigs = tu.det_signatures(dh)
    gate = (df['ground_source'] == 'box').to_numpy() if P40.GATE_BOX_ONLY else None
    ids, held = tu.run_groundbased(df, g, R, fps, sigs=sigs, multi=MULTI, gate_mask=gate)
    df['track_id'], df['position_held'] = ids, held
    g2 = g.copy(); last = {}
    for i in np.lexsort((df.frame.to_numpy(), df.track_id.to_numpy())):
        t = df.track_id.iat[i]
        if t < 0: continue
        if np.isfinite(g2[i]).all(): last[t] = g2[i].copy()
        elif df.position_held.iat[i] and t in last: g2[i] = last[t]
    df['ground_x'], df['ground_y'] = g2[:, 0], g2[:, 1]
    df['track_id_raw'] = df['track_id']; n_raw = int(pd.Series(ids[ids >= 0]).nunique()); joins_n = 0; stitch_note = 'ok'
    try:
        dh = pd.concat([df, hue.reset_index(drop=True)], axis=1)
        tracks = tu.track_table(dh, frame_size=(W, H), obstructions=())
        joins, mapping, _ = tu.stitch(tracks, P40.STITCH_SLACK_M, P40.STITCH_TAU, use_estimated=P40.ESTIMATED_IN_STITCHING,
                                      estimated_widen=P40.ESTIMATED_WIDEN_SIGMA, estimated_max_m=P40.ESTIMATED_MAX_M, **STITCH_KW)
        df['track_id'] = [mapping.get(t, t) if t >= 0 else -1 for t in df.track_id_raw]; joins_n = len(joins)
    except Exception as ex:
        stitch_note = f'failed: {ex}'
    df['process_fps'] = fps
    df.to_csv(dest / 'tracks.csv.gz', index=False)
    # 5.0
    T = df[df.track_id >= 0].copy(); T['study_area_tag'] = np.nan; res = dict()
    if len(T):
        off5, _ = bg.ankle_offset_frac(T)
        T = pd.concat([bg.ground_points(t, CAMS[cam], fps, off5, int(H)) for _, t in T.groupby('track_id')])
        F = pd.concat([fr.measure_frames(t, fps, CAMS[cam]) for _, t in T.groupby('track_id')], ignore_index=True)
        F = F.rename(columns={'study_area_tag': 'in_study_area'})
        F.to_csv(dest / 'features_frames.csv.gz', index=False)
        tracks = pd.DataFrame({'track_id': F.track_id.unique()})
        for name, rule in RULES.items():
            w, e = AR.windowed_rule(rule, F, tracks, AR.parse_expressions(rule), fps)
            w.to_csv(dest / f'{name}_windows.csv', index=False); e.to_csv(dest / f'{name}_episodes.csv', index=False)
            res[f'{name}_episodes'] = len(e); res[f'{name}_evaluated'] = int((e.status == 'evaluated').sum()) if len(e) and 'status' in e else 0
        res['position_sources'] = T.position_source.value_counts().to_dict()
    out = dict(clip_id=item.clip_id, position=cam, detections=len(df), assigned=int((df.track_id >= 0).sum()),
               raw_tracks=n_raw, tracks=int(df.loc[df.track_id >= 0, 'track_id'].nunique()), stitch_joins=joins_n,
               ground_points=int(np.isfinite(g).all(1).sum()), ankle_offset=float(offset), estimate=est_note, stitch=stitch_note, **res)
    (dest / 'complete.json').write_text(json.dumps(out, indent=1, default=str))
    return out

L = pd.read_csv(RUN / 'processing_ledger.csv')
if a.clips != 'all': L = L[L.clip_id.isin(a.clips.split(','))]
rows = []
for it in L.itertuples():
    t0 = time.time()
    try:
        r = one(it); r['seconds'] = round(time.time() - t0, 1); rows.append(r); print('OK', json.dumps(r, default=str), flush=True)
    except Exception as ex:
        rows.append(dict(clip_id=it.clip_id, error=str(ex))); print('ERR', it.clip_id, traceback.format_exc(), flush=True)
if a.clips == 'all':
    pd.DataFrame(rows).to_csv(RUN / 'ground' / 'ground_summary.csv', index=False)
    (RUN / 'ground' / 'ground_finished.json').write_text(json.dumps(dict(clips=len(rows), errors=sum('error' in r for r in rows),
        calibration={c: dict(version=CAL[c]['version'], status=CAL[c]['status']) for c in CAL}, multi=MULTI), indent=1))
print('GROUND DONE', flush=True)
