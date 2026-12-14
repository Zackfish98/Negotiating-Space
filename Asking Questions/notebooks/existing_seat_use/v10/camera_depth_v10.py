"""Camera depth comparison (v10): the same measures from the GoPro Section 8 tables (report_utils) and the
ESP32 ground run. Person time at the bench-left1 set (GoPro: per person_id per second; ESP32: per clip track),
and data-depth measures: share of people/tracks ever placed on the ground, share of sitting/standing
instances evaluated, how long a person/track can be followed. Writes full_run/gopro/camera_depth.csv."""
import sys, glob, json, numpy as np, pandas as pd
from pathlib import Path
V = Path(__file__).resolve().parent; ROOT = V.parents[3]
sys.path.insert(0, str(ROOT / 'Naming_Behaviors')); sys.path.insert(0, str(ROOT)); import report_utils as ru
ZX, ZY = (-.8, 2.6), (-1., 3.)
T = ru.load_tables('nycmancolumbuspark'); M = T['movement']; I = T['instances']; Pz = T['presence']; C = T['coverage']
I = I[I.rule_version.notna()]; rows = {}
for (date, cam), g in Pz.groupby(['date', 'camera']):
    m = M[(M.date == date) & (M.camera == cam) & M.counted.eq(True)]
    span = (g.end_s - g.start_s).groupby(g.person_id).sum()
    zt = m[m.x.between(*ZX) & m.y.between(*ZY)].groupby('person_id').size()
    ii = I[(I.date == date) & (I.camera == cam) & I.behavior.isin(['sitting', 'standing'])]
    rows[f'GoPro {date} {cam}'] = dict(recorded_min=C[(C.date == date) & (C.camera == cam)].duration_s.sum() / 60,
        longest_continuous_view_min=C[(C.date == date) & (C.camera == cam)].duration_s.max() / 60, clock=True, identity='person_id across clips',
        units_tracked=g.person_id.nunique(), share_ever_placed=1 - g.groupby('person_id').image_only.apply(lambda s: (s == True).all()).mean(),
        followed_median_s=span.median(), followed_p90_s=span.quantile(.9),
        sit_stand_instances=len(ii), share_evaluated=(ii.status == 'evaluated').mean(),
        people_at_set=len(zt), time_at_set_median_s=zt.median(), time_at_set_p90_s=zt.quantile(.9), time_at_set_max_s=zt.max())
RUN = V / 'full_run'; L = pd.read_csv(RUN / 'processing_ledger.csv')
for folder, lab in [('cam02b_1123', 'ESP32 2026-11-23 cam02b'), ('cam02_a1127', 'ESP32 2026-11-27 cam02a'), ('cam02_c1202', 'ESP32 2026-12-02 cam02c')]:
    dur, placed, zt, n = [], [], [], 0
    for d in glob.glob(str(RUN / f'clips/{folder}__*/ground_tracking/tracks.csv.gz')):
        Tk = pd.read_csv(d, usecols=['track_id', 't_s', 'ground_x'])
        Tk = Tk[Tk.track_id >= 0]
        for t, h in Tk.groupby('track_id'):
            n += 1; dur.append(h.t_s.max() - h.t_s.min()); placed.append(h.ground_x.notna().any())
        try:
            F = pd.read_csv(Path(d).parent / 'features_frames.csv.gz', usecols=['track_id', 'sx', 'sy', 'position_x', 'position_y', 'process_fps'] if False else ['track_id', 't_s', 'sx', 'sy', 'position_x', 'position_y'])
            F['x'] = F.sx.fillna(F.position_x); F['y'] = F.sy.fillna(F.position_y); f = F[F.x.between(*ZX) & F.y.between(*ZY)]
            fps = float(L[L.clip_id == Path(d).parents[1].name].process_fps.iloc[0]); zt += list(f.groupby('track_id').size() / fps)
        except Exception: pass
    E = pd.read_csv(RUN / 'ground/ground_episodes_all.csv.gz'); e = E[E.folder == folder]
    rows[lab] = dict(recorded_min=L[L.folder == folder].encoded_duration_s.sum() / 60, longest_continuous_view_min=L[L.folder == folder].encoded_duration_s.max() / 60,
        clock=False, identity='track inside one clip', units_tracked=n, share_ever_placed=np.mean(placed), followed_median_s=np.median(dur), followed_p90_s=np.quantile(dur, .9),
        sit_stand_instances=len(e), share_evaluated=(e.status == 'evaluated').mean(),
        people_at_set=len(zt), time_at_set_median_s=np.median(zt), time_at_set_p90_s=np.quantile(zt, .9), time_at_set_max_s=np.max(zt))
R = pd.DataFrame(rows); R.to_csv(V / 'full_run/gopro/camera_depth.csv'); print(R.to_string())
