"""Simultaneous use of the bench-left1 set (ESP32 ground run, v10).
Per processed frame of every clip: how many people stand in the bench-left1 zone and, of them, how
many are inside a strict Sitting / strict Standing episode (status evaluated, confidence >= 0.5).
Zone (provisional, no site_elements yet): x -0.8..2.6 m, y -1.0..3.0 m in the site frame (origin A).
Position: 5.0's smoothed position (sx, sy), else position_x/y. Reads full_run/clips/*/ground_tracking/.
Writes full_run/ground/copresence_frames.csv.gz, copresence_summary.csv, copresence_bench_left1.png."""
import glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
RUN = Path(__file__).resolve().parent / 'full_run'; X0, X1, Y0, Y1 = -0.8, 2.6, -1.0, 3.0
rows = []
for d in sorted(glob.glob(str(RUN / 'clips/*/ground_tracking'))):
    d = Path(d); clip = d.parent.name; folder = clip.split('__')[0]
    try: F = pd.read_csv(d / 'features_frames.csv.gz', usecols=['track_id', 'frame', 't_s', 'sx', 'sy', 'position_x', 'position_y'])
    except (FileNotFoundError, pd.errors.EmptyDataError): continue
    F['x'] = F.sx.fillna(F.position_x); F['y'] = F.sy.fillna(F.position_y)
    F['zone'] = F.x.between(X0, X1) & F.y.between(Y0, Y1)
    F['state'] = 'other'
    for b in ['Standing', 'Sitting']:   # Sitting last: wins when both cover a frame
        try: E = pd.read_csv(d / f'{b}_episodes.csv')
        except (FileNotFoundError, pd.errors.EmptyDataError): continue
        E = E[E.status.eq('evaluated') & E.confidence.ge(0.5)]
        for e in E.itertuples():
            m = (F.track_id == e.track_id) & F.t_s.between(e.window_start_s, e.window_end_s)
            F.loc[m, 'state'] = b.lower()
    Z = F[F.zone]
    allf = pd.DataFrame({'frame': sorted(F.frame.unique())})
    c = Z.groupby(['frame', 'state']).track_id.nunique().unstack(fill_value=0).reindex(columns=['sitting', 'standing', 'other'], fill_value=0)
    c = allf.merge(c.reset_index(), on='frame', how='left').fillna(0)
    c['clip_id'], c['folder'] = clip, folder; rows.append(c)
C = pd.concat(rows, ignore_index=True); C[['sitting', 'standing', 'other']] = C[['sitting', 'standing', 'other']].astype(int)
C['total'] = C.sitting + C.standing + C.other
C.to_csv(RUN / 'ground/copresence_frames.csv.gz', index=False)
def summ(g):
    return pd.Series({'frames': len(g), 'clips': g.clip_id.nunique(),
        'share_any_person': (g.total > 0).mean(), 'share_any_sitting': (g.sitting > 0).mean(),
        'share_2plus_sitting': (g.sitting >= 2).mean(), 'share_sitting_and_standing': ((g.sitting > 0) & (g.standing > 0)).mean(),
        'share_standing_no_sitting': ((g.standing > 0) & (g.sitting == 0)).mean(),
        'median_total': g.total.median(), 'p90_total': g.total.quantile(.9), 'max_total': g.total.max(),
        'mean_sitting': g.sitting.mean(), 'mean_standing': g.standing.mean(), 'mean_other': g.other.mean(),
        'mean_sitting_when_occupied': g.sitting[g.total > 0].mean(), 'mean_standing_when_occupied': g.standing[g.total > 0].mean()})
S = C.groupby('folder')[C.columns.tolist()].apply(summ); S.to_csv(RUN / 'ground/copresence_summary.csv'); print(S.round(2).T.to_string())
order = [('cam02b_1123', '11/23 (cam02b)'), ('cam02_a1127', '11/27 (cam02a)'), ('cam02_c1202', '12/02 (cam02c)')]
fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for a, (f, n) in zip(ax, order):
    g = C[C.folder == f]; m = int(max(g.sitting.max(), g.standing.max(), 1))
    H = pd.crosstab(g.sitting.clip(upper=3), g.standing.clip(upper=6), normalize=True)
    H = H.reindex(index=range(0, 4), columns=range(0, 7), fill_value=0)
    im = a.imshow(H.values * 100, origin='lower', cmap='Reds', vmin=0, aspect='auto')
    for i in range(4):
        for j in range(7):
            v = H.values[i, j] * 100
            if v >= 1: a.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=9, color='white' if v > 25 else 'black')
    a.set_title(f'{n}  ({len(g)} frames)'); a.set_xlabel('standing at the same moment (strict)'); a.set_xticks(range(7)); a.set_xticklabels([*map(str, range(6)), '6+'])
ax[0].set_ylabel('sitting at the same moment (strict)'); ax[0].set_yticks(range(4)); ax[0].set_yticklabels(['0','1','2','3+'])
fig.suptitle('Bench-left1 set: share of frames (%) by people sitting and standing there at the same moment')
fig.tight_layout(); fig.savefig(RUN / 'ground/copresence_bench_left1.png', dpi=110)
