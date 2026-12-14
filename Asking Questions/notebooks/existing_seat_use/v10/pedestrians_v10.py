"""Pedestrians around the bench-left1 set + the 'anatomy' plan (ESP32 ground run, v10).
Set footprint (provisional, from the calibration points): front bench A-B on y = 0, x 0..1.75; back bench about
2 m behind (its right feet project to x 1.5-1.8, y 1.7-2.3); table between. Footprint = x 0..1.75, y -0.3..2.3 m.
Passer-by: a track (inside one clip) with median speed >= 0.5 m/s and >= 2 m travelled. For each passer-by:
closest approach to the footprint, closest approach to any stationary person (speed < 0.5 m/s) in the same frame,
and how many stationary people were within 3 m of the footprint at that moment (the crowd).
Writes full_run/ground/pedestrians_tracks.csv, pedestrians_summary.csv, anatomy_bench_left1.png,
pedestrians_distance_by_crowd.png. Positions: 5.0 sx/sy, else position_x/y."""
import glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
RUN = Path(__file__).resolve().parent / 'full_run'; OUT = RUN / 'ground'
FX, FY = (0.0, 1.75), (-0.3, 2.3)
def dist_rect(x, y):
    dx = np.maximum.reduce([FX[0] - x, np.zeros_like(x), x - FX[1]]); dy = np.maximum.reduce([FY[0] - y, np.zeros_like(y), y - FY[1]])
    return np.hypot(dx, dy)
L = pd.read_csv(RUN / 'processing_ledger.csv'); mins = L.groupby('folder').encoded_duration_s.sum() / 60
P, SIT, STD, PATHS = [], [], [], []
for d in sorted(glob.glob(str(RUN / 'clips/*/ground_tracking'))):
    d = Path(d); clip = d.parent.name; folder = clip.split('__')[0]
    try: F = pd.read_csv(d / 'features_frames.csv.gz', usecols=['track_id', 'frame', 't_s', 'sx', 'sy', 'position_x', 'position_y', 'speed'])
    except (FileNotFoundError, pd.errors.EmptyDataError): continue
    F['x'] = F.sx.fillna(F.position_x); F['y'] = F.sy.fillna(F.position_y); F = F.dropna(subset=['x', 'y'])
    F['state'] = 'other'
    for b in ['Standing', 'Sitting']:
        try: E = pd.read_csv(d / f'{b}_episodes.csv')
        except (FileNotFoundError, pd.errors.EmptyDataError): continue
        for e in E[E.status.eq('evaluated') & E.confidence.ge(.5)].itertuples():
            F.loc[(F.track_id == e.track_id) & F.t_s.between(e.window_start_s, e.window_end_s), 'state'] = b.lower()
    SIT.append(F[F.state == 'sitting'][['x', 'y']].assign(folder=folder)); STD.append(F[F.state == 'standing'][['x', 'y']].assign(folder=folder))
    still = F[F.speed.lt(.5)]; still_d = dist_rect(still.x.to_numpy(), still.y.to_numpy())
    crowd = still[still_d <= 3].groupby('frame').track_id.nunique()
    for t, g in F.groupby('track_id'):
        g = g.sort_values('frame'); travel = np.hypot(np.diff(g.x), np.diff(g.y)).sum()
        if len(g) < 5 or g.speed.median() < .5 or travel < 2: continue
        dr = dist_rect(g.x.to_numpy(), g.y.to_numpy()); k = int(np.argmin(dr)); fk = g.frame.iloc[k]
        others = still[(still.frame == fk) & (still.track_id != t)]
        dp = float(np.hypot(others.x - g.x.iloc[k], others.y - g.y.iloc[k]).min()) if len(others) else np.nan
        # closest approach to any stationary person over the whole pass
        m = still[still.frame.isin(g.frame) & (still.track_id != t)].merge(g[['frame', 'x', 'y']], on='frame', suffixes=('', '_p'))
        dmin_person = float(np.hypot(m.x - m.x_p, m.y - m.y_p).min()) if len(m) else np.nan
        P.append(dict(folder=folder, clip_id=clip, track_id=t, n=len(g), travel_m=travel, speed=g.speed.median(),
                      min_dist_footprint=float(dr.min()), crowd_at_closest=int(crowd.get(fk, 0)), min_dist_stationary_person=dmin_person,
                      entered_ring=bool((dr <= 1.5).any()), crossed_footprint=bool((dr == 0).any())))
        PATHS.append(g[['x', 'y']].assign(folder=folder, key=f'{clip}_{t}'))
P = pd.DataFrame(P); P.to_csv(OUT / 'pedestrians_tracks.csv', index=False)
P['crowd_band'] = pd.cut(P.crowd_at_closest, [-1, 0, 2, 4, 99], labels=['0', '1-2', '3-4', '5+'])
S = P.groupby('folder').agg(passersby=('track_id', 'size'), median_min_dist_footprint=('min_dist_footprint', 'median'),
    share_within_1_5m=('entered_ring', 'mean'), share_crossing_footprint=('crossed_footprint', 'mean'),
    median_min_dist_stationary_person=('min_dist_stationary_person', 'median'))
S['recorded_min'] = mins; S['passersby_per_min'] = S.passersby / S.recorded_min; S.to_csv(OUT / 'pedestrians_summary.csv'); print(S.round(2).to_string())
C = P.groupby('crowd_band', observed=False).agg(n=('track_id', 'size'), median_min_dist_footprint=('min_dist_footprint', 'median'),
    q25=('min_dist_footprint', lambda s: s.quantile(.25)), q75=('min_dist_footprint', lambda s: s.quantile(.75)),
    share_within_1_5m=('entered_ring', 'mean'), median_min_dist_person=('min_dist_stationary_person', 'median'))
C.to_csv(OUT / 'pedestrians_by_crowd.csv'); print(C.round(2).to_string())
SIT = pd.concat(SIT); STD = pd.concat(STD); PATHS = pd.concat(PATHS)
# --- anatomy plan
fig, ax = plt.subplots(figsize=(8.2, 7.6))
for k, g in PATHS.groupby('key'): ax.plot(g.x, g.y, color='#9aa0a6', lw=.6, alpha=.35, zorder=1)
ax.plot([], [], color='#9aa0a6', lw=1.5, label=f'passer-by paths ({len(P)})')
ax.hexbin(STD.x, STD.y, gridsize=60, extent=(-4, 5, -4, 5), mincnt=8, cmap='Blues', alpha=.85, zorder=2)
ax.hexbin(SIT.x, SIT.y, gridsize=60, extent=(-4, 5, -4, 5), mincnt=8, cmap='Reds', alpha=.85, zorder=3)
ax.add_patch(plt.Rectangle((0, -0.12), 1.75, .24, color='k', zorder=5)); ax.add_patch(plt.Rectangle((0, 1.88), 1.75, .24, color='k', zorder=5))
ax.add_patch(plt.Rectangle((.35, .75), 1.05, .5, fc='#d8d2c4', ec='k', zorder=4))
ax.text(.875, -.45, 'front bench (A–B)', ha='center', fontsize=8); ax.text(.875, 2.35, 'back bench (approx.)', ha='center', fontsize=8); ax.text(.875, 1.0, 'table', ha='center', va='center', fontsize=8)
ax.scatter([], [], marker='h', s=80, c='#c0392b', label='sitting (strict), frame density'); ax.scatter([], [], marker='h', s=80, c='#2471a3', label='standing (strict), frame density')
ax.scatter(4.45, -3.6, marker='s', c='k', zorder=6); ax.text(4.3, -3.35, 'ESP32', fontsize=8, ha='right')
ax.set_xlim(-4, 5); ax.set_ylim(-4, 5); ax.set_aspect('equal'); ax.grid(alpha=.25); ax.set_xlabel('x (m), origin A'); ax.set_ylabel('y (m)')
ax.legend(loc='upper left', fontsize=8, framealpha=.9); ax.set_title('Bench-left1 chess table, three ESP32 days pooled', fontsize=11)
fig.tight_layout(); fig.savefig(OUT / 'anatomy_bench_left1.png', dpi=120)
# --- distance by crowd
fig, ax = plt.subplots(figsize=(6.4, 3.6))
x = np.arange(len(C)); ax.errorbar(x, C.median_min_dist_footprint, yerr=[C.median_min_dist_footprint - C.q25, C.q75 - C.median_min_dist_footprint], fmt='o', color='#333', capsize=4)
for i, n in enumerate(C.n): ax.text(i, C.q75.iloc[i] + .15, f'n={n}', ha='center', fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(C.index.astype(str)); ax.set_xlabel('stationary people within 3 m of the set at that moment')
ax.set_ylabel('closest approach to the set (m)'); ax.set_title('Passers-by: closest approach to the bench-left1 set\n(median and interquartile range)', fontsize=10); ax.grid(alpha=.3, axis='y')
fig.tight_layout(); fig.savefig(OUT / 'pedestrians_distance_by_crowd.png', dpi=120)
# --- within-day version (replaces the pooled chart): passers-by whose path comes within 6 m of the set
Q = P[P.min_dist_footprint <= 6].copy(); bands = ['0', '1-2', '3-4', '5+']
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), sharey=False)
for k, (f, n, c) in enumerate([('cam02b_1123', '11/23', '#2471a3'), ('cam02_c1202', '12/02', '#c0392b')]):
    g = Q[Q.folder == f].groupby('crowd_band', observed=False)
    for j, (col, lab) in enumerate([('min_dist_footprint', 'closest approach to the set (m)'), ('min_dist_stationary_person', 'closest approach to a stationary person (m)')]):
        med = g[col].median(); q1 = g[col].quantile(.25); q3 = g[col].quantile(.75); cnt = g.size()
        xs = np.arange(4) + (k - .5) * .18; ok = cnt.reindex(bands).fillna(0).to_numpy() >= 5
        m, a1, a3 = med.reindex(bands).to_numpy(), q1.reindex(bands).to_numpy(), q3.reindex(bands).to_numpy()
        ax[j].errorbar(xs[ok], m[ok], yerr=[m[ok] - a1[ok], a3[ok] - m[ok]], fmt='o-', color=c, capsize=3, label=n if j == 0 else None)
        ax[j].set_xticks(range(4)); ax[j].set_xticklabels(bands); ax[j].set_ylabel(lab, fontsize=9); ax[j].grid(alpha=.3, axis='y'); ax[j].set_ylim(0, 6)
        ax[j].set_xlabel('stationary people within 3 m of the set at that moment', fontsize=9)
ax[0].legend(fontsize=9); ax[0].set_title('Paths move away from the set as the crowd grows', fontsize=10)
ax[1].set_title('...and do not squeeze closer to the people there', fontsize=10)
fig.suptitle('Passers-by within 6 m of the bench-left1 set (median, interquartile range; bands with >= 5 passers-by)', fontsize=10)
fig.tight_layout(); fig.savefig(OUT / 'pedestrians_distance_by_crowd.png', dpi=120)
print(Q.groupby(['folder', 'crowd_band'], observed=True).agg(n=('track_id', 'size'), set=('min_dist_footprint', 'median'), person=('min_dist_stationary_person', 'median'), within=('entered_ring', 'mean')).round(2).to_string())
