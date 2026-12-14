"""Scenario 1, Level 2 Group Status on the ESP32 ground run (v10): DBSCAN per frame on ground positions.
Who: every tracked person with a 5.0 position (sx/sy, else position_x/y) in the frame.
Clustering: DBSCAN(eps, min_samples=2) on (x, y) metres; eps 2.1 m = Behaviors/Gathering/description.md's
socialization distance, 1.5 m as a sensitivity check. Run twice: all people, and stationary people only
(speed < 0.5 m/s: the Gathering 'similar speed, 0 for stationary').
Group status per frame: co-presence (>= 2 people in a cluster), group count, size, centroid, in the provisional
bench-left1 zone (x -0.8..2.6, y -1..3 m). Groups are followed across frames inside a clip by member overlap
(Jaccard >= 0.5) -> group duration (capped by clip length; tracks never cross clips).
No orientation (GCFF) and no interaction: this is co-presence, not social groups.
Writes full_run/ground/groups_*.csv and groups_dbscan.png."""
import glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import DBSCAN
RUN = Path(__file__).resolve().parent / 'full_run'; OUT = RUN / 'ground'
ZX, ZY = (-0.8, 2.6), (-1.0, 3.0); STILL = 0.5
def run(eps, still_only):
    fr, gr = [], []
    for d in sorted(glob.glob(str(RUN / 'clips/*/ground_tracking/features_frames.csv.gz'))):
        clip = Path(d).parent.parent.name; folder = clip.split('__')[0]
        try: F = pd.read_csv(d, usecols=['track_id', 'frame', 't_s', 'sx', 'sy', 'position_x', 'position_y', 'speed'])
        except pd.errors.EmptyDataError: continue
        F['x'] = F.sx.fillna(F.position_x); F['y'] = F.sy.fillna(F.position_y); F = F.dropna(subset=['x', 'y'])
        if still_only: F = F[F.speed.lt(STILL)]
        prev, gid, live = [], 0, {}
        for f, g in F.groupby('frame'):
            lab = DBSCAN(eps=eps, min_samples=2).fit_predict(g[['x', 'y']].to_numpy()) if len(g) >= 2 else np.full(len(g), -1)
            cur = []
            for k in set(lab) - {-1}:
                m = g[lab == k]; cur.append((frozenset(m.track_id), m.x.mean(), m.y.mean(), len(m)))
            ids = []
            for mem, cx, cy, n in cur:   # follow groups by member overlap
                best, bj = None, 0.5
                for pid, pmem in prev:
                    j = len(mem & pmem) / len(mem | pmem)
                    if j >= bj: best, bj = pid, j
                if best is None: gid += 1; best = gid
                ids.append(best); live.setdefault(best, []).append((f, g.t_s.iloc[0], n, cx, cy))
            prev = list(zip(ids, [c[0] for c in cur]))
            fr.append(dict(folder=folder, clip_id=clip, frame=f, people=len(g), grouped=int(sum(c[3] for c in cur)), groups=len(cur),
                           max_size=max([c[3] for c in cur], default=0),
                           groups_in_zone=sum(ZX[0] <= c[1] <= ZX[1] and ZY[0] <= c[2] <= ZY[1] for c in cur)))
        clip_end = F.t_s.max() if len(F) else 0
        for k, rows in live.items():
            t = [r[1] for r in rows]; cx = np.mean([r[3] for r in rows]); cy = np.mean([r[4] for r in rows])
            gr.append(dict(folder=folder, clip_id=clip, group=k, start_s=min(t), end_s=max(t), duration_s=max(t) - min(t),
                           mean_size=np.mean([r[2] for r in rows]), max_size=max(r[2] for r in rows), cx=cx, cy=cy,
                           in_zone=ZX[0] <= cx <= ZX[1] and ZY[0] <= cy <= ZY[1],
                           touches_clip_edge=min(t) <= 0.5 or max(t) >= clip_end - 0.5))
    return pd.DataFrame(fr), pd.DataFrame(gr)
res = {}
for eps in [2.1, 1.5]:
    for still in [False, True]:
        Fr, Gr = run(eps, still); tag = f'eps{eps}_{"still" if still else "all"}'
        Fr.to_csv(OUT / f'groups_frames_{tag}.csv.gz', index=False); Gr.to_csv(OUT / f'groups_tracks_{tag}.csv', index=False)
        Gl = Gr[Gr.duration_s >= 3]   # a group must persist: >= 3 s
        for f, g in Fr.groupby('folder'):
            gg = Gl[Gl.folder == f]
            res[(tag, f)] = dict(frames=len(g), share_copresence=(g.groups > 0).mean(), mean_groups=g.groups.mean(),
                share_people_grouped=g.grouped.sum() / max(g.people.sum(), 1), median_max_size_when_grouped=g.max_size[g.groups > 0].median(),
                p90_max_size=g.max_size[g.groups > 0].quantile(.9), share_frames_group_in_zone=(g.groups_in_zone > 0).mean(),
                groups_3s=len(gg), groups_3s_in_zone=int(gg.in_zone.sum()), median_duration_s=gg.duration_s.median(),
                share_cut_by_clip=gg.touches_clip_edge.mean() if len(gg) else np.nan, size_2=(gg.max_size == 2).mean(),
                size_3_4=gg.max_size.between(3, 4).mean(), size_5plus=(gg.max_size >= 5).mean())
        if tag == 'eps2.1_still': main = (Fr, Gl)
S = pd.DataFrame(res).T; S.index.names = ['setting', 'folder']; S.to_csv(OUT / 'groups_summary.csv'); print(S.round(2).to_string())
Fr, Gl = main
order = [('cam02b_1123', '11/23'), ('cam02_a1127', '11/27'), ('cam02_c1202', '12/02')]
fig, ax = plt.subplots(1, 3, figsize=(13, 5.6), sharex=True, sharey=True)
for a, (f, n) in zip(ax, order):
    g = Gl[Gl.folder == f]
    sc = a.scatter(g.cx, g.cy, s=10 + 14 * g.max_size, c=g.duration_s, cmap='viridis', vmin=3, vmax=20, alpha=.6, edgecolors='none')
    a.plot([0, 1.75], [0, 0], 'k-', lw=3); a.add_patch(plt.Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ls='--', lw=1))
    a.set_title(f'{n}: {len(g)} groups, {int(g.in_zone.sum())} at bench-left1', fontsize=11); a.set_aspect('equal'); a.grid(alpha=.3)
ax[0].set_xlim(-7, 4); ax[0].set_ylim(-4, 10); ax[0].set_ylabel('y (m)'); [x.set_xlabel('x (m)') for x in ax]
fig.colorbar(sc, ax=ax, shrink=.8, label='group duration (s, capped by clip)')
fig.suptitle('DBSCAN groups (eps 2.1 m, stationary people, lasting >= 3 s): centroid; marker area = size; colour = duration', fontsize=11)
fig.savefig(OUT / 'groups_dbscan.png', dpi=110, bbox_inches='tight')
