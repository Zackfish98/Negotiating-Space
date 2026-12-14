"""GoPro (Section 8 tables, via report_utils) with the same analyses as the ESP32 ground run, and a
camera-depth comparison. Same site frame (origin A), same bench-left1 zone / footprint, same strict filter
(evaluated, confidence >= 0.5, counted only, image-only out, censored in, latest rule versions).
GoPro movement = one position per person per second (inside each camera's study area), with clock and
7.0 person_id across clips, so durations and group changes are measurable; ESP32 tracks are clip-local.
Writes full_run/gopro/*.csv and *.png. Shared code and tables are read only."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import DBSCAN
V = Path(__file__).resolve().parent; ROOT = V.parents[3]; OUT = V / 'full_run/gopro'; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / 'Naming_Behaviors')); sys.path.insert(0, str(ROOT)); import report_utils as ru
ZX, ZY, FX, FY, EPS, STILL = (-.8, 2.6), (-1., 3.), (0., 1.75), (-.3, 2.3), 2.1, .5
T = ru.load_tables('nycmancolumbuspark'); M = T['movement']; I = T['instances']
S = ru.select(I, ['sitting', 'standing'], None, None, ['evaluated'], .5, True, False, True, 'latest')
cov = T['coverage'].groupby(['date', 'camera']).duration_s.sum() / 60
def inz(x, y): return x.between(*ZX) & y.between(*ZY)
def drect(x, y):
    dx = np.maximum.reduce([FX[0] - x, np.zeros_like(x), x - FX[1]]); dy = np.maximum.reduce([FY[0] - y, np.zeros_like(y), y - FY[1]]); return np.hypot(dx, dy)
M = M[M.counted.eq(True) & M.image_only.ne(True)].copy().sort_values(['person_id', 't_s'])
# speed: 1 s steps, centred median of 3 (same smoothing idea as 5.0)
M['seg'] = (M.groupby('person_id').t_s.diff().fillna(99) > 2).cumsum()
M['sx'] = M.groupby('seg').x.transform(lambda s: s.rolling(3, center=True, min_periods=1).median())
M['sy'] = M.groupby('seg').y.transform(lambda s: s.rolling(3, center=True, min_periods=1).median())
d = np.hypot(M.groupby('seg').sx.diff(), M.groupby('seg').sy.diff()) / M.groupby('seg').t_s.diff()
M['speed'] = d.groupby(M.seg).transform(lambda s: s.bfill().ffill())
M['state'] = 'other'
for b in ['standing', 'sitting']:
    for r in S[S.behavior == b].itertuples():
        m = (M.person_id == r.person_id) & M.t_s.between(r.start_s, r.end_s); M.loc[m, 'state'] = b
res = {}
for (date, cam), g in M.groupby(['date', 'camera']):
    key = f'{date} {cam}'; rm = cov.get((date, cam), np.nan); s = S[(S.date == date) & (S.camera == cam)]
    sz = s[inz(s.x, s.y)]
    R = dict(recorded_min=rm, strict_sitting=int((s.behavior == 'sitting').sum()), strict_standing=int((s.behavior == 'standing').sum()),
             sitting_at_set=int((sz.behavior == 'sitting').sum()), standing_at_set=int((sz.behavior == 'standing').sum()),
             sitting_people_at_set=sz[sz.behavior == 'sitting'].person_id.nunique(), standing_people_at_set=sz[sz.behavior == 'standing'].person_id.nunique())
    for b in ['sitting', 'standing']:
        q = sz[(sz.behavior == b) & ~(sz.censored_start.astype(bool) | sz.censored_end.astype(bool))]
        R[f'{b}_dur_median_s'] = q.duration_s.median(); R[f'{b}_dur_p75_s'] = q.duration_s.quantile(.75); R[f'{b}_dur_p90_s'] = q.duration_s.quantile(.9)
    qs = sz[sz.behavior == 'sitting']; R['sitting_front_seat_y0_1.1'] = int(qs.y.between(0, 1.1).sum()); R['sitting_back_seat_y1.1_2'] = int(qs.y.between(1.1, 2.0).sum())
    # co-presence per second
    Z = g[inz(g.sx, g.sy)]; secs = g.t_s.round().unique()
    c = Z.groupby([Z.t_s.round(), 'state']).person_id.nunique().unstack(fill_value=0).reindex(columns=['sitting', 'standing', 'other'], fill_value=0)
    c = c.reindex(secs, fill_value=0); c['total'] = c.sum(1)
    R.update(seconds=len(c), share_any_person=(c.total > 0).mean(), share_any_sitting=(c.sitting > 0).mean(), share_2plus_sitting=(c.sitting >= 2).mean(),
             share_sitting_and_standing=((c.sitting > 0) & (c.standing > 0)).mean(), share_standing_no_sitting=((c.standing > 0) & (c.sitting == 0)).mean(),
             median_total=c.total.median(), max_total=c.total.max())
    # DBSCAN per second, stationary people, groups followed by person_id overlap
    st = g[g.speed < STILL]; prev, gid, live, n_frames, grouped, people = [], 0, {}, 0, 0, 0
    for t, h in st.groupby(st.t_s.round()):
        n_frames += 1; people += len(h)
        lab = DBSCAN(eps=EPS, min_samples=2).fit_predict(h[['sx', 'sy']].to_numpy()) if len(h) >= 2 else np.full(len(h), -1)
        cur = [(frozenset(h.person_id[lab == k]), h.sx[lab == k].mean(), h.sy[lab == k].mean()) for k in set(lab) - {-1}]
        grouped += sum(len(m) for m, _, _ in cur); ids = []
        for mem, cx, cy in cur:
            best, bj = None, .5
            for pid, pm in prev:
                j = len(mem & pm) / len(mem | pm)
                if j >= bj: best, bj = pid, j
            if best is None: gid += 1; best = gid
            ids.append(best); live.setdefault(best, []).append((t, mem, cx, cy))
        prev = list(zip(ids, [m for m, _, _ in cur]))
    G = []
    for k, rows in live.items():
        mems = [r[1] for r in rows]; changes = sum(len(a ^ b) > 0 for a, b in zip(mems, mems[1:]))
        allm = frozenset().union(*mems); cx, cy = np.mean([r[2] for r in rows]), np.mean([r[3] for r in rows])
        G.append(dict(group=k, start=rows[0][0], end=rows[-1][0], duration_s=rows[-1][0] - rows[0][0] + 1, max_size=max(len(m) for m in mems),
                      distinct_members=len(allm), member_changes=changes, in_zone=ZX[0] <= cx <= ZX[1] and ZY[0] <= cy <= ZY[1]))
    G = pd.DataFrame(G); G.to_csv(OUT / f'groups_{date}_{cam}.csv', index=False); Gl = G[G.duration_s >= 3] if len(G) else G
    Gz = Gl[Gl.in_zone] if len(Gl) else Gl
    R.update(groups_3s=len(Gl), groups_3s_at_set=len(Gz), group_dur_median_s=Gz.duration_s.median() if len(Gz) else np.nan,
             group_dur_p90_s=Gz.duration_s.quantile(.9) if len(Gz) else np.nan, group_max_size_median=Gz.max_size.median() if len(Gz) else np.nan,
             groups_at_set_with_member_change=(Gz.member_changes > 0).mean() if len(Gz) else np.nan,
             group_distinct_members_median=Gz.distinct_members.median() if len(Gz) else np.nan,
             share_seconds_copresence=np.nan if n_frames == 0 else None)
    # passers-by: continuous person segments, median speed >= 0.5, travel >= 2 m
    crowd = st[drect(st.sx.to_numpy(), st.sy.to_numpy()) <= 3].groupby(st.t_s.round()).person_id.nunique()
    P = []
    for sgm, h in g.groupby('seg'):
        if len(h) < 3: continue
        trav = np.hypot(np.diff(h.sx), np.diff(h.sy)).sum()
        if h.speed.median() < STILL or trav < 2: continue
        dr = drect(h.sx.to_numpy(), h.sy.to_numpy()); k = int(np.argmin(dr)); tk = round(h.t_s.iloc[k])
        o = st[(st.t_s.round() == tk) & (st.person_id != h.person_id.iloc[0])]
        P.append(dict(min_dist=float(dr.min()), crowd=int(crowd.get(tk, 0)), entered=bool((dr <= 1.5).any()), crossed=bool((dr == 0).any()),
                      min_person=float(np.hypot(o.sx - h.sx.iloc[k], o.sy - h.sy.iloc[k]).min()) if len(o) else np.nan))
    P = pd.DataFrame(P); P['band'] = pd.cut(P.crowd, [-1, 0, 2, 4, 99], labels=['0', '1-2', '3-4', '5+']); P.to_csv(OUT / f'passers_{date}_{cam}.csv', index=False)
    Q = P[P.min_dist <= 6]
    R.update(passers=len(P), passers_per_min=len(P) / rm, share_crossing_set=P.crossed.mean())
    for b, h in Q.groupby('band', observed=True):
        if len(h) >= 5: R[f'passers_{b}_n'] = len(h); R[f'passers_{b}_dist_m'] = h.min_dist.median(); R[f'passers_{b}_person_m'] = h.min_person.median(); R[f'passers_{b}_within1.5'] = h.entered.mean()
    res[key] = R
R = pd.DataFrame(res); R.to_csv(OUT / 'gopro_summary.csv'); print(R.round(2).to_string())
