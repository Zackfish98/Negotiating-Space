"""Per-clip view alignment for the ESP32 positions (v10 ground run).
The ESP32 mounts sagged / turned during each day, so each clip's view is registered to its
position's calibration reference frame (Data/Sites/<site>/<cam>/homography/reference_frame_raw.png)
with a similarity transform fitted on background features (upper part of the image, ORB + RANSAC).
Detections are later mapped clip pixels -> reference pixels before apply_homography.
Writes <run>/ground/clip_alignment.csv. Shared code is not changed."""
import argparse, json
from pathlib import Path
import cv2, numpy as np, pandas as pd
p = argparse.ArgumentParser(); p.add_argument('--repo', required=True); p.add_argument('--run', required=True); p.add_argument('--videos', default=None); p.add_argument('--folder', default=None); a = p.parse_args()
ROOT, RUN = Path(a.repo).resolve(), Path(a.run).resolve()
POS = {'cam02_a1127': 'cam02a', 'cam02b_1123': 'cam02b', 'cam02_c1202': 'cam02c'}
VIDEOS = Path(a.videos) if a.videos else Path(json.loads((RUN / 'settings.json').read_text())['videos'])
L = pd.read_csv(RUN / 'processing_ledger.csv')
if a.folder: L = L[L.folder == a.folder]
out = RUN / 'ground'; out.mkdir(exist_ok=True)
orb = cv2.ORB_create(4000); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
refs = {}
for folder, cam in POS.items():
    img = cv2.imread(str(ROOT / 'Data/Sites/nycmancolumbuspark' / cam / 'homography/reference_frame_raw.png'))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); h, w = g.shape
    m = np.zeros_like(g); m[:int(h * .55)] = 255
    refs[folder] = (orb.detectAndCompute(g, m), m, (w, h))
def grab(path, which):
    cap = cv2.VideoCapture(str(path)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0 if which == 'first' else max(0, n // 2)); ok, f = cap.read(); cap.release()
    return f if ok else None
rows = []
for it in L.itertuples():
    (k1, d1), m, (w, h) = refs[it.folder]
    rec = dict(clip_id=it.clip_id, folder=it.folder, position=POS[it.folder])
    for which in ['first', 'mid']:
        f = grab(VIDEOS / it.relative_path, which)
        if f is None:
            rec[f'{which}_ok'] = False; continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if g.shape[::-1] != (w, h):
            rec[f'{which}_ok'] = False; rec['note'] = f'size {g.shape[::-1]} != reference {(w, h)}'; continue
        k2, d2 = orb.detectAndCompute(g, m)
        if d2 is None or len(k2) < 30:
            rec[f'{which}_ok'] = False; continue
        mt = bf.match(d2, d1)
        A = np.float32([k2[x.queryIdx].pt for x in mt]); B = np.float32([k1[x.trainIdx].pt for x in mt])
        M, inl = cv2.estimateAffinePartial2D(A, B, ransacReprojThreshold=2.5, maxIters=5000)
        ok = M is not None and int(inl.sum()) >= 40
        rec[f'{which}_ok'] = bool(ok); rec[f'{which}_inliers'] = int(inl.sum()) if M is not None else 0
        if M is not None:
            for i, kk in enumerate(['a', 'b', 'tx', 'c', 'd', 'ty']): rec[f'{which}_{kk}'] = float(M.ravel()[i])
    rows.append(rec)
    print(it.clip_id, rec.get('first_inliers'), rec.get('first_tx'), rec.get('first_ty'), flush=True)
D = pd.DataFrame(rows)
# chosen transform: first frame if fitted, else the clip's middle frame, else the nearest fitted clip of the same position
def pick(r):
    for w in ['first', 'mid']:
        if r.get(f'{w}_ok'): return w
    return None
D['used'] = D.apply(pick, axis=1)
for k in ['a', 'b', 'tx', 'c', 'd', 'ty']:
    D[k] = [r[f'{r.used}_{k}'] if r.used else np.nan for _, r in D.iterrows()]
D['source'] = D.used.fillna('nearest_clip')
for pos, g in D.groupby('position'):
    g = g.sort_values('clip_id')
    filled = g[['a', 'b', 'tx', 'c', 'd', 'ty']].ffill().bfill()
    D.loc[g.index, ['a', 'b', 'tx', 'c', 'd', 'ty']] = filled.values
# within-clip drift: first vs mid transform at the image centre (px)
def drift(r):
    if not (r.get('first_ok') and r.get('mid_ok')): return np.nan
    c = np.array([640, 512, 1.0]) if r.position != 'cam02b' else np.array([320, 240, 1.0])
    M1 = np.array([[r.first_a, r.first_b, r.first_tx], [r.first_c, r.first_d, r.first_ty]])
    M2 = np.array([[r.mid_a, r.mid_b, r.mid_tx], [r.mid_c, r.mid_d, r.mid_ty]])
    return float(np.linalg.norm(M1 @ c - M2 @ c))
D['within_clip_drift_px'] = D.apply(drift, axis=1)
D['rotation_deg'] = np.degrees(np.arctan2(D.c, D.a)); D['scale'] = np.hypot(D.a, D.c)
D.to_csv(out / (f'clip_alignment_{a.folder}.csv' if a.folder else 'clip_alignment.csv'), index=False)
print('ALIGNMENT DONE', len(D), D.source.value_counts().to_dict(), flush=True)
