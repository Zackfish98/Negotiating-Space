"""GroundBased tracker: follows people on the ground plane, in meters.

Method after UCMCTrack (Yi et al., AAAI 2024; github.com/corfyi/UCMCTrack, MIT), re-implemented
here (no PyTorch / repo dependency) for our own detections:
each person is a constant-velocity Kalman filter on the ground plane (m); detections are
matched by the Mapped Mahalanobis Distance, where a detection's pixel uncertainty is pushed
through the image → ground mapping (its Jacobian), so far-away detections get the large,
stretched uncertainty they really have. Association is two-stage like ByteTrack.

    trk = GroundBasedTracker(fps=10)
    for frame in frames:
        ids = trk.update(xy, R, conf)   # xy (N, 2) ground points, R (N, 2, 2), conf (N,)
                                        # → track id per detection, -1 if unassigned
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

TENTATIVE, CONFIRMED, COASTED = 0, 1, 2


class _Track:
    def __init__(self, tid, y, R, dt, wx, wy, vmax):
        self.id, self.state, self.hits, self.misses = tid, TENTATIVE, 1, 0
        self.x = np.array([y[0], 0.0, y[1], 0.0])  # px, vx, py, vy
        self.P = np.diag([R[0, 0], vmax ** 2 / 3, R[1, 1], vmax ** 2 / 3])
        self.F = np.array([[1, dt, 0, 0], [0, 1, 0, 0], [0, 0, 1, dt], [0, 0, 0, 1]], float)
        G = np.array([[dt ** 2 / 2, 0], [dt, 0], [0, dt ** 2 / 2], [0, dt]])
        self.Q = G @ np.diag([wx, wy]) @ G.T
        self.H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], float)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def distance(self, y, R):
        """Mapped Mahalanobis distance + log det(S), as in UCMCTrack."""
        S = self.H @ self.P @ self.H.T + R
        d = y - self.H @ self.x
        return float(d @ np.linalg.solve(S, d) + np.log(np.linalg.det(S)))

    def update(self, y, R):
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (y - self.H @ self.x)
        self.P = (np.eye(4) - K @ self.H) @ self.P


class GroundBasedTracker:
    def __init__(self, fps, a1=30.0, a2=30.0, wx=2.0, wy=2.0, vmax=3.0, max_age=10, high_score=0.5):
        """a1 / a2: max cost for high- / low-confidence matches; wx, wy: process noise
        (acceleration variance, m²/s⁴); vmax: m/s, sets a new track's velocity spread;
        max_age: frames a lost track is kept; high_score: confidence splitting the two stages."""
        self.dt, self.a1, self.a2 = 1.0 / fps, a1, a2
        self.wx, self.wy, self.vmax, self.max_age, self.high = wx, wy, vmax, max_age, high_score
        self.tracks, self.next_id = [], 0

    @staticmethod
    def _match(tracks, dets, xy, R, thresh):
        if not tracks or not len(dets):
            return [], list(tracks), list(dets)
        C = np.array([[tracks[i].distance(xy[j], R[j]) for j in dets] for i in range(len(tracks))])
        rows, cols = linear_sum_assignment(np.where(C > thresh, 1e6, C))
        pairs = [(tracks[r], dets[c]) for r, c in zip(rows, cols) if C[r, c] <= thresh]
        used_t, used_d = {id(t) for t, _ in pairs}, {d for _, d in pairs}
        return pairs, [t for t in tracks if id(t) not in used_t], [d for d in dets if d not in used_d]

    def update(self, xy, R, conf):
        xy, R, conf = np.asarray(xy, float).reshape(-1, 2), np.asarray(R, float).reshape(-1, 2, 2), np.asarray(conf, float)
        ok = ~np.isnan(xy).any(1)
        ids = np.full(len(xy), -1)
        for t in self.tracks:
            t.predict()
        high = [j for j in range(len(xy)) if ok[j] and conf[j] >= self.high]
        low = [j for j in range(len(xy)) if ok[j] and conf[j] < self.high]
        live = [t for t in self.tracks if t.state != TENTATIVE]
        tent = [t for t in self.tracks if t.state == TENTATIVE]

        p1, live_left, high_left = self._match(live, high, xy, R, self.a1)  # 1: confident detections
        p2, live_left, _ = self._match(live_left, low, xy, R, self.a2)  # 2: weak detections, leftover tracks
        p3, tent_left, high_left = self._match(tent, high_left, xy, R, self.a1)  # 3: tentative tracks
        for t, j in p1 + p2 + p3:
            t.update(xy[j], R[j])
            t.hits, t.misses = t.hits + 1, 0
            if t.state == TENTATIVE and t.hits >= 2:
                t.state = CONFIRMED
            elif t.state == COASTED:
                t.state = CONFIRMED
            if t.state == CONFIRMED:
                ids[j] = t.id
        for t in live_left + tent_left:
            t.misses += 1
            if t.state == CONFIRMED:
                t.state = COASTED
        self.tracks = [t for t in self.tracks
                       if not (t.state == TENTATIVE and t.misses >= 2) and not (t.state == COASTED and t.misses > self.max_age)]
        for j in high_left:  # new tentative tracks
            self.tracks.append(_Track(self.next_id, xy[j], R[j], self.dt, self.wx, self.wy, self.vmax))
            self.next_id += 1
        return ids


UCMCTracker = GroundBasedTracker  # old name, kept for the WILDTRACK test scripts
