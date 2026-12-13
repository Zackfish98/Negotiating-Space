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

Multi-cue matching where distance fails (pass boxes and hue signatures): a detection with no
trusted ground point (xy NaN: the body is cut off, e.g. legs behind a bench) never updates a
track's Kalman position. It can only continue an existing track whose last box it overlaps
(IoU >= held_iou, or >= held_iou_no_hue when the colours can't be compared) and whose clothing
hue it matches (Bhattacharyya distance <= held_hue). The track then holds its last trusted ground
position (velocity zeroed) and stays alive for as long as it keeps matching, so max_age never ends
a seated person. With start_untrusted, an unmatched untrusted detection starts an image-only track
(no ground position) that continues the same way, and takes a ground position from the first
trusted detection that overlaps it; without it, people hidden from the start would vanish.

Holds stick to one person (Zach's check 2026-12-12: held06, 01ag track 1038, switched between two
people sitting side by side): a track with a ground position (held, or about to be held) continues by
overlap only with a detection it clearly owns: the detection's overlap with this track's last box must
beat its overlap with every other live track's box by held_iou_margin, and where the colours compare,
its hue must be closer to this track than to that neighbour. Otherwise the held track waits (and can
end after max_age); it never jumps to the neighbour.

    ids, held = trk.update(xy, R, conf, boxes=boxes, sigs=sigs, return_held=True)
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

TENTATIVE, CONFIRMED, COASTED = 0, 1, 2
SWAP_HUE_MAX = 0.35  # swap gating: a track can't take a detection whose clothing hue is farther than this from its
#                      running hue when another live track fits that detection better ...
SWAP_NEIGHBOUR_M = 1.5  # ... another live track = within this on the ground, or whose last box overlaps the detection
SWAP_OVERLAP = 0.3  #     (IoU >= this: image-only neighbours, who have no ground position)
STILL_MS = 0.3  # held, or slower than this (m/s): also prefer continuity of the head in the image:
HEAD_SLACK = 0.3  # refuse only when the detection's head is over this x box width from the track's last head ...
HEAD_NEARER = 0.6  # ... and an established neighbour's last head is nearer than this x that distance
GATE_WAIT_MAX = 300  # gate waits: frames a waiting track may go without aging (its person was refused, not lost);
#                      after this it ages normally, so a track that keeps being refused can still end
HELD_IOU_MARGIN = 0.15  # held tracks: own overlap must beat the best other live track's by this much
SPAWN_IOU_MAX = 0.3  # an untrusted detection overlapping an existing track's box this much starts no new track
#                      (most likely that track's person seen twice; 0.6 let 44% more duplicate fragments through on 01aa)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _hue_dist(s, t):
    """Mean Bhattacharyya distance over the body parts both signatures have; None if none shared."""
    common = [p for p in s if p in t] if s and t else []
    if not common:
        return None
    return float(np.mean([np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(s[p] * t[p])))) for p in common]))


class _Track:
    def __init__(self, tid, y, R, dt, wx, wy, vmax):
        self.id, self.state, self.hits, self.misses = tid, TENTATIVE, 1, 0
        self.dt, self.vmax = dt, vmax
        self.F = np.array([[1, dt, 0, 0], [0, 1, 0, 0], [0, 0, 1, dt], [0, 0, 0, 1]], float)
        G = np.array([[dt ** 2 / 2, 0], [dt, 0], [0, dt ** 2 / 2], [0, dt]])
        self.Q = G @ np.diag([wx, wy]) @ G.T
        self.H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], float)
        self.x = self.P = None  # image-only track (no ground position yet) when y is None
        if y is not None:
            self.init_ground(y, R)
        self.box, self.sig, self.held = None, {}, False
        self.waited, self.wait_run, self.last_wait = False, 0, -10 ** 9  # swap-gate waiting (GroundBasedTracker)

    def init_ground(self, y, R):
        self.x = np.array([y[0], 0.0, y[1], 0.0])  # px, vx, py, vy
        self.P = np.diag([R[0, 0], self.vmax ** 2 / 3, R[1, 1], self.vmax ** 2 / 3])

    def predict(self):
        if self.x is None:
            return
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def hold(self):
        """Keep the last trusted ground position: no drift while held."""
        if self.x is not None:
            self.x[1] = self.x[3] = 0.0
            self.x[0], self.x[2] = self.last_xy

    def look(self, box, sig, alpha=0.2):
        """Remember the latest box and a running clothing-hue signature."""
        if box is not None:
            self.box = box
        for p, h in (sig or {}).items():
            self.sig[p] = h if p not in self.sig else (1 - alpha) * self.sig[p] + alpha * h

    def distance(self, y, R):
        """Mapped Mahalanobis distance + log det(S), as in UCMCTrack."""
        if self.x is None:
            return 1e9  # image-only tracks are matched by overlap, not distance
        S = self.H @ self.P @ self.H.T + R
        d = y - self.H @ self.x
        return float(d @ np.linalg.solve(S, d) + np.log(np.linalg.det(S)))

    def update(self, y, R):
        if self.x is None:
            self.init_ground(y, R)
        else:
            S = self.H @ self.P @ self.H.T + R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + K @ (y - self.H @ self.x)
            self.P = (np.eye(4) - K @ self.H) @ self.P
        self.last_xy = (self.x[0], self.x[2])


class GroundBasedTracker:
    def __init__(self, fps, a1=30.0, a2=30.0, wx=2.0, wy=2.0, vmax=3.0, max_age=10, high_score=0.5,
                 held_iou=0.5, held_hue=0.2, held_iou_no_hue=0.7, start_untrusted=True,
                 held_iou_margin=HELD_IOU_MARGIN, swap_hue_max=None, gate_wait_holds=True, no_rival_wait=False):
        """a1 / a2: max cost for high- / low-confidence matches; wx, wy: process noise
        (acceleration variance, m²/s⁴); vmax: m/s, sets a new track's velocity spread;
        max_age: frames a lost track is kept; high_score: confidence splitting the two stages.
        held_iou / held_hue / held_iou_no_hue / start_untrusted: multi-cue matching of detections
        with no trusted ground point; held_iou_margin: how clearly a held track must own its
        detection (module docstring; None = off)."""
        self.dt, self.a1, self.a2 = 1.0 / fps, a1, a2
        self.wx, self.wy, self.vmax, self.max_age, self.high = wx, wy, vmax, max_age, high_score
        self.held_iou, self.held_hue, self.held_iou_no_hue = held_iou, held_hue, held_iou_no_hue
        self.start_untrusted = start_untrusted
        self.held_iou_margin = held_iou_margin
        self.swap_hue_max = swap_hue_max  # None = no swap gating (the WILDTRACK scripts)
        self.gate_wait_holds = gate_wait_holds  # frames waited because of the gate don't count toward max_age
        self.no_rival_wait = no_rival_wait  # held / still tracks also wait with no rival when their own person is there
        self.n_gate_ended = 0  # tracks removed within max_age of a gate wait
        self.gate_events, self.n_updates = [], 0  # (update number, track id, detection index in that frame, why)
        self.n_refused = 0  # held continuations refused because a neighbour's box claimed the detection as much
        self.n_refused_why = {"margin": 0, "hue": 0}
        self.tracks, self.next_id = [], 0

    @staticmethod
    def _head(box):
        return np.array([(box[0] + box[2]) / 2, box[1]])

    def _swap_gate(self, t, j, xy, boxes, sigs):
        """Swap gating (Zach's check 2026-12-12, 01aa tracks 16 / 1047 / 1100: a track jumped onto the seated person
        beside it when that neighbour's detection got a box-bottom ground point, and its own person went on as a new
        track). Refuse t taking detection j when (1) its hue is over swap_hue_max from t's running hue and a live
        neighbour (within SWAP_NEIGHBOUR_M on the ground, or overlapping the detection's box) has a closer hue, or (2) t
        is held or still and the detection's head (top-centre of the box) is nearer a neighbour's last head than t's.
        When unsure, the track waits. Returns the reason it refuses ("hue" / "head"), or None."""
        if self.swap_hue_max is None or boxes[j] is None:
            return None
        box = boxes[j]
        rivals = []
        for o in self.tracks:
            if o is t or o.misses > 1 or o.box is None:
                continue
            near = (o.x is not None and np.isfinite(xy[j]).all() and np.hypot(o.x[0] - xy[j][0], o.x[2] - xy[j][1]) <= SWAP_NEIGHBOUR_M)
            if near or _iou(o.box, box) >= SWAP_OVERLAP:
                rivals.append(o)
        h_t = _hue_dist(t.sig, sigs[j])
        # a held / still track whose own person is still detected on its last box this frame, offered a detection whose
        # colour is far off, waits, whether or not another track wants that detection (01aa 1047 / 1074: hue 0.80, the
        # person beside them not tracked yet)
        if (self.no_rival_wait and h_t is not None and h_t > self.swap_hue_max and t.box is not None
                and (t.held or (t.x is not None and np.hypot(t.x[1], t.x[3]) < STILL_MS))
                and any(k != j and b_ is not None and _iou(t.box, b_) >= SWAP_OVERLAP for k, b_ in enumerate(boxes))):
            return "own"
        if not rivals:
            return None
        if h_t is not None and h_t > self.swap_hue_max:
            if any((h := _hue_dist(o.sig, sigs[j])) is not None and h < h_t for o in rivals):
                return "hue"
        still = t.held or (t.x is not None and np.hypot(t.x[1], t.x[3]) < STILL_MS)
        if still and t.box is not None:
            hj = self._head(box)
            d_t = np.linalg.norm(hj - self._head(t.box))
            if d_t > HEAD_SLACK * (t.box[2] - t.box[0]):  # the detection's head isn't where this track's head was ...
                if any(o.state != TENTATIVE and np.linalg.norm(hj - self._head(o.box)) < HEAD_NEARER * d_t for o in rivals):
                    return "head"  # ... and clearly is where an established neighbour's was
        return None

    def _match(self, tracks, dets, xy, R, thresh, boxes=None, sigs=None, gated=None):
        if not tracks or not len(dets):
            return [], list(tracks), list(dets)
        C = np.array([[tracks[i].distance(xy[j], R[j]) for j in dets] for i in range(len(tracks))])
        if boxes is not None and self.swap_hue_max is not None:
            C0 = C.copy()
            for a, t in enumerate(tracks):
                for b, j in enumerate(dets):
                    if C0[a, b] <= thresh and (gated is None or gated[j]):
                        why = self._swap_gate(t, j, xy, boxes, sigs)
                        if why:
                            C[a, b] = 1e9
                            if C0[a, b] == C0[a].min():  # it was this track's best detection: the track waits
                                self.gate_events.append((self.n_updates, t.id, j, why))
                                t.waited, t.last_wait = True, self.n_updates
        rows, cols = linear_sum_assignment(np.where(C > thresh, 1e6, C))
        pairs = [(tracks[r], dets[c]) for r, c in zip(rows, cols) if C[r, c] <= thresh]
        used_t, used_d = {id(t) for t, _ in pairs}, {d for _, d in pairs}
        return pairs, [t for t in tracks if id(t) not in used_t], [d for d in dets if d not in used_d]

    def _owns(self, t, box, sig, iou):
        """Held exclusivity: does track t (with a ground position) clearly own this detection? Its
        overlap must beat every other live track's by held_iou_margin, and its hue must be closer than
        that neighbour's where both compare."""
        best, nb = 0.0, None
        for o in self.tracks:
            if o is t or o.box is None or o.misses > 1:
                continue
            v = _iou(o.box, box)
            if v > best:
                best, nb = v, o
        if nb is None:
            return True
        if iou - best < self.held_iou_margin:
            self.n_refused_why["margin"] += 1
            return False
        h_t, h_n = _hue_dist(t.sig, sig), _hue_dist(nb.sig, sig)
        if h_t is None or h_n is None or h_t < h_n:
            return True
        self.n_refused_why["hue"] += 1
        return False

    def _match_overlap(self, tracks, dets, boxes, sigs):
        """One-to-one matches by box overlap + clothing hue; err toward not matching. Tracks with a
        ground position (held, or about to be held) only take a detection they clearly own (_owns)."""
        if not tracks or not dets:
            return [], list(tracks), list(dets)
        C = np.full((len(tracks), len(dets)), 1e6)
        for a, t in enumerate(tracks):
            if t.box is None:
                continue
            for b, j in enumerate(dets):
                iou = _iou(t.box, boxes[j])
                hue = _hue_dist(t.sig, sigs[j])
                if hue is None:
                    if iou >= self.held_iou_no_hue:
                        C[a, b] = (1 - iou) + self.held_hue
                elif iou >= self.held_iou and hue <= self.held_hue:
                    C[a, b] = (1 - iou) + hue
                if (C[a, b] < 1e6 and t.x is not None and self.held_iou_margin is not None
                        and not self._owns(t, boxes[j], sigs[j], iou)):
                    C[a, b] = 1e6
                    self.n_refused += 1
        rows, cols = linear_sum_assignment(C)
        pairs = [(tracks[r], dets[c]) for r, c in zip(rows, cols) if C[r, c] < 1e6]
        used_t, used_d = {id(t) for t, _ in pairs}, {d for _, d in pairs}
        return pairs, [t for t in tracks if id(t) not in used_t], [d for d in dets if d not in used_d]

    def update(self, xy, R, conf, boxes=None, sigs=None, return_held=False, gated=None):
        """gated: per detection, whether the swap gate applies to it (None = all); e.g. only box-bottom ground points."""
        xy, R, conf = np.asarray(xy, float).reshape(-1, 2), np.asarray(R, float).reshape(-1, 2, 2), np.asarray(conf, float)
        n = len(xy)
        boxes = [None] * n if boxes is None else [np.asarray(b, float) for b in boxes]
        sigs = [None] * n if sigs is None else list(sigs)
        multi = boxes[0] is not None if n else False
        ok = ~np.isnan(xy).any(1) & np.isfinite(R).all(axis=(1, 2))
        ids, held = np.full(n, -1), np.zeros(n, bool)
        for t in self.tracks:
            t.predict()
            t.waited = False
        high = [j for j in range(n) if ok[j] and conf[j] >= self.high]
        low = [j for j in range(n) if ok[j] and conf[j] < self.high]
        untrusted = [j for j in range(n) if not ok[j]] if multi else []
        ground = [t for t in self.tracks if t.x is not None]
        live = [t for t in ground if t.state != TENTATIVE]
        tent = [t for t in ground if t.state == TENTATIVE]

        gb, gs = (boxes, sigs) if multi else (None, None)
        p1, live_left, high_left = self._match(live, high, xy, R, self.a1, gb, gs, gated)  # 1: confident detections
        p2, live_left, low_left = self._match(live_left, low, xy, R, self.a2, gb, gs, gated)  # 2: weak detections, leftover tracks
        p3, tent_left, high_left = self._match(tent, high_left, xy, R, self.a1, gb, gs, gated)  # 3: tentative tracks
        p4 = p5 = []
        img_only = [t for t in self.tracks if t.x is None]
        if multi:
            # 4: trusted detections left over vs image-only tracks (someone hidden from the start stands up);
            #    established tracks pick first, tentative ones take what's left
            # held tracks too: someone who walked on while their legs were hidden comes back away from the
            # held point, beyond the distance gate; image continuity says it is the same person
            img_est = [t for t in img_only if t.state != TENTATIVE] + [t for t in live_left if t.held]
            p4a, img_left, high_left = self._match_overlap(img_est, high_left, boxes, sigs)
            p4b, img_tent_left, high_left = self._match_overlap([t for t in img_only if t.state == TENTATIVE], high_left, boxes, sigs)
            p4 = p4a + p4b
            # 5: untrusted detections vs tracks not matched this frame (sitting down, legs hidden): established
            #    tracks first, then tentative image-only ones, so a fresh duplicate never steals a person
            taken = {id(t) for t, _ in p1 + p2 + p3 + p4}
            free, seen_ids = [], set()
            for t in live_left + img_left:
                if t.state != TENTATIVE and id(t) not in taken and id(t) not in seen_ids:
                    free.append(t)
                    seen_ids.add(id(t))
            p5a, _, untrusted_left = self._match_overlap(free, untrusted, boxes, sigs)
            p5b, _, untrusted_left = self._match_overlap(img_tent_left, untrusted_left, boxes, sigs)
            p5 = p5a + p5b
        else:
            img_left, untrusted_left = img_only, []
        matched = set()
        for t, j in p4:
            if t.x is not None:  # a held track re-found by overlap: restart its position at the trusted point
                t.x = None
        for t, j in p1 + p2 + p3 + p4:
            t.update(xy[j], R[j])
            t.held = False
            matched.add(id(t))
            self._confirm(t, ids, j, boxes, sigs)
        for t, j in p5:
            t.hold() if t.x is not None else None
            t.held = t.x is not None
            matched.add(id(t))
            self._confirm(t, ids, j, boxes, sigs)
            held[j] = t.held and ids[j] >= 0
        for t in self.tracks:
            if id(t) not in matched:
                # the gate refused its person, who is right there: it waited, it didn't lose them (up to GATE_WAIT_MAX)
                if self.gate_wait_holds and t.waited and t.wait_run < GATE_WAIT_MAX:
                    t.wait_run += 1
                else:
                    t.misses += 1
                if t.state == CONFIRMED:
                    t.state = COASTED
            else:
                t.wait_run = 0
        keep = []
        for t in self.tracks:
            gone = (t.state == TENTATIVE and t.misses >= 2) or (t.state == COASTED and t.misses > self.max_age)
            if gone and t.state != TENTATIVE and self.n_updates - t.last_wait <= self.max_age + 1:
                self.n_gate_ended += 1
            if not gone:
                keep.append(t)
        self.tracks = keep
        for j in high_left:  # new tentative tracks
            t = _Track(self.next_id, xy[j], R[j], self.dt, self.wx, self.wy, self.vmax)
            t.last_xy = (xy[j][0], xy[j][1])
            t.look(boxes[j], sigs[j])
            self.tracks.append(t)
            self.next_id += 1
        if self.start_untrusted:
            seen = [t.box for t in self.tracks if t.box is not None]
            for j in untrusted_left:  # new image-only tentative tracks (no ground position) ...
                if any(_iou(b, boxes[j]) >= SPAWN_IOU_MAX for b in seen):
                    continue  # ... but not on top of an existing track: that would be a duplicate of it
                t = _Track(self.next_id, None, None, self.dt, self.wx, self.wy, self.vmax)
                t.look(boxes[j], sigs[j])
                self.tracks.append(t)
                self.next_id += 1
        self.n_updates += 1
        return (ids, held) if return_held else ids

    @staticmethod
    def _confirm(t, ids, j, boxes, sigs):
        t.hits, t.misses = t.hits + 1, 0
        if t.state == TENTATIVE and t.hits >= 2:
            t.state = CONFIRMED
        elif t.state == COASTED:
            t.state = CONFIRMED
        if t.state == CONFIRMED:
            ids[j] = t.id
        t.look(boxes[j], sigs[j])


UCMCTracker = GroundBasedTracker  # old name, kept for the WILDTRACK test scripts
