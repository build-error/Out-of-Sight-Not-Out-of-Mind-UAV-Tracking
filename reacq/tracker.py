"""The closed loop: frozen ORTrack inside a trust-weighted Kalman filter that also places ORTrack's search region.

Every frame:
  1. Predict the box with a constant-velocity Kalman filter. While the target is lost (k >= 1 frames without an
     accepted box) the velocity decays by rho per frame and the prediction is kept inside the image and within 1/4 to
     4 times the size of the last accepted box.
  2. Search once with ORTrack on a crop centred on the prediction. The crop side follows the filter's uncertainty:
     side = 2 sqrt(q_k max(Pxx, Pyy)) + size, clipped to 4 to 8 target sizes (4 = ORTrack's own crop), where q_k is
     a conformal quantile for the current number of lost frames k.
  3. Turn the search into a trust c in [0, 1], the calibrated probability that ORTrack's box is correct: from
     ORTrack's own peak score ("score trust") or from the presence head ("learned trust").
  4. Gate: a box whose squared Mahalanobis distance from the prediction exceeds 13.28 (chi-square, 4 degrees of
     freedom, 0.99) is rejected and gets c = 0. The gate does not depend on c.
  5. An accepted box (c > 0) updates the filter with measurement noise R / c, so a doubtful box moves it less.
  6. While the target is lost, ORTrack also searches its own 4x crop, which starts at the last accepted ORTrack box
     and then follows ORTrack's own output. If that crop gives c >= 0.9 for three frames in a row, with IoU >= 0.5
     between consecutive boxes, the filter restarts on it. This is how a target that reappears far from the
     prediction is picked up again.
  The reported box is the filter's state.

All settings are frozen in configs/ and were fitted on the UAV123 validation half only.
"""
import json
import os

import numpy as np

from . import datasets, metrics, ortrack, paths
from .kalman import KF, to_cbox

GATE = 13.28           # chi-square 4 dof, 0.99
C_RESTART, N_RESTART = 0.9, 3  # own-crop restart: trust >= 0.9 on 3 frames in a row (DeepSORT's 3 confirmations)
WARM = 30              # an event window starts this many frames before the target starts to vanish


def load_json(name):
    return json.load(open(os.path.join(paths.CONFIGS, name)))


FILTER = load_json('filter.json')  # noise settings, rho, q_k per lost-frame bin


def q_for(k):
    """Conformal quantile q_k for k frames since the last accepted box."""
    b = next(i for i, (a, z) in enumerate(FILTER['k_bins']) if a <= k <= z)
    return FILTER['q_k'][b]


def side_for(P, q, size):
    """Search-crop side from the position covariance P (2x2): the q-region of the prediction plus one target size,
    clipped to 4 to 8 target sizes."""
    return float(np.clip(2 * np.sqrt(q * max(P[0, 0], P[1, 1])) + size, 4 * size, 8 * size))


def clamp(kf, ref_box, Ww, Hh):
    """Keep a coasting prediction sane: centre inside the image and size within 1/4 to 4 times the last accepted box."""
    kf.x[0], kf.x[1] = np.clip(kf.x[0], 0, Ww), np.clip(kf.x[1], 0, Hh)
    ref, s = np.sqrt(ref_box[2] * ref_box[3]), np.sqrt(kf.x[2] * kf.x[3])
    r = np.clip(s, ref / 4, ref * 4) / s
    kf.x[2:4] *= r


def fresh(box):
    """A new filter on box (x, y, w, h); the noise settings are in units of the target size."""
    size0 = np.sqrt(box[2] * box[3])
    return KF(to_cbox(box), *(FILTER[k] * size0 for k in ('qc', 'qwh', 'rc', 'rwh')))


class Trust:
    """c for the ORTrack search that just ran. 'score': isotonic map of ORTrack's Hann peak score. 'learned': isotonic
    map of the presence head's probability (needs ortrack.setup(with_output=True))."""

    def __init__(self, kind, tracker=None, captured=None, torch=None):
        self.kind = kind
        if kind == 'score':
            cal = load_json('score_calibration.json')
            self.x, self.y = np.array(cal['x']), np.array(cal['y'])
        elif kind == 'learned':
            from . import presence_head
            cal = load_json('head_calibration.json')
            self.x, self.y = np.array(cal['x']), np.array(cal['y'])
            head = presence_head.Head.load(torch, os.path.join(paths.CHECKPOINTS, 'presence_head.pt'))
            self.p = lambda: float(head.prob(presence_head.features(tracker, captured, torch)[None])[0])
        else:
            raise ValueError(kind)

    def __call__(self, score):
        return float(np.interp(score if self.kind == 'score' else self.p(), self.x, self.y))


def run_ortrack(tracker, captured, frames, init_box, mask_fn):
    """Plain ORTrack from init_box: its own 4x crop on its own last box. Log per frame: Hann score, 0, crop factor."""
    n = len(frames)
    out, log = np.zeros((n, 4)), np.zeros((n, 3))
    tracker.state, tracker.params.search_factor = list(init_box), 4.0
    for i in range(n):
        img = mask_fn(i, frames[i]())
        log[i, 2] = tracker.params.search_factor
        out[i] = tracker.track(img)['target_bbox']
        log[i, 0] = ortrack.hann_score(tracker, captured)
    return out, log


def run_reacq(tracker, captured, trust, frames, init_box, mask_fn):
    """Our method on `frames` (a list of functions returning RGB images) from init_box (x, y, w, h).
    mask_fn(i, img) returns the image ORTrack sees (bars drawn in, or img unchanged).
    Returns the boxes (n, 4) and a log (n, 12): score, c (0 if rejected), d2, k, restarted, own-crop score,
    prior centre x and y, prior covariance Pxx Pxy Pyy, q_k."""
    n = len(frames)
    out, log = np.zeros((n, 4)), np.full((n, 12), np.nan)
    kf = fresh(init_box)
    unit = KF([0, 0, 1, 1], FILTER['qc'], FILTER['qwh'], 1, 1).Q  # process noise for a target of size 1
    R1 = np.diag([FILTER['rc'], FILTER['rc'], FILTER['rwh'], FILTER['rwh']]) ** 2
    anchor, k = list(init_box), 0  # last accepted box; frames since then
    own, ocand, ohits = list(init_box), None, 0  # own crop, its last confident box, confident frames in a row
    for i in range(n):
        img = mask_fn(i, frames[i]())
        Hh, Ww = img.shape[:2]
        kf.Q = unit * kf.x[2] * kf.x[3]
        kf.F[4, 4] = kf.F[5, 5] = FILTER['rho'] if k >= 1 else 1.0
        kf.predict()
        if k >= 1:
            clamp(kf, anchor, Ww, Hh)
        cx, cy, w, h = kf.x[:4]
        size = np.sqrt(w * h)
        qk = q_for(max(k, 1))
        log[i, 6:12] = cx, cy, kf.P[0, 0], kf.P[0, 1], kf.P[1, 1], qk
        side = min(side_for(kf.P[:2, :2], qk, size), 2 * max(Ww, Hh))  # 4x when the filter is sure
        z, s = ortrack.look(tracker, captured, img, [cx - w / 2, cy - h / 2, w, h], side / size)
        c = trust(s)
        kf.R = R1 * size ** 2
        d2 = kf.d2(to_cbox(z))
        if d2 > GATE:
            c = 0.0
        restart, s2 = False, np.nan
        if k >= 1 and c == 0:  # lost: also search ORTrack's own crop
            own, s2 = ortrack.look(tracker, captured, img, own, 4.0)
            if trust(s2) >= C_RESTART:
                ohits = ohits + 1 if ocand is not None and metrics.frame_iou(np.array([ocand]), np.array([own]))[0] >= 0.5 else 1
                ocand = list(own)
            else:
                ocand, ohits = None, 0
            if ohits >= N_RESTART:
                restart, z = True, own
        if restart:
            f = fresh(z)
            kf.x, kf.P, k = f.x, f.P, 0
        elif c > 0:
            kf.R = R1 * size ** 2 / c
            kf.update(to_cbox(z))
            k = 0
        else:
            k += 1
        cx, cy, w, h = kf.x[:4]
        out[i] = [cx - w / 2, cy - h / 2, w, h]
        if k == 0:
            anchor = list(out[i])
            own, ocand, ohits = list(z), None, 0  # the own crop restarts from the last accepted ORTrack box
        log[i, :6] = s, c, d2, k, restart, s2
    return out, log


METHODS = ('ortrack', 'score_trust', 'learned_trust')


def run(method, tracker, captured, trust, frames, init_box, mask_fn):
    if method == 'ortrack':
        return run_ortrack(tracker, captured, frames, init_box, mask_fn)
    return run_reacq(tracker, captured, trust[method], frames, init_box, mask_fn)


def events(eval_set):
    """Every scored event of a set: the frozen bar events, then the real full occlusions (labelled hidden runs where
    ORTrack was on the target before)."""
    ds = datasets.dataset(eval_set)
    evs = [dict(id=e['id'], kind='bar', seq=e['seq'], s=e['s'], L=e['reappear'] - e['s'], shapes=e['shapes'])
           for e in datasets.bar_events(eval_set)]
    for n in datasets.sequences(eval_set):
        d = datasets.baseline(ds, n)
        for e in metrics.events(d['gt'], d['pred']):
            if e['on_target']:
                evs.append(dict(id=f"r{n}_{e['start']}", kind='real', seq=n, s=e['start'], L=e['reappear'] - e['start']))
    return evs


def event_window(ds, e):
    """Inputs for one event: the window runs from WARM frames before the target vanishes to CAP + HOLD frames after it
    reappears. ORTrack's only state is its template (frame 0) and its last box, so starting from the baseline's box
    just before the window gives what a full run would. On a bar event the bar is drawn in every frame, the template
    frame included. Returns (template image, gt, baseline pred, w0, w1, frames, mask_fn)."""
    from . import bars
    d = datasets.baseline(ds, e['seq'])
    gt, pred = d['gt'], d['pred']
    s, L = e['s'], e['L']
    w0, w1 = max(1, s - WARM), min(len(gt), s + L + metrics.CAP + metrics.HOLD)
    frames = [datasets.frame_getter(ds, e['seq'], t) for t in range(w0, w1)]
    img0 = datasets.frame_getter(ds, e['seq'], 0)()
    if e['kind'] == 'real':
        return img0, gt, pred, w0, w1, frames, lambda i, img: img
    G = bars.cumulative(datasets.homographies(ds, e['seq']))
    cache = {}

    def mask_fn(i, img):  # each frame is rendered once even when ORTrack searches it twice
        if i not in cache:
            cache.clear()
            cache[i] = bars.render(img, G, e['shapes'], w0 + i)
        return cache[i]
    return bars.render(img0, G, e['shapes'], 0), gt, pred, w0, w1, frames, mask_fn
