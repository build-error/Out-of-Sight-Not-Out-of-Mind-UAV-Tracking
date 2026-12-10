"""Synthetic full occlusions: one ground-fixed black bar per long sequence.

A bar is defined in the frame of its crossing time t0 and carried into every other frame with the camera-motion
homographies, so it stays on the ground for the whole sequence. In frame t0 it lies across the target's main direction
of motion (vertical if |dx| >= |dy|, else horizontal) and is centred on the target's path. Its half-width a, along the
motion, is the smallest value (found by bisection) that hides the target for exactly the drawn number of frames L. Its
half-length b is log-uniform between the extent of the target's path along the bar and half the frame diagonal.

Nothing about a bar is hand-set:
  L         drawn from the real hidden stretches of the UAV123 validation half (29 runs of missing boxes)
  t0        uniform over the middle MID share of the sequence where the event fits
  labels    a box is present when at least half of it is visible (a box on the visible part can then still reach
            IoU 0.5), absent when at most 1/16 is visible (less than one of the 16 tokens a target spans in
            ORTrack's 4x crop of 256 px with 16 px patches), and in between it is not scored
  windows   CLEAR clear frames before an event and CAP after it (the recovery window)
A draw is rejected if the bar would black out more than ALPHA of any frame, if the target is not fully visible for
N_FULL frames before it is covered, or if ORTrack (the saved baseline run) was not on the target before the covering.
Each long sequence is masked in VERSIONS independent versions.

The random draws are consumed in a fixed order (some values are drawn and then replaced, see `build`), so the events
in data/bar_events/ are reproduced exactly from the seeds in tools/make_bar_events.py.
"""
import cv2
import numpy as np

from . import datasets, metrics

VERSIONS = 2  # independent bars per long sequence
GRID = (np.stack(np.meshgrid(np.arange(12) + 0.5, np.arange(12) + 0.5), -1).reshape(-1, 2) / 12)  # 12x12 points in a box
Q_BAR = 0.02  # superellipse |u|^50 + |v|^50 <= 1: a box with corners rounded below a pixel
ALPHA = 0.25  # bars may black out at most this share of any frame (no masking of targets that fill the view)
N_FULL = 30   # the target is fully visible for this many frames before each covering starts (about 1 s)
MID = 0.2     # the crossing time lies in the middle MID share of the sequence
T_MIN = 600   # only sequences of at least 600 frames (20 s) are masked
PRESENT, ABSENT = 0.5, 1 / 16  # visible share
CLEAR, CAP = 10, metrics.CAP   # clear frames before an event, recovery window after it
TRIES = 300                    # draws per sequence: a compute budget


def real_gaps():
    """Lengths of the hidden runs (missing boxes) in the UAV123 validation-half ground truth. The order follows
    data/split.json and matters: bars draw L by index into this array."""
    runs = []
    for v in datasets.split()['videos'].values():
        for q in v['sequences']:
            if v['half'] != 'val' or not q.startswith('uav123/'):
                continue
            g = datasets.baseline('uav123', q.split('/')[1])['gt']
            bad = ~(np.isfinite(g).all(1) & (g[:, 2] > 0))
            k = 0
            for b in list(bad) + [False]:
                if b:
                    k += 1
                elif k:
                    runs.append(k)
                    k = 0
    return np.array(runs)


_GAPS = None


def gaps():
    global _GAPS
    if _GAPS is None:
        _GAPS = real_gaps()
    return _GAPS


def labels(hid):
    """From the hidden share of each box: 1 present, 0 absent, -1 not scored, -2 unknown (no ground-truth box)."""
    v = 1 - hid
    return np.where(np.isnan(v), -2, np.where(v >= PRESENT, 1, np.where(v <= ABSENT, 0, -1)))


def run_at(absent, i):
    """Length of the run of True values through index i (0 if absent[i] is False)."""
    if not absent[i]:
        return 0
    a = i
    while a > 0 and absent[a - 1]:
        a -= 1
    b = i
    while b < len(absent) - 1 and absent[b + 1]:
        b += 1
    return b - a + 1


def runs(absent):
    out, k = [], 0
    for x in list(absent) + [False]:
        if x:
            k += 1
        elif k:
            out.append(k)
            k = 0
    return out


def cumulative(H):
    """G[t] maps frame 0 to frame t (H[k] maps frame k-1 to frame k)."""
    G = np.empty_like(H)
    G[0] = np.eye(3)
    for t in range(1, len(H)):
        G[t] = H[t] @ G[t - 1]
        G[t] /= G[t][2, 2]
    return G


def to_frame(G, src, dst):
    """Homographies from frames src (array) to one frame dst."""
    return G[dst] @ np.linalg.inv(G[src])


def warp(P, A, with_w=False):
    """Points P (..., n, 2) through homographies A (..., 3, 3); with_w also returns the projective w."""
    q = P @ A[..., :2, :2].swapaxes(-1, -2) + A[..., None, :2, 2]
    w = P @ A[..., 2:, :2].swapaxes(-1, -2) + A[..., None, 2:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        return (q / w, w[..., 0]) if with_w else q / w


def inside(P, w, s):
    """Points P (..., 2), in the frame where bar s is defined, inside the bar. w <= 0 means the point maps from beyond
    the horizon of that frame (for example ground the drone has flown over), which cannot lie on the bar."""
    c, n = np.cos(s['theta']), np.sin(s['theta'])
    x, y = P[..., 0] - s['cx'], P[..., 1] - s['cy']
    u, v = (c * x + n * y) / s['a'], (-n * x + c * y) / s['b']
    with np.errstate(over='ignore', invalid='ignore'):
        r = np.abs(u) ** (1 / s['q']) + np.abs(v) ** (1 / s['q']) <= 1
    return r & (w > 0)


def hits(gt, G, shapes, ts):
    """Which grid points of the box at each frame in ts lie under any bar, and which boxes exist."""
    g = gt[ts]
    ok = np.isfinite(g).all(1) & (g[:, 2] > 0) & (g[:, 3] > 0)
    pts = np.where(ok[:, None, None], g[:, None, :2] + GRID[None] * g[:, None, 2:], 0)
    hit = np.zeros(pts.shape[:2], bool)
    for s in shapes:
        hit |= inside(*warp(pts, to_frame(G, ts, s['t0']), True), s)
    return hit, ok


def share(hit, ok):
    out = hit.mean(1)
    out[~ok] = np.nan
    return out


def hidden_share(gt, G, shapes, ts):
    """Share of the box at each frame in ts covered by the bars; NaN where there is no ground-truth box."""
    return share(*hits(gt, G, shapes, ts))


def coverage(shape, G, shapes, ts, step=16):
    """Largest share of the frame the bars black out over frames ts, on a coarse pixel grid."""
    Hh, Ww = shape
    ys, xs = np.mgrid[step / 2:Hh:step, step / 2:Ww:step]
    pts = np.stack([xs, ys], -1).reshape(-1, 2)
    best = 0.0
    for t in ts:
        m = np.zeros(len(pts), bool)
        for s in shapes:
            m |= inside(*warp(pts, to_frame(G, t, s['t0']), True), s)
        best = max(best, m.mean())
    return best


def full_before(hs, t0):
    """True if the box is fully visible for the N_FULL frames before the covering that runs through t0."""
    c = t0
    while c > 0 and not hs[c - 1] == 0:  # a missing box (NaN) also extends the covered run
        c -= 1
    return c >= N_FULL and bool((hs[c - N_FULL:c] == 0).all())


def mask(shape, G, shapes, t, step=2):
    """Frame t's bar mask (H, W bool): the same point test as the labels on every second pixel, then upsampled."""
    Hh, Ww = shape
    ys, xs = np.mgrid[step / 2:Hh:step, step / 2:Ww:step]
    pts = np.stack([xs, ys], -1).reshape(-1, 2)
    m = np.zeros(len(pts), bool)
    for s in shapes:
        m |= inside(*warp(pts, to_frame(G, t, s['t0']), True), s)
    m = m.reshape(xs.shape).astype(np.uint8)
    return cv2.resize(m, (Ww, Hh), interpolation=cv2.INTER_NEAREST).astype(bool)


def render(img, G, shapes, t):
    """Frame t with every bar blacked out (a new image)."""
    out = img.copy()
    out[mask(img.shape[:2], G, shapes, t)] = 0
    return out


def build(gt, G, shape, seed, pred):
    """The bar for one sequence version: the first draw that passes every check and gives a scored event.
    Returns ([bar], labels), or ([], labels) when no draw passes within TRIES."""
    rng = np.random.default_rng(seed)
    GAPS = gaps()
    LMAX = int(GAPS.max())
    Hh, Ww = shape
    T = len(gt)
    ok = np.isfinite(gt).all(1) & (gt[:, 2] > 0) & (gt[:, 3] > 0)
    bmax = 0.5 * np.hypot(Hh, Ww)
    allt = np.arange(T)
    shapes, lab = [], labels(np.zeros(T))
    lab[~ok] = -2
    for _ in range(TRIES):
        L = int(rng.choice(GAPS))
        lo_t, hi_t = CLEAR + L // 2 + CLEAR, T - L // 2 - CAP - 1
        lo_t, hi_t = max(lo_t, int(np.ceil((1 - MID) / 2 * T))), min(hi_t, int((1 + MID) / 2 * T) + 1)
        if hi_t <= lo_t:
            continue
        t0 = int(rng.integers(lo_t, hi_t))
        w0, w1 = t0 - L // 2 - CLEAR, t0 + (L - L // 2) + CAP
        if any(not (w1 <= s['w0'] or w0 >= s['w1']) for s in shapes) or not ok[t0 - L // 2:t0 + (L - L // 2)].all():
            continue
        gap = np.arange(t0 - L // 2, t0 + (L - L // 2))
        A = to_frame(G, gap, t0)  # the gap's boxes in frame t0, where the bar is defined
        corners = np.stack([gt[gap, :2], gt[gap, :2] + gt[gap, 2:], np.stack([gt[gap, 0], gt[gap, 1] + gt[gap, 3]], 1),
                            np.stack([gt[gap, 0] + gt[gap, 2], gt[gap, 1]], 1)], 1)
        corners = warp(corners, A)
        c = corners.mean(1)
        d = c[-1] - c[0]
        u = np.hypot(*d)
        if u == 0:
            continue
        ctr = c[L // 2]
        nrm = np.array([-d[1], d[0]]) / u
        bmin = float(np.abs((corners.reshape(-1, 2) - ctr) @ nrm).max())
        if bmin >= bmax:
            continue
        # q, b and theta below come from an earlier shape family; they are drawn and then replaced so that the random
        # stream, and with it every event, stays the same
        s = dict(t0=t0, L=L, w0=w0, w1=w1, q=float(1 - rng.random()), b=float(np.exp(rng.uniform(np.log(bmin), np.log(bmax)))),
                 theta=float(np.arctan2(d[1], d[0])), cx=float(ctr[0]), cy=float(ctr[1]))
        s_b = s['b']
        s.update(q=Q_BAR, theta=0.0 if abs(d[0]) >= abs(d[1]) else float(np.pi / 2))
        ax = np.array([-np.sin(s['theta']), np.cos(s['theta'])])  # the bar's long axis
        lo_b = float(np.abs((corners.reshape(-1, 2) - ctr) @ ax).max())  # extent of the path along the bar
        if lo_b >= bmax:
            continue
        f = (np.log(s_b) - np.log(bmin)) / (np.log(bmax) - np.log(bmin))  # the drawn quantile, mapped to [lo_b, bmax]
        s['b'] = float(np.exp(np.log(lo_b) + f * (np.log(bmax) - np.log(lo_b))))
        win = np.arange(max(0, w0 - LMAX), min(T, w1 + LMAX))
        i0 = t0 - win[0]
        base, okw = hits(gt, G, shapes, win)

        def run_len(a):
            s['a'] = a
            return run_at(labels(share(base | hits(gt, G, [s], win)[0], okw)) == 0, i0)
        lo, hi = 1.0, 2 * bmax
        if run_len(hi) < L:
            continue
        for _ in range(30):  # bisection on the half-width
            mid = (lo + hi) / 2
            if run_len(mid) < L:
                lo = mid
            else:
                hi = mid
        if run_len(hi) != L:  # leaves s['a'] = hi
            continue
        hs = hidden_share(gt, G, shapes + [s], allt)
        new = labels(hs)
        absent = new == 0
        r = runs(absent)
        if (new[:CLEAR] == 0).any() or (new[:CLEAR] == -1).any() or (r and max(r) > LMAX):
            continue
        if any(run_at(absent, p['t0']) != p['L'] for p in shapes):
            continue
        if not all(full_before(hs, p['t0']) for p in shapes + [s]):
            continue
        if not events(new, gt, pred, [s]):
            continue  # ORTrack was not on the target before the covering: the event would not be scored
        if coverage(shape, G, shapes + [s], allt) > ALPHA:
            continue  # the bar would black out too much of some frame
        return [s], new
    return shapes, lab


def events(lab, gt, pred, shapes):
    """One event per bar: s = first absent frame of the run through t0, reappear = first present frame after it.
    Scored only if ORTrack was on the target (mean IoU >= 0.5) over the BEFORE frames before the covering began."""
    out = []
    for p in shapes:
        s = p['t0']
        while s > 0 and lab[s - 1] == 0:
            s -= 1
        r = p['t0']
        while r < len(lab) and lab[r] != 1:
            r += 1
        if r + CAP > len(lab) or (lab[s:r] == -2).any():
            continue
        c = s
        while c > 0 and lab[c - 1] != 1:
            c -= 1  # first frame the target is no longer fully visible
        before = metrics.frame_iou(pred[max(0, c - metrics.BEFORE):c], gt[max(0, c - metrics.BEFORE):c])
        if c - metrics.BEFORE < 1 or not np.nanmean(before) >= metrics.IOU_OK:
            continue
        out.append(dict(s=int(s), reappear=int(r), absent=int(p['L']), entering=int(s - c)))
    return out


def _self_check():
    G = np.stack([np.eye(3)] * 3)
    s = dict(t0=0, cx=50.0, cy=50.0, theta=0.0, a=20.0, b=10.0, q=0.5)
    gt = np.array([[45, 45, 10, 10], [0, 0, 10, 10], [65, 45, 10, 10.0]])
    h = hidden_share(gt, G, [s], np.arange(3))
    assert h[0] == 1 and h[1] == 0 and 0 < h[2] < 0.5
    G[2] = np.array([[1, 0, 100], [0, 1, 0], [0, 0, 1.0]])  # the camera moved: the ground point is now 100 px right
    gt[2] = [145, 45, 10, 10]
    assert hidden_share(gt, G, [s], np.arange(3))[2] == 1
    assert render(np.full((100, 200, 3), 255, np.uint8), G, [s], 2)[50, 150].max() == 0
    bar = dict(t0=0, cx=50.0, cy=50.0, theta=0.0, a=5.0, b=400.0, q=Q_BAR)  # vertical bar x in [45, 55]
    assert hidden_share(np.array([[46, 0, 8, 8], [46, 90, 8, 8], [70, 50, 8, 8.0]]), np.stack([np.eye(3)] * 3), [bar],
                        np.arange(3)).tolist() == [1, 1, 0]
    assert full_before(np.r_[np.zeros(30), 0.3, 1, 1], 31) and not full_before(np.r_[np.zeros(29), 0.3, 1, 1], 30)
    assert not full_before(np.r_[np.zeros(20), np.nan, np.zeros(10), 1.0], 31)
    assert abs(coverage((100, 200), np.stack([np.eye(3)] * 2), [dict(bar, cx=100.0, a=50.0)], [1], step=2) - 0.5) < 0.02
    assert list(labels(np.array([1.0, 0.0, 0.5, np.nan]))) == [0, 1, 1, -2]
    assert runs([0, 1, 1, 0, 1]) == [2, 1] and run_at([0, 1, 1, 0], 2) == 2


_self_check()
