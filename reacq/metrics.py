"""Metrics. Boxes are (x, y, w, h) in pixels; ground-truth rows are NaN while the target is hidden.

  frames to recover R   frames from the reappearance frame until IoU >= 0.5 holds for HOLD frames in a row, the run
                        starting within CAP frames; an event not recovered in that window is recorded as MISS = 31
  Success AUC           computed as ORTrack's own evaluation does: every frame counts, a hidden frame is a failure
  intervals             95% paired bootstrap, resampling whole sequences (frames of one sequence are not independent)
"""
import numpy as np

HOLD = 5        # IoU must stay >= IOU_OK for this many frames to count as recovered
CAP = 30        # the recovered run must start within this many frames of reappearance (about 1 s)
MISS = CAP + 1  # frames to recover recorded for an event not recovered within CAP frames
IOU_OK = 0.5
BEFORE = 10     # frames before an occlusion used to check that ORTrack was on the target


def iou(a, b):
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    ix = np.clip(np.minimum(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, 1] + a[:, 3], b[:, 1] + b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = ix * iy
    return inter / (a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter)


def frame_iou(pred, gt):
    """Per-frame IoU, NaN where the target is hidden."""
    out = np.full(len(gt), np.nan)
    v = ~np.isnan(gt[:, 0])
    out[v] = iou(pred[v], gt[v])
    return out


def events(gt, pred=None):
    """Real full occlusions: one per hidden run that ends with the target visible again, as dicts with start (first
    hidden frame), reappear (first visible frame after it) and length. With pred, also on_target: the mean IoU over
    the BEFORE frames before the run is >= IOU_OK. Only on_target events are scored for recovery."""
    hidden = np.isnan(gt[:, 0])
    out = []
    for r in np.where(hidden[:-1] & ~hidden[1:])[0] + 1:
        s = r - 1
        while s > 0 and hidden[s - 1]:
            s -= 1
        if s == 0:
            continue  # hidden from the first frame: nothing to lose
        e = dict(start=int(s), reappear=int(r), length=int(r - s))
        if pred is not None:
            before = frame_iou(pred[max(0, s - BEFORE):s], gt[max(0, s - BEFORE):s])
            e['on_target'] = bool(np.nanmean(before) >= IOU_OK) if np.any(~np.isnan(before)) else False
        out.append(e)
    return out


def frames_to_recovery(ious, reappear, hold=HOLD, cap=CAP):
    """Frames from reappearance until IoU >= IOU_OK holds for `hold` frames in a row, with the run starting within
    `cap` frames; -1 if not recovered. A hidden frame (NaN) breaks a run. A run cut short by the end of the window
    counts if every remaining frame is on target."""
    ok = ious >= IOU_OK  # NaN compares False
    n = len(ious)
    for j in range(cap):
        i = reappear + j
        if i >= n:
            break
        if ok[i:i + hold].all():
            return j
    return -1


def success_auc(pred, gt):
    """Success AUC: mean share of frames with IoU above each threshold 0, 0.05, ..., 1; a hidden frame is a failure."""
    o = np.nan_to_num(frame_iou(pred, gt), nan=-1.0)
    return np.mean([(o > t).mean() for t in np.linspace(0, 1, 21)])


def wilson(k, n, z=1.96):
    """95% Wilson interval for a rate k / n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def seq_boot(d, seqs, n_boot=10000, seed=0):
    """Mean of the paired differences d and its 95% percentile bootstrap interval, resampling whole sequences:
    every value of a drawn sequence enters the resample together."""
    d, seqs = np.asarray(d, float), np.asarray(seqs)
    groups = [np.flatnonzero(seqs == s) for s in np.unique(seqs)]
    rng = np.random.default_rng(seed)
    draws = [np.nanmean(d[np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])])
             for _ in range(n_boot)]
    return float(np.nanmean(d)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _self_check():
    gt = np.array([[0, 0, 10, 10]] * 3 + [[np.nan] * 4] * 2 + [[0, 0, 10, 10]] * 8, float)
    pred = np.array([[0, 0, 10, 10]] * 13, float)
    ev = events(gt, pred)
    assert len(ev) == 1 and ev[0]['start'] == 3 and ev[0]['reappear'] == 5 and ev[0]['on_target']
    assert frames_to_recovery(frame_iou(pred, gt), 5) == 0
    assert abs(iou([0, 0, 10, 10], [5, 0, 10, 10])[0] - 1 / 3) < 1e-12
    assert seq_boot([1.0, 1.0, 1.0], ['a', 'a', 'b'], n_boot=10)[0] == 1.0


_self_check()
