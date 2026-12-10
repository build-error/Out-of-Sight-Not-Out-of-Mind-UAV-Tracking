"""How steady the output box is while the target is hidden.

  box jump      a frame where the output centre's acceleration (in target sizes) or its |log size change| exceeds the
                99th percentile of real target motion, measured on the ground truth of the UAV123 validation half
  centre error  median distance between the output and true centres over the hidden frames, in target sizes
"""
import numpy as np

from . import datasets

WARM = 30  # an event window starts WARM frames before the target starts to vanish (reacq/tracker.py)


def centre(b):
    return b[..., :2] + b[..., 2:] / 2


def size(b):
    with np.errstate(invalid='ignore'):
        return np.sqrt(b[..., 2] * b[..., 3])


def accel_change(b, s):
    """Per frame t (1 .. n-2): centre acceleration in units of s(t) and |log size change| from t to t+1; NaN if unknown."""
    c, z = centre(b), size(b)
    a = np.full(len(b), np.nan)
    d = np.full(len(b), np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        a[1:-1] = np.linalg.norm(c[2:] - 2 * c[1:-1] + c[:-2], axis=1) / s[1:-1]
        d[1:-1] = np.abs(np.log(z[2:] / z[1:-1]))
    return a, d


def reference():
    """99th percentiles of real centre acceleration and size change, from the validation-half ground truth."""
    A, D = [], []
    for n in datasets.sequences('uav123_val'):
        g = datasets.baseline('uav123', n)['gt']
        a, d = accel_change(g, size(g))
        A.append(a[np.isfinite(a) & np.isfinite(d)])
        D.append(d[np.isfinite(a) & np.isfinite(d)])
    A, D = np.concatenate(A), np.concatenate(D)
    return float(np.percentile(A, 99)), float(np.percentile(D, 99))


def score(box, g, gap, A99, D99):
    """Share of frames with a box jump and the median centre error, over the hidden frames `gap` (a slice) of one
    event window; g is the true box over the window (known throughout, since the bars are synthetic)."""
    s = size(g)
    a, d = accel_change(box, s)
    jump = (a > A99) | (d > D99)
    known = np.isfinite(a) & np.isfinite(d)
    k = known[gap]
    with np.errstate(invalid='ignore', divide='ignore'):
        err = np.linalg.norm(centre(box[gap]) - centre(g[gap]), axis=1) / s[gap]
    ok = np.isfinite(err)
    return dict(jump=float(jump[gap][k].mean()) if k.any() else np.nan,
                centre_error=float(np.median(err[ok])) if ok.any() else np.nan)


def _self_check():
    b = np.array([[0, 0, 10, 10], [1, 0, 10, 10], [2, 0, 10, 10], [30, 0, 10, 10.0]])
    a, d = accel_change(b, size(b))
    assert np.isnan(a[0]) and a[1] == 0 and abs(a[2] - 2.7) < 1e-9 and d[1] == 0


_self_check()
