"""Isotonic regression: the monotone map that turns a score into the probability that ORTrack's box is correct."""
import numpy as np


def isotonic(x, y):
    """Pool adjacent violators: the nondecreasing least-squares fit of y on x, returned as (block right ends, block
    means), so that np.interp(score, *isotonic(x, y)) evaluates the fitted map."""
    o = np.argsort(x, kind='stable')
    v, w, xe = [], [], []
    for xi, yi in zip(np.asarray(x)[o], np.asarray(y, float)[o]):
        v.append(yi), w.append(1.0), xe.append(xi)
        while len(v) > 1 and v[-2] >= v[-1]:  # merge blocks until the means increase
            ww = w[-2] + w[-1]
            v[-2], w[-2], xe[-2] = (v[-2] * w[-2] + v[-1] * w[-1]) / ww, ww, xe[-1]
            v.pop(), w.pop(), xe.pop()
    return np.array(xe), np.array(v)


_xs, _ys = isotonic([1, 2, 3, 4], [0, 1, 0, 1])
assert list(_xs) == [1, 3, 4] and list(_ys) == [0, 0.5, 1]
