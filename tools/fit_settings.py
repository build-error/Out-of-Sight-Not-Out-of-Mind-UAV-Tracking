"""Refit the settings in configs/ from the UAV123 validation half and compare them with the shipped values.

  noise       ORTrack's box noise R (robust spread of its centre and size error on frames where it is correct) and the
              process noise Q (spread of the target's frame-to-frame acceleration and size change, camera motion
              removed with the homographies), both in units of target size              -> configs/filter.json
  score       isotonic map from ORTrack's Hann peak score to the rate at which its box is correct (IoU >= 0.5 with a
              visible target) over every validation frame of the baseline               -> configs/score_calibration.json
  head-data   (GPU) plain ORTrack with the presence head on every validation sequence: the head's p per frame
  head        isotonic map from p to the same correctness label                        -> configs/head_calibration.json

The velocity decay rho and the region quantiles q_k were fitted during development on the same half, with event sets
that are not part of this release, and are shipped as frozen values.

  python tools/fit_settings.py noise | score | head-data | head        (add --write to overwrite configs/)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reacq import datasets, metrics, paths  # noqa: E402
from reacq.calibration import isotonic  # noqa: E402
from reacq.kalman import to_cbox  # noqa: E402

VAL = datasets.sequences('uav123_val')
HEAD_P = os.path.join(paths.RESULTS, 'head_p_validation')


def warp_point(H, p):
    q = H @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def jacobian(H, p):
    """Derivative of warp_point at p (2x2): carries a velocity and a size into the next frame."""
    x, y = p
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    u, v = warp_point(H, p)
    return (H[:2, :2] - np.outer([u, v], H[2, :2])) / w


def robust_std(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def trimmed_std(x, keep=0.99):
    lo, hi = np.quantile(x, [(1 - keep) / 2, (1 + keep) / 2])
    return np.std(x[(x >= lo) & (x <= hi)])


def noise():
    ec, ewh, ac, dwh = [], [], [], []
    for n in VAL:
        d = datasets.baseline('uav123', n)
        iou = metrics.frame_iou(d['pred'], d['gt'])
        ok = np.zeros(len(iou), bool)
        ok[1:] = iou[1:] >= metrics.IOU_OK
        g, p = to_cbox(d['gt'][ok]), to_cbox(d['pred'][ok])
        s = np.sqrt(g[:, 2] * g[:, 3])[:, None]
        ec.append(((p[:, :2] - g[:, :2]) / s).ravel())
        ewh.append(((p[:, 2:] - g[:, 2:]) / s).ravel())
        g, H = to_cbox(d['gt']), datasets.homographies('uav123', n)
        for t in range(2, len(g)):
            if np.isnan(g[t - 2:t + 1, 0]).any():
                continue
            s = np.sqrt(g[t, 2] * g[t, 3])
            J = jacobian(H[t], g[t - 1, :2])
            v_now = g[t, :2] - warp_point(H[t], g[t - 1, :2])
            v_before = g[t - 1, :2] - warp_point(H[t - 1], g[t - 2, :2])
            ac.append((v_now - J @ v_before) / s)
            dwh.append((g[t, 2:] - np.sqrt(abs(np.linalg.det(J))) * g[t - 1, 2:]) / s)
    return dict(rc=robust_std(np.concatenate(ec)), rwh=robust_std(np.concatenate(ewh)),
                qc=trimmed_std(np.concatenate(ac)), qwh=trimmed_std(np.concatenate(dwh)))


def correct(d):
    """Per frame after the first: ORTrack's box has IoU >= 0.5 with a visible target (a hidden target counts as wrong)."""
    return np.nan_to_num(metrics.frame_iou(d['pred'], d['gt'])[1:], nan=0) >= metrics.IOU_OK


def score():
    ds = [datasets.baseline('uav123', n) for n in VAL]
    y = np.concatenate([correct(d) for d in ds])
    xs, ys = isotonic(np.concatenate([d['hann_peak'][1:] for d in ds]), y)
    return dict(x=xs.tolist(), y=ys.tolist())


def head_data():
    from reacq import ortrack, presence_head
    tracker, captured, torch = ortrack.setup(with_output=True)
    head = presence_head.Head.load(torch, os.path.join(paths.CHECKPOINTS, 'presence_head.pt'))
    os.makedirs(HEAD_P, exist_ok=True)
    for n in VAL:
        path = os.path.join(HEAD_P, n + '.npz')
        if os.path.exists(path):
            continue
        d = datasets.baseline('uav123', n)
        p, pred = np.full(len(d['gt']), np.nan), np.zeros((len(d['gt']), 4))
        pred[0] = d['gt'][0]
        tracker.initialize(datasets.frame_getter('uav123', n, 0)(), {'init_bbox': d['gt'][0].tolist()})
        with torch.no_grad():
            for t in range(1, len(p)):
                pred[t] = tracker.track(datasets.frame_getter('uav123', n, t)())['target_bbox']
                p[t] = float(head.prob(presence_head.features(tracker, captured, torch)[None])[0])
        dev = float(np.abs(pred - d['pred']).max())  # must reproduce the baseline run
        np.savez_compressed(path, p=p, pred=pred, gt=d['gt'], dev=dev)
        print(f'{n}: {len(p)} frames, largest difference from the baseline run {dev:.3f} px', flush=True)


def head():
    ys, ps = [], []
    for n in VAL:
        h = np.load(os.path.join(HEAD_P, n + '.npz'))
        assert float(h['dev']) < 0.01, n
        ys.append(correct(h))  # labels from this run's boxes
        ps.append(h['p'][1:])
    xs, yv = isotonic(np.concatenate(ps), np.concatenate(ys))
    return dict(x=xs.tolist(), y=yv.tolist())


def compare(new, old):
    for k, v in new.items():
        a, b = np.asarray(v, float), np.asarray(old[k], float)
        print(f'  {k}: {"equal" if a.shape == b.shape and np.allclose(a, b, rtol=1e-9, atol=1e-12) else "DIFFERENT"}'
              + (f' ({float(a):.6g})' if a.ndim == 0 else f' ({len(a)} values)'))


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in ('noise', 'score', 'head-data', 'head'):
        sys.exit(__doc__)
    what, write = sys.argv[1], '--write' in sys.argv
    if what == 'head-data':
        head_data()
        sys.exit()
    files = {'noise': 'filter.json', 'score': 'score_calibration.json', 'head': 'head_calibration.json'}
    path = os.path.join(paths.CONFIGS, files[what])
    new, old = {'noise': noise, 'score': score, 'head': head}[what](), json.load(open(path))
    print(f'{what} against configs/{files[what]}:')
    compare(new, old)
    if write:
        json.dump(dict(old, **new), open(path, 'w'), indent=1)
