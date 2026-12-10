"""Run plain ORTrack and our method (score trust, learned trust) on the events and full sequences of a set.

  events     every bar event and every real full occlusion, as a window from 30 frames before the target vanishes
             to 35 frames after it reappears -> results/events/<set>/<event id>.npz
  sequences  every full sequence from the first frame's ground-truth box, as the baseline
             -> results/sequences/<set>/<sequence>.npz (with the wall time per method, for FPS)

  python tools/run_eval.py events uav123_test [--methods ortrack,score_trust,learned_trust] [--only id1,id2]
  python tools/run_eval.py sequences uav123_test [--only name1,name2] [--out folder]

Resumable: methods already in a file are skipped. GPU, one job at a time. The shipped results were produced exactly
once per test set, after every setting was frozen. --out writes elsewhere (for checking against the shipped files).
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reacq import datasets, ortrack, paths, tracker as T  # noqa: E402


def setup(methods):
    learned = 'learned_trust' in methods
    tr, captured, torch = ortrack.setup(with_output=learned)
    trust = {'score_trust': T.Trust('score')}
    if learned:
        trust['learned_trust'] = T.Trust('learned', tr, captured, torch)
    return tr, captured, torch, trust


def load(path):
    return dict(np.load(path)) if os.path.exists(path) else {}


def events(eval_set, methods, only, out_dir):
    tr, captured, torch, trust = setup(methods)
    ds = datasets.dataset(eval_set)
    evs = T.events(eval_set)
    if only:
        evs = [e for e in evs if e['id'] in only]
    print(f"{eval_set}: {len(evs)} events ({sum(e['kind'] == 'real' for e in evs)} real)", flush=True)
    for j, e in enumerate(evs):
        path = os.path.join(out_dir, e['id'] + '.npz')
        res = load(path)
        todo = [m for m in methods if m not in res]
        if not todo:
            continue
        img0, gt, pred, w0, w1, frames, mask_fn = T.event_window(ds, e)
        tr.initialize(img0, {'init_bbox': gt[0].tolist()})  # template from frame 0, as in the baseline
        with torch.no_grad():
            for m in todo:
                res[m], res[m + '_log'] = T.run(m, tr, captured, trust, frames, pred[w0 - 1], mask_fn)
        g = gt[w0:w1].copy()
        if e['kind'] == 'bar':
            g[e['s'] - w0:e['s'] - w0 + e['L']] = np.nan  # hidden by the bar: no box to score
        res.update(gt=g, reappear=e['s'] + e['L'] - w0, w0=w0, L=e['L'], kind=e['kind'], seq=e['seq'])
        np.savez_compressed(path, **res)
        print(f"{j + 1}/{len(evs)} {e['id']} L={e['L']} {','.join(todo)}", flush=True)


def sequences(eval_set, methods, only, out_dir):
    tr, captured, torch, trust = setup(methods)
    ds = datasets.dataset(eval_set)
    names = [n for n in datasets.sequences(eval_set) if not only or n in only]
    for j, n in enumerate(names):
        path = os.path.join(out_dir, n + '.npz')
        res = load(path)
        todo = [m for m in methods if m not in res]
        gt = datasets.baseline(ds, n)['gt']
        frames = [datasets.frame_getter(ds, n, t) for t in range(1, len(gt))]
        for m in todo:
            t0 = time.perf_counter()
            tr.initialize(datasets.frame_getter(ds, n, 0)(), {'init_bbox': gt[0].tolist()})
            with torch.no_grad():
                out, log = T.run(m, tr, captured, trust, frames, gt[0], lambda i, img: img)
            res[m], res[m + '_log'] = np.vstack([gt[:1], out]), log
            res[m + '_sec'] = time.perf_counter() - t0  # wall time including frame reading and initialisation
        if todo:
            np.savez_compressed(path, **res)
            print(f"{j + 1}/{len(names)} {n} {','.join(todo)}", flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('what', choices=('events', 'sequences'))
    a.add_argument('set', choices=sorted(datasets.SETS))
    a.add_argument('--methods', default=','.join(T.METHODS))
    a.add_argument('--only', default='')
    a.add_argument('--out', default='')
    x = a.parse_args()
    out = x.out or os.path.join(paths.RESULTS, x.what, x.set)
    os.makedirs(out, exist_ok=True)
    {'events': events, 'sequences': sequences}[x.what](x.set, x.methods.split(','), set(filter(None, x.only.split(','))), out)
