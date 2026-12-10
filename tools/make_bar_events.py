"""Generate the synthetic full-occlusion events of every evaluation set and check them against data/bar_events/.

The generator (reacq/bars.py) was frozen on the UAV123 validation half and then run once per set with its own seeds.
Within a set, sequence j (in sorted order, counting sequences too short to mask) and version v use seed
SEED[set] + 1000 v + j. Needs results/baseline/ and data/homographies/ (CPU).

  python tools/make_bar_events.py uav123_val uav123_test uav20l_test uavdt dtb70 visdrone2018
  python tools/make_bar_events.py --write ...      overwrite data/bar_events/<set>.json instead of comparing
"""
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reacq import bars, datasets, paths  # noqa: E402

SEED = dict(uav123_val=20000, uav123_test=20000, uav20l_test=58000, uavdt=40000, dtb70=70000, visdrone2018=59000)


def build(eval_set):
    ds, rows = datasets.dataset(eval_set), []
    for j, n in enumerate(datasets.sequences(eval_set)):
        d = datasets.baseline(ds, n)
        gt, pred = d['gt'], d['pred']
        if len(gt) < bars.T_MIN:
            continue  # j keeps counting, so the seeds of the masked sequences do not depend on this check
        shape = cv2.imread(datasets.frame_path(ds, n, 0)).shape[:2]
        G = bars.cumulative(datasets.homographies(ds, n))
        for v in range(bars.VERSIONS):
            shapes, lab = bars.build(gt, G, shape, seed=SEED[eval_set] + 1000 * v + j, pred=pred)
            rows += [dict(id=f'o{v}_{n}_{e["s"]}', seq=n, version=v, shapes=shapes, **e)
                     for e in bars.events(lab, gt, pred, shapes)]
    return rows


def same(a, b, tol=1e-6):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= tol * max(1.0, abs(a))
    return a == b


if __name__ == '__main__':
    if len(sys.argv) < 2 or not set(sys.argv[1:]) - {'--write'} <= set(datasets.SETS):
        sys.exit(__doc__)
    write = '--write' in sys.argv
    for s in [a for a in sys.argv[1:] if a != '--write']:
        rows = build(s)
        path = os.path.join(paths.DATA, 'bar_events', s + '.json')
        if write:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            json.dump(dict(set=s, events=rows), open(path, 'w'), indent=0)
            print(f'{s}: {len(rows)} bar events written')
        else:
            print(f'{s}: {len(rows)} bar events, equal to the shipped file: {same(rows, datasets.bar_events(s))}')
