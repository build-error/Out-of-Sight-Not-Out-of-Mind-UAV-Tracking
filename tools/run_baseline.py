"""Plain ORTrack on every full sequence of a dataset: the baseline, and the input every other step starts from.

One results/baseline/<dataset>/<sequence>.npz per sequence with, per frame: pred (ORTrack's box), gt (NaN when the
target is hidden), raw_peak and hann_peak (score-map peak before and after ORTrack's Hann window). Frame 0 is the
initialisation from the ground truth (pred = gt, scores NaN). Sequences already saved are skipped.

  python tools/run_baseline.py uav123 uav20l uavdt dtb70 visdrone2018      (GPU)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reacq import datasets, metrics, ortrack, paths  # noqa: E402


def run(tracker, captured, ds, name):
    gt = datasets.annotations(ds, name)
    n = len(gt)
    pred = np.zeros((n, 4))
    raw_peak, hann_peak = np.full(n, np.nan), np.full(n, np.nan)
    tracker.frame_id = 0
    tracker.initialize(datasets.read_rgb(datasets.frame_path(ds, name, 0)), {'init_bbox': gt[0].tolist()})
    pred[0] = gt[0]
    for i in range(1, n):
        pred[i] = tracker.track(datasets.read_rgb(datasets.frame_path(ds, name, i)))['target_bbox']
        raw_peak[i] = captured['score'].flatten().max().item()
        hann_peak[i] = ortrack.hann_score(tracker, captured)
    return dict(pred=pred, gt=gt, raw_peak=raw_peak, hann_peak=hann_peak)


if __name__ == '__main__':
    if len(sys.argv) < 2 or not set(sys.argv[1:]) <= set(('uav123', 'uav20l', 'uavdt', 'dtb70', 'visdrone2018')):
        sys.exit(__doc__)
    tracker, captured, torch = ortrack.setup()
    for ds in sys.argv[1:]:
        out_dir = os.path.join(paths.BASELINE, ds)
        os.makedirs(out_dir, exist_ok=True)
        for name in datasets.all_sequences(ds):
            out = os.path.join(out_dir, name + '.npz')
            if not os.path.exists(out):
                with torch.no_grad():
                    np.savez_compressed(out, **run(tracker, captured, ds, name))
                print(f'{ds} {name}', flush=True)
        auc = [metrics.success_auc(d['pred'], d['gt'])
               for d in (np.load(os.path.join(out_dir, f)) for f in sorted(os.listdir(out_dir)))]
        print(f'{ds}: {len(auc)} sequences, mean Success AUC {100 * np.mean(auc):.1f}', flush=True)
