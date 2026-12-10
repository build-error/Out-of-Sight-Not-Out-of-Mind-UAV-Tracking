"""Camera-motion homographies for every sequence of a dataset (used only to keep the synthetic bars on the ground).

RANSAC's random state runs on across a whole frame folder, so a UAV123 folder is processed once from its first frame
and then cut into its sequences (UAV123 pieces and UAV20L videos share the folders). Writes
data/homographies/<dataset>/<sequence>.npz with H (N, 3, 3), H[k] mapping frame k-1 to frame k, H[0] = identity.

  python tools/compute_homographies.py uav123 uav20l uavdt dtb70 visdrone2018      (CPU, parallel)
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reacq import datasets, homography, paths  # noqa: E402


def folder_frames(ds, f):
    root = {'uav123': os.path.join(paths.UAV123, 'data_seq', 'UAV123', f), 'uav20l': os.path.join(paths.UAV123, 'data_seq', 'UAV123', f),
            'uavdt': os.path.join(paths.UAVDT, 'sequences', f), 'dtb70': os.path.join(paths.DTB70, f, 'img'),
            'visdrone2018': os.path.join(paths.VISDRONE2018, 'sequences', f)}[ds]
    return sorted(glob.glob(os.path.join(root, '*.jpg')))


def one(job):
    ds, f, pieces = job  # pieces: [(sequence, first frame (1-based), last frame or None)]
    H, inliers, raw, warped = homography.folder(folder_frames(ds, f))
    for name, start, end in pieces:
        h = H[start - 1:end].copy()
        h[0] = np.eye(3)  # the sequence starts here
        out = os.path.join(paths.HOMOGRAPHIES, ds, name + '.npz')
        np.savez_compressed(out, H=h)
    ok = ~np.isnan(warped[1:])
    return f, float((warped[1:][ok] < raw[1:][ok]).mean())


if __name__ == '__main__':
    if len(sys.argv) < 2 or not set(sys.argv[1:]) <= set(('uav123', 'uav20l', 'uavdt', 'dtb70', 'visdrone2018')):
        sys.exit(__doc__)
    for ds in sys.argv[1:]:
        os.makedirs(os.path.join(paths.HOMOGRAPHIES, ds), exist_ok=True)
        if ds == 'uav123':
            jobs = {}
            for n, s in datasets.uav123_table().items():
                jobs.setdefault(s['folder'], []).append((n, s['start'], s['end']))
            jobs = [(ds, f, p) for f, p in sorted(jobs.items())]
        else:
            jobs = [(ds, n, [(n, 1, None)]) for n in datasets.all_sequences(ds)]
        with Pool(10) as pool:
            for i, (f, better) in enumerate(pool.imap_unordered(one, jobs), 1):
                print(f'{ds} {i}/{len(jobs)} {f}: alignment lowers the grey-level difference on {better:.1%} of frame pairs', flush=True)
