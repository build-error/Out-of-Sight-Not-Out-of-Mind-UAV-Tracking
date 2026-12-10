"""Rebuild the validation / test split of UAV123 and UAV20L (data/split.json) and check it against the shipped file.

The split is 50/50 by parent video with a fixed seed, so every UAV123 piece of a video and its UAV20L full-length
version land in the same half and no scene is in both. It is stratified: videos with and without real full occlusions
are shuffled and alternated separately, so both halves get about the same number of occluded videos. The split was
fixed before any result was computed. Needs the baseline runs in results/baseline/ (for the ground truth).

  python tools/make_split.py          prints the halves and checks them against data/split.json
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reacq import paths  # noqa: E402

SEED = 0


def parent(ds, name):
    """Parent video: UAV123 pieces uav_bird1_2 -> bird1; UAV20L names are already the video."""
    return re.sub(r'_\d+$', '', name.replace('uav_', '')) if ds == 'uav123' else name


def build():
    rng = np.random.default_rng(SEED)
    groups = {}
    for ds in ('uav123', 'uav20l'):
        for f in sorted(os.listdir(os.path.join(paths.BASELINE, ds))):
            n = f[:-4]
            gt = np.load(os.path.join(paths.BASELINE, ds, f))['gt']
            g = groups.setdefault(parent(ds, n), dict(occluded=False, sequences=[]))
            g['sequences'].append(f'{ds}/{n}')
            g['occluded'] |= bool(np.isnan(gt[:, 0]).any())
    half = {}
    for occ in (True, False):
        names = sorted(k for k, g in groups.items() if g['occluded'] == occ)
        rng.shuffle(names)
        for i, k in enumerate(names):
            half[k] = 'val' if i % 2 == 0 else 'test'
    return {k: dict(half=half[k], **groups[k]) for k in sorted(groups)}


if __name__ == '__main__':
    videos = build()
    for h in ('val', 'test'):
        v = [k for k in videos if videos[k]['half'] == h]
        print(f'{h}: {len(v)} videos ({sum(videos[k]["occluded"] for k in v)} with real full occlusion), '
              f'{sum(len(videos[k]["sequences"]) for k in v)} sequences')
    shipped = json.load(open(os.path.join(paths.DATA, 'split.json')))['videos']
    print('equal to data/split.json:', videos == shipped)
