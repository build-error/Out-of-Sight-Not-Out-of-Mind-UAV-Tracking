"""Evaluation sets, frame paths, and the files every run starts from.

An evaluation set is a dataset plus, for UAV123 and UAV20L, one half of the split:

  uav123_val     UAV123 validation half (66 sequences): every setting was fitted and every design chosen here
  uav123_test    UAV123 test half (57 sequences)
  uav20l_test    UAV20L full-length videos of the test half (10)
  uavdt          UAVDT (50)
  dtb70          DTB70 (70)
  visdrone2018   VisDrone2018-SOT test-dev (35)

The split (data/split.json) is 50/50 by parent video, so every UAV123 piece of a video and its UAV20L version are in
the same half and no scene appears in both. Boxes are (x, y, w, h) in pixels; ground-truth rows are NaN on frames
where the target is fully hidden or out of view.
"""
import json
import os

import cv2
import numpy as np

from . import paths

SETS = {'uav123_val': ('uav123', 'val'), 'uav123_test': ('uav123', 'test'), 'uav20l_test': ('uav20l', 'test'),
        'uavdt': ('uavdt', None), 'dtb70': ('dtb70', None), 'visdrone2018': ('visdrone2018', None)}
TEST_SETS = ('uav123_test', 'uav20l_test', 'uavdt', 'dtb70', 'visdrone2018')
NAMES = {'uav123_test': 'UAV123 test half', 'uav20l_test': 'UAV20L test half', 'uavdt': 'UAVDT', 'dtb70': 'DTB70',
         'visdrone2018': 'VisDrone2018 test-dev', 'uav123_val': 'UAV123 validation half'}


def split():
    return json.load(open(os.path.join(paths.DATA, 'split.json')))


def dataset(eval_set):
    return SETS[eval_set][0]


def sequences(eval_set):
    """Sequence names of an evaluation set, sorted."""
    ds, half = SETS[eval_set]
    if half is not None:  # UAV123 and UAV20L: one half of the split
        return sorted(s.split('/')[1] for v in split()['videos'].values() if v['half'] == half
                      for s in v['sequences'] if s.startswith(ds + '/'))
    return sorted(f[:-4] for f in os.listdir(os.path.join(paths.BASELINE, ds)))


def parent_video(name):
    """The parent video of a UAV123 or UAV20L sequence (sequences of one video share a scene)."""
    for video, v in split()['videos'].items():
        if any(s.split('/')[1] == name for s in v['sequences']):
            return video
    return name


_UAV123 = None


def uav123_table():
    """UAV123 sequences as ORTrack's loader defines them: frame folder, first and last frame, annotation file."""
    global _UAV123
    if _UAV123 is None:
        _UAV123 = json.load(open(os.path.join(paths.DATA, 'uav123_sequences.json')))
    return _UAV123


def all_sequences(ds):
    """Every sequence of a dataset on disk (the baseline runs over all of them)."""
    if ds == 'uav123':
        return sorted(uav123_table())
    if ds == 'uav20l':
        return sorted(f[:-4] for f in os.listdir(os.path.join(paths.UAV123, 'anno', 'UAV20L')))
    root = {'uavdt': os.path.join(paths.UAVDT, 'sequences'), 'dtb70': paths.DTB70,
            'visdrone2018': os.path.join(paths.VISDRONE2018, 'sequences')}[ds]
    return sorted(os.listdir(root))


def annotations(ds, name):
    """Ground-truth boxes (N, 4), NaN rows where the target is fully hidden or out of view."""
    f = {'uav123': lambda: os.path.join(paths.UAV123, 'anno', 'UAV123', uav123_table()[name]['anno']),
         'uav20l': lambda: os.path.join(paths.UAV123, 'anno', 'UAV20L', name + '.txt'),
         'uavdt': lambda: os.path.join(paths.UAVDT, 'anno', name + '_gt.txt'),
         'dtb70': lambda: os.path.join(paths.DTB70, name, 'groundtruth_rect.txt'),
         'visdrone2018': lambda: os.path.join(paths.VISDRONE2018, 'annotations', name + '.txt')}[ds]()
    gt = np.loadtxt(f, delimiter=',', dtype=np.float64, ndmin=2)
    if ds == 'dtb70':  # DTB70 marks a hidden target with an all-zero box; stored as NaN, UAV123's convention
        gt[(gt[:, 2] <= 0) | (gt[:, 3] <= 0)] = np.nan
    return gt


def frame_path(ds, name, t):
    """Path of frame t (0 = first frame of the sequence) on disk."""
    if ds == 'uav123':  # UAV123 sequences are pieces of longer frame folders
        s = uav123_table()[name]
        return os.path.join(paths.UAV123, 'data_seq', 'UAV123', s['folder'], f"{s['start'] + t:06d}.jpg")
    if ds == 'uav20l':  # full-length videos in the same frame folders
        return os.path.join(paths.UAV123, 'data_seq', 'UAV123', name, f'{1 + t:06d}.jpg')
    if ds == 'uavdt':
        return os.path.join(paths.UAVDT, 'sequences', name, f'img{1 + t:06d}.jpg')
    if ds == 'dtb70':
        return os.path.join(paths.DTB70, name, 'img', f'{1 + t:05d}.jpg')
    if ds == 'visdrone2018':
        return os.path.join(paths.VISDRONE2018, 'sequences', name, f'img{1 + t:07d}.jpg')
    raise ValueError(ds)


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def frame_getter(ds, name, t):
    """A function that loads frame t when called (frames are read lazily, one at a time)."""
    return lambda: read_rgb(frame_path(ds, name, t))


def baseline(ds, name):
    """Plain ORTrack on the full sequence (tools/run_baseline.py): pred, gt, hann_peak, raw_peak per frame.
    Frame 0 is the initialisation (pred = gt, scores NaN)."""
    return np.load(os.path.join(paths.BASELINE, ds, name + '.npz'))


def homographies(ds, name):
    """H[k] maps pixel coordinates of frame k-1 to frame k (H[0] = identity)."""
    return np.load(os.path.join(paths.HOMOGRAPHIES, ds, name + '.npz'))['H'].astype(np.float64)


def bar_events(eval_set):
    """The frozen synthetic full-occlusion events of a set (tools/make_bar_events.py)."""
    return json.load(open(os.path.join(paths.DATA, 'bar_events', eval_set + '.json')))['events']
