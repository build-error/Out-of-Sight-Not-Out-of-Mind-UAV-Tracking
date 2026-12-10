"""Frozen ORTrack, driven from outside.

ORTrack's code and weights are used unchanged. Two things are read from each forward pass through a hook (the score
map, and the whole output for the presence head), and two things are set before each search: the crop centre and
size (`tracker.state`) and the crop side in target sizes (`params.search_factor`, side = factor * sqrt(w h)).
ORTrack's only memory is its template (frame 0) and its last box, so this is all the control the method needs.
"""
import os
import sys
import types

from . import paths

CHECKPOINT = os.environ.get('ORTRACK_CHECKPOINT', os.path.join(
    paths.ORTRACK, 'output', 'checkpoints', 'train', 'ortrack', 'deit_tiny_patch16_224', 'ORTrack_ep0300.pth.tar'))


def _import_ortrack():
    """Put ORTrack on the path. ORTrack reads its project folder from lib/test/evaluation/local.py, which a fresh
    clone does not have; stand-in modules give it the clone's folder, so no file in the clone needs editing."""
    if not os.path.isdir(os.path.join(paths.ORTRACK, 'lib')):
        sys.exit(f'ORTrack not found at {paths.ORTRACK}: clone it there or set ORTRACK_ROOT (see the README)')
    if paths.ORTRACK not in sys.path:
        sys.path.insert(0, paths.ORTRACK)
    from lib.test.evaluation.environment import EnvSettings
    local = types.ModuleType('lib.test.evaluation.local')

    def local_env_settings():
        s = EnvSettings()
        s.prj_dir, s.save_dir = paths.ORTRACK, os.path.join(paths.ORTRACK, 'output')
        return s
    local.local_env_settings = local_env_settings
    sys.modules['lib.test.evaluation.local'] = local
    try:  # the checkpoint pickles a settings object from lib/train/admin/local.py, which a fresh clone also lacks
        import lib.train.admin.local  # noqa: F401
    except ImportError:
        train_local = types.ModuleType('lib.train.admin.local')
        train_local.EnvironmentSettings = type('EnvironmentSettings', (), {})
        sys.modules['lib.train.admin.local'] = train_local


def setup(with_output=False):
    """ORTrack (DeiT-tiny, the authors' 300-epoch checkpoint) on the GPU, and a dict `captured` that every forward pass
    fills: captured['score'] = the raw 16x16 score map, and with with_output also captured['out'] = the full output
    (the presence head reads its tokens). Returns (tracker, captured, torch)."""
    _import_ortrack()
    if not os.path.isfile(CHECKPOINT):
        sys.exit(f'ORTrack checkpoint not found at {CHECKPOINT}: download it or set ORTRACK_CHECKPOINT (see the README)')
    import torch
    from lib.test.parameter.ortrack import parameters
    from lib.test.tracker.ortrack import ORTrack
    torch.manual_seed(0)
    params = parameters('deit_tiny_patch16_224')
    params.checkpoint, params.debug = CHECKPOINT, 0
    tracker = ORTrack(params, 'uav123')  # the dataset name is not used by ORTrack's test-time tracker
    captured = {}
    forward = tracker.network.forward

    def hooked(*a, **kw):
        o = forward(*a, **kw)
        captured['score'] = o['score_map']
        if with_output:
            captured['out'] = o
        return o
    tracker.network.forward = hooked
    return tracker, captured, torch


def hann_score(tracker, captured):
    """ORTrack's confidence for the search that just ran: the peak of the score map after its Hann window, the same
    map ORTrack picks its box from."""
    return (tracker.output_window.flatten() * captured['score'].flatten()).max().item()


def look(tracker, captured, img, box, factor):
    """One ORTrack search on a square crop centred on `box` (x, y, w, h) with side factor * sqrt(w h).
    Returns ORTrack's box and its Hann score. ORTrack's default factor, 4, is restored afterwards."""
    tracker.state, tracker.params.search_factor = list(box), factor
    z = list(tracker.track(img)['target_bbox'])
    tracker.params.search_factor = 4.0
    return z, hann_score(tracker, captured)
