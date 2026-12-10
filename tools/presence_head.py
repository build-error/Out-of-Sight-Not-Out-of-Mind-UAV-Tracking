"""Build the presence head's training data and train it. Only training data is used: never a test set.

Crops (ORTrack frozen, template from a frame near the search frame, crop centre jittered by 0.25 target sizes, size
x0.8 to x1.25, crop side 4 to 8 target sizes, as the loop's crops):
  near     crop on the visible target                                   label: ORTrack's box has IoU >= 0.5
  masked   the same crop with the target covered by real background      0
  away     a crop beside the target, the target outside it               label: IoU >= 0.5 (mostly 0)
  absent   a frame the dataset labels fully occluded or out of view,     0
           crop at the last visible box (where the loop searches)
Training sets: VisDrone2019-SOT train (parts 1 and 2) and the LaSOT training split (the classes on disk), 20,000
search frames each, sampled as ORTrack's own training sampler does (equal share per dataset, template within 200
frames of the search frame). Absent frames are a quarter of the search frames where a video has any.
Validation (choosing the epoch only): crops from VisDrone2019-SOT val with the near / masked / away recipe, every
third frame, template from frame 0.

  python tools/presence_head.py data-val                (GPU)  -> work/presence_head/val.npz
  python tools/presence_head.py data visdrone|lasot     (GPU)  -> work/presence_head/<dataset>.npz
  python tools/presence_head.py train                   (CPU)  -> work/presence_head/presence_head.pt
Training: 40 epochs, AdamW (lr 1e-3, weight decay 1e-4), batch 256, positives weighted by the class ratio; the epoch
with the best validation ROC AUC is kept. The shipped checkpoints/presence_head.pt is this model.
"""
import glob
import os
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reacq import background, metrics, ortrack, paths, presence_head as ph  # noqa: E402

WORK = os.path.join(paths.REPO, 'work', 'presence_head')
N_FRAMES, GAP, P_ABS = 20000, 200, 0.25
SPECS = os.path.join(paths.ORTRACK, 'lib', 'train', 'data_specs')


class Video:
    """gt (N, 4), absent (N,) bool, read(k) -> RGB frame k."""

    def __init__(self, gt, absent, read):
        self.gt, self.absent, self.read = gt, absent, read
        self.vis = ~absent & (gt[:, 2] >= 2) & (gt[:, 3] >= 2)


def rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def visdrone():
    for base in paths.VISDRONE_TRAIN:
        for n in sorted(os.listdir(f'{base}/sequences')):
            gt = np.loadtxt(f'{base}/annotations/{n}.txt', delimiter=',', ndmin=2)
            fr = sorted(glob.glob(f'{base}/sequences/{n}/*.jpg'))
            yield n, Video(gt, np.zeros(len(gt), bool), lambda k, fr=fr: rgb(fr[k]))


def lasot():
    """LaSOT training split (ORTrack's list), read straight from the per-class zip files."""
    zips = {}
    for n in (s.strip() for s in open(f'{SPECS}/lasot_train_split.txt') if s.strip()):
        c = n.rsplit('-', 1)[0]
        if not os.path.exists(f'{paths.LASOT}/{c}.zip'):
            continue
        z = zips.setdefault(c, zipfile.ZipFile(f'{paths.LASOT}/{c}.zip'))
        gt = np.loadtxt(z.open(f'{n}/groundtruth.txt'), delimiter=',', ndmin=2)
        lab = lambda f: np.array(z.read(f'{n}/{f}').decode().strip().split(','), int).astype(bool)  # noqa: E731
        yield n, Video(gt, lab('full_occlusion.txt') | lab('out_of_view.txt'),
                       lambda k, z=z, n=n: cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read(f'{n}/img/{k + 1:08d}.jpg'), np.uint8),
                                                                     cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))


def crop_in_image(cx, cy, side, Ww, Hh):
    return side / 2 <= cx <= Ww - side / 2 and side / 2 <= cy <= Hh - side / 2


def jitter(b, rng):
    size = np.sqrt(b[2] * b[3])
    cx, cy = np.array([b[0] + b[2] / 2, b[1] + b[3] / 2]) + rng.normal(0, 0.25 * size, 2)
    sc = np.exp(rng.uniform(np.log(0.8), np.log(1.25)))
    w, h = b[2] * sc, b[3] * sc
    return [cx - w / 2, cy - h / 2, w, h], rng.uniform(4, 8)


def masked_and_away(img, gt, k, box, f, b, rng):
    """The masked twin of a near crop and, if it fits in the image, an away crop of the same size."""
    eye = np.tile(np.eye(3), (len(gt), 1, 1))
    patch, origin, _ = background.make(img, gt, eye, k, 1, seed=int(rng.integers(1 << 31)))
    todo = [('masked', background.apply(img, patch, origin, np.eye(3))[0], box, f, None)]
    Hh, Ww = img.shape[:2]
    side, size = f * np.sqrt(box[2] * box[3]), np.sqrt(b[2] * b[3])
    ang = rng.uniform(0, 2 * np.pi)
    d = side / 2 + np.hypot(b[2], b[3]) / 2 + size * rng.uniform(0.5, 3)  # target fully outside the crop
    ax, ay = b[0] + b[2] / 2 + d * np.cos(ang), b[1] + b[3] / 2 + d * np.sin(ang)
    if crop_in_image(ax, ay, side, Ww, Hh):
        todo.append(('away', img, [ax - box[2] / 2, ay - box[3] / 2, box[2], box[3]], f, b))
    return todo


def label_crops(tracker, captured, torch, todo, X, y, kind):
    for kd, im, bx, fac, truth in todo:
        with torch.no_grad():
            z, _ = ortrack.look(tracker, captured, im, bx, fac)
        X.append(ph.features(tracker, captured, torch))
        y.append(int(truth is not None and float(metrics.iou(np.array([z]), np.array([truth]))[0]) >= 0.5))
        kind.append(kd)


def data(name):
    tracker, captured, torch = ortrack.setup(with_output=True)
    vids = [v for _, v in {'visdrone': visdrone, 'lasot': lasot}[name]() if v.vis.sum() >= 2]
    rng = np.random.default_rng({'visdrone': 560, 'lasot': 561}[name])
    X, y, kind = [], [], []
    for it in range(N_FRAMES):
        v = vids[int(rng.integers(len(vids)))]
        absent = v.absent.any() and rng.random() < P_ABS
        k = int(rng.choice(np.flatnonzero(v.absent if absent else v.vis)))
        tpool = np.flatnonzero(v.vis & (np.abs(np.arange(len(v.gt)) - k) <= GAP) & (np.arange(len(v.gt)) != k))
        if not len(tpool):
            continue
        t = int(rng.choice(tpool))
        tracker.initialize(v.read(t), {'init_bbox': v.gt[t].tolist()})
        img = v.read(k)
        if absent:  # crop at the last visible box before k (else the next one)
            before = np.flatnonzero(v.vis[:k])
            ref = v.gt[before[-1]] if len(before) else v.gt[k + np.flatnonzero(v.vis[k:])[0]]
            box, f = jitter(ref, rng)
            todo = [('absent', img, box, f, None)]
        else:
            b = v.gt[k]
            box, f = jitter(b, rng)
            todo = [('near', img, box, f, b)] + masked_and_away(img, v.gt, k, box, f, b, rng)
        label_crops(tracker, captured, torch, todo, X, y, kind)
        if (it + 1) % 1000 == 0:
            print(f'{name} {it + 1}/{N_FRAMES} frames: {len(y)} crops, {np.mean(y):.2f} positive', flush=True)
    np.savez_compressed(os.path.join(WORK, f'{name}.npz'), X=np.array(X), y=np.array(y), kind=np.array(kind))


def data_val():
    tracker, captured, torch = ortrack.setup(with_output=True)
    rng = np.random.default_rng(1)
    X, y, kind = [], [], []
    for n in sorted(os.listdir(os.path.join(paths.VISDRONE_VAL, 'sequences'))):
        gt = np.loadtxt(os.path.join(paths.VISDRONE_VAL, 'annotations', n + '.txt'), delimiter=',', ndmin=2)
        frames = sorted(glob.glob(os.path.join(paths.VISDRONE_VAL, 'sequences', n, '*.jpg')))
        tracker.initialize(rgb(frames[0]), {'init_bbox': gt[0].tolist()})
        for k in range(1, len(gt), 3):
            b = gt[k]
            if b[2] < 2 or b[3] < 2:
                continue
            img = rgb(frames[k])
            size = np.sqrt(b[2] * b[3])
            cx, cy = np.array([b[0] + b[2] / 2, b[1] + b[3] / 2]) + rng.normal(0, 0.25 * size, 2)
            sc = np.exp(rng.uniform(np.log(0.8), np.log(1.25)))
            w, h = b[2] * sc, b[3] * sc
            f = rng.uniform(4, 8)
            box = [cx - w / 2, cy - h / 2, w, h]
            todo = [('near', img, box, f, b)] + masked_and_away(img, gt, k, box, f, b, rng)
            label_crops(tracker, captured, torch, todo, X, y, kind)
        print(f'val {n}: {len(y)} crops so far, {np.mean(y):.2f} positive', flush=True)
    np.savez_compressed(os.path.join(WORK, 'val.npz'), X=np.array(X), y=np.array(y), kind=np.array(kind))


def train():
    import torch
    torch.manual_seed(0)
    tr = [np.load(os.path.join(WORK, f'{n}.npz')) for n in ('visdrone', 'lasot')]
    va = np.load(os.path.join(WORK, 'val.npz'))
    X = torch.tensor(np.concatenate([d['X'] for d in tr]))
    y = torch.tensor(np.concatenate([d['y'] for d in tr]), dtype=torch.float32)
    h = ph.Head(torch, X.mean(0), X.std(0).clamp_min(1e-6))
    opt = torch.optim.AdamW(h.net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=(1 - y.mean()) / y.mean())
    Z = (X - h.mean) / h.std
    best, state, hist = -1, None, []
    for ep in range(40):
        h.net.train()
        for b in torch.randperm(len(y)).split(256):
            opt.zero_grad()
            lossf(h.net(Z[b]).squeeze(-1), y[b]).backward()
            opt.step()
        a = ph.auc(h.prob(va['X']), va['y'])
        hist.append(a)
        if a > best:
            best, state = a, {k: v.clone() for k, v in h.net.state_dict().items()}
    h.net.load_state_dict(state)
    h.save(os.path.join(WORK, 'presence_head.pt'))
    print(f'{len(y)} training crops ({100 * float(y.mean()):.0f}% positive); best epoch {int(np.argmax(hist)) + 1}/40; '
          f"validation AUC {best:.3f} (ORTrack's score alone {ph.auc(va['X'][:, ph.HANN_COLUMN], va['y']):.3f})")


if __name__ == '__main__':
    if sys.argv[1:] not in (['data-val'], ['data', 'visdrone'], ['data', 'lasot'], ['train']):
        sys.exit(__doc__)
    os.makedirs(WORK, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == 'data':
        data(sys.argv[2])
    elif cmd == 'data-val':
        data_val()
    else:
        train()
