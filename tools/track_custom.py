"""Run plain ORTrack and our method on your own data: one sequence, or a whole dataset of sequences.

One sequence (a folder of frames):
  python tools/track_custom.py --frames path/to/frames --init 100,120,40,30 --out runs/my_seq --video
  python tools/track_custom.py --frames path/to/frames --gt path/to/groundtruth.txt --out runs/my_seq --bar
A dataset (one sub-folder per sequence):
  python tools/track_custom.py --dataset path/to/my_dataset --out runs/my_dataset
  python tools/track_custom.py --dataset path/to/my_dataset --anno path/to/annotations --out runs/my_dataset --bar

Inputs
  --frames   a folder of .jpg or .png frames, read in sorted file-name order (for a video file, extract the frames
             first, for example: ffmpeg -i video.mp4 -qscale:v 2 frames/%06d.jpg)
  --init     the target's box x,y,w,h in pixels in the first frame (top-left corner, width, height)
  --gt       optional ground truth, one x,y,w,h line per frame (comma, tab or space separated). A row of NaN, or a
             box with zero width or height, marks a frame where the target is fully hidden. Without --init, the
             first row is the initial box.
  --dataset  a folder with one sub-folder per sequence. The frames of a sequence are in <seq>/ or <seq>/img/, and
             its ground truth is <seq>/groundtruth.txt or <seq>/groundtruth_rect.txt, or <anno>/<seq>.txt with
             --anno (the layouts of DTB70-style and UAV123- or VisDrone-style datasets). The first ground-truth row
             is the initial box.
Outputs in --out (in --out/<seq>/ for a dataset)
  <method>.txt     one x,y,w,h line per frame for ortrack, score_trust and learned_trust
  log.npz          the per-frame logs of the methods (see reacq/tracker.py) and the run time of each
  tracked.mp4      with --video: the frames with every method's box drawn (ORTrack red, score trust blue,
                   learned trust green, ground truth white)
With ground truth the script also prints Success AUC and, for every real full occlusion that ORTrack was tracking
before, the frames each method needs to recover (IoU >= 0.5 for 5 frames, a miss counts as 31).
With --bar (sequences of at least 600 frames) it also adds synthetic ground-fixed bars exactly as in the paper
(camera motion estimated from the frames, seed --seed plus the sequence's index), runs the three methods on each
bar event and prints the frames to recover.
For a dataset it ends with a summary over all sequences: mean Success AUC, mean frames to recover, the number
recovered, and learned trust minus ORTrack (ΔAUC, ΔR) with a 95% bootstrap interval over sequences, as in the paper.
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reacq import bars, homography, metrics, ortrack, tracker as T  # noqa: E402

COLOURS = {'ortrack': (0, 0, 255), 'score_trust': (255, 128, 0), 'learned_trust': (0, 200, 0)}  # BGR


def read_boxes(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if line:
            rows.append([float(v) for v in line.replace(',', ' ').replace('\t', ' ').split()[:4]])
    gt = np.array(rows, float)
    gt[(gt[:, 2] <= 0) | (gt[:, 3] <= 0)] = np.nan
    return gt


def frame_paths(folder):
    return sorted(glob.glob(os.path.join(folder, '*.jpg')) + glob.glob(os.path.join(folder, '*.png')))


def getter(path):
    return lambda: cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def recovery(boxes, gt, reappear):
    """Frames to recover per method for one event (MISS if not recovered), reappear is the index in `boxes`."""
    out = {}
    for m, b in boxes.items():
        x = metrics.frames_to_recovery(metrics.frame_iou(b, gt), reappear)
        out[m] = metrics.MISS if x < 0 else x
    return out


def show(name, r):
    print(f'  {name}: ' + ', '.join(f"{m} {'missed' if x == metrics.MISS else x}" for m, x in r.items()))


def dataset_sequences(root, anno):
    """(name, frame paths, ground truth) for every sub-folder of `root` with frames and ground truth."""
    seqs = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        paths = frame_paths(d) or frame_paths(os.path.join(d, 'img'))
        cands = [os.path.join(anno, name + '.txt')] if anno else \
            [os.path.join(d, 'groundtruth.txt'), os.path.join(d, 'groundtruth_rect.txt')]
        gt_file = next((c for c in cands if os.path.isfile(c)), None)
        if not paths or gt_file is None:
            print(f'skipping {name}: ' + ('no frames' if not paths else 'no ground truth'))
            continue
        seqs.append((name, paths, read_boxes(gt_file)))
    return seqs


def track(paths, gt, init, out, methods, ctx, bar, seed, video):
    """Run every method on one sequence. Returns {'auc': {m: AUC}, 'real': [{m: frames}], 'bar': [{m: frames}]}."""
    tr, captured, torch, trust = ctx
    os.makedirs(out, exist_ok=True)
    frames = [getter(p) for p in paths]
    res = {'auc': {}, 'real': [], 'bar': []}

    # full sequence, every method from the first frame's box
    boxes, logs = {}, {}
    for m in methods:
        t0 = time.perf_counter()
        tr.initialize(frames[0](), {'init_bbox': init})
        with torch.no_grad():
            pred, log = T.run(m, tr, captured, trust, frames[1:], init, lambda i, img: img)
        boxes[m] = np.vstack([np.array(init)[None], pred])
        logs[m + '_log'], logs[m + '_sec'] = log, time.perf_counter() - t0
        np.savetxt(os.path.join(out, m + '.txt'), boxes[m], fmt='%.2f', delimiter=',')
        print(f'{m}: {len(paths)} frames, {len(paths) / logs[m + "_sec"]:.1f} FPS', flush=True)
    np.savez_compressed(os.path.join(out, 'log.npz'), **logs)

    if gt is not None:
        res['auc'] = {m: 100 * metrics.success_auc(boxes[m], gt) for m in methods}
        print('Success AUC over the sequence:   ' + '   '.join(f'{m} {v:.1f}' for m, v in res['auc'].items()))
        ref = boxes.get('ortrack')
        evs = [e for e in metrics.events(gt, ref) if e['on_target']] if ref is not None else []
        for e in evs:
            res['real'].append(recovery(boxes, gt, e['reappear']))
            show(f"Real occlusion from frame {e['start']}, back at {e['reappear']}", res['real'][-1])

    if bar and gt is not None and len(paths) >= bars.T_MIN and 'ortrack' in boxes:
        print('Estimating camera motion for the bar ...', flush=True)
        H = homography.folder(paths)[0].astype(np.float64)
        H[0] = np.eye(3)
        G = bars.cumulative(H)
        shape = cv2.imread(paths[0]).shape[:2]
        found = []
        for v in range(bars.VERSIONS):
            shapes, lab = bars.build(gt, G, shape, seed=seed + 1000 * v, pred=boxes['ortrack'])
            found += [(v, shapes, e) for e in bars.events(lab, gt, boxes['ortrack'], shapes)]
        if not found:
            print('No bar passed the checks on this sequence (see reacq/bars.py: the target must move, stay fully '
                  'visible before the covering, and the bar must not cover more than a quarter of the frame).')
        for v, shapes, e in found:
            s, L = e['s'], e['reappear'] - e['s']
            w0, w1 = max(1, s - T.WARM), min(len(gt), s + L + metrics.CAP + metrics.HOLD)
            cache = {}

            def mask_fn(i, img, w0=w0, shapes=shapes):
                if i not in cache:
                    cache.clear()
                    cache[i] = bars.render(img, G, shapes, w0 + i)
                return cache[i]
            ev = {}
            for m in methods:
                cache.clear()
                tr.initialize(bars.render(frames[0](), G, shapes, 0), {'init_bbox': init})
                with torch.no_grad():
                    ev[m], _ = T.run(m, tr, captured, trust, frames[w0:w1], boxes['ortrack'][w0 - 1], mask_fn)
            g = gt[w0:w1].copy()
            g[s - w0:s - w0 + L] = np.nan
            res['bar'].append(recovery(ev, g, s + L - w0))
            show(f'Synthetic bar (version {v}): target hidden for {e["absent"]} frames from frame {s}', res['bar'][-1])

    if video:
        first = cv2.imread(paths[0])
        vw = cv2.VideoWriter(os.path.join(out, 'tracked.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30,
                             (first.shape[1], first.shape[0]))
        for t, p in enumerate(paths):
            img = cv2.imread(p)
            if gt is not None and np.isfinite(gt[t]).all():
                bx, by, bw, bh = gt[t].astype(int)
                cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (255, 255, 255), 1)
            for m, b in boxes.items():
                bx, by, bw, bh = b[t].astype(int)
                cv2.rectangle(img, (bx, by), (bx + bw, by + bh), COLOURS[m], 2)
            vw.write(img)
        vw.release()
        print(f"video: {os.path.join(out, 'tracked.mp4')}")
    return res


def summary(results, methods):
    """Dataset summary over all sequences. Differences are learned trust minus ORTrack, bootstrapped by sequence."""
    print(f'\nSummary over {len(results)} sequences')
    aucs = {m: [r['auc'][m] for r in results.values()] for m in methods}
    print('  Success AUC (mean):  ' + '   '.join(f'{m} {np.mean(v):.1f}' for m, v in aucs.items()))
    a, b = 'learned_trust', 'ortrack'
    if a in methods and b in methods:
        d, lo, hi = metrics.seq_boot(np.subtract(aucs[a], aucs[b]), list(results))
        print(f'  ΔAUC (learned trust - ORTrack) {d:+.2f} [{lo:+.2f}, {hi:+.2f}]')
    for kind, label in (('bar', 'Synthetic bar events'), ('real', 'Real full occlusions')):
        evs = [(name, e) for name, r in results.items() for e in r[kind]]
        if not evs:
            continue
        print(f'  {label} ({len(evs)}): frames to recover R (mean, a miss counts as {metrics.MISS}), recovered')
        for m in methods:
            r = np.array([e[m] for _, e in evs])
            print(f'    {m}: R {r.mean():.1f}, recovered {(r < metrics.MISS).sum()}/{len(r)}')
        if a in methods and b in methods:
            d, lo, hi = metrics.seq_boot([e[a] - e[b] for _, e in evs], [n for n, _ in evs])
            print(f'    ΔR (learned trust - ORTrack) {d:+.1f} [{lo:+.1f}, {hi:+.1f}]')


def main():
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('--frames', default='')
    a.add_argument('--dataset', default='')
    a.add_argument('--init', default='')
    a.add_argument('--gt', default='')
    a.add_argument('--anno', default='')
    a.add_argument('--out', required=True)
    a.add_argument('--methods', default=','.join(T.METHODS))
    a.add_argument('--video', action='store_true')
    a.add_argument('--bar', action='store_true')
    a.add_argument('--seed', type=int, default=0)
    x = a.parse_args()
    if bool(x.frames) == bool(x.dataset):
        sys.exit('give either --frames (one sequence) or --dataset (a folder of sequences)')
    methods = x.methods.split(',')
    if x.bar and 'ortrack' not in methods:
        sys.exit('--bar needs the ortrack run (its boxes decide whether an event is scored)')

    if x.frames:
        paths = frame_paths(x.frames)
        if not paths:
            sys.exit(f'no .jpg or .png frames in {x.frames}')
        gt = read_boxes(x.gt) if x.gt else None
        if gt is not None and len(gt) != len(paths):
            sys.exit(f'{len(gt)} ground-truth rows for {len(paths)} frames')
        if x.init:
            init = [float(v) for v in x.init.split(',')]
        elif gt is not None and np.isfinite(gt[0]).all():
            init = gt[0].tolist()
        else:
            sys.exit('give --init x,y,w,h, or a --gt whose first row is a visible box')
        if x.bar and (gt is None or len(paths) < bars.T_MIN):
            sys.exit(f'--bar needs --gt and at least {bars.T_MIN} frames')
        seqs = [('', paths, gt, init)]
    else:
        seqs = []
        for name, paths, gt in dataset_sequences(x.dataset, x.anno):
            if len(gt) != len(paths):
                print(f'skipping {name}: {len(gt)} ground-truth rows for {len(paths)} frames')
            elif not np.isfinite(gt[0]).all():
                print(f'skipping {name}: the first ground-truth row is not a visible box')
            else:
                seqs.append((name, paths, gt, gt[0].tolist()))
        if not seqs:
            sys.exit(f'no usable sequence in {x.dataset}')

    tr, captured, torch = ortrack.setup(with_output='learned_trust' in methods)
    trust = {'score_trust': T.Trust('score')}
    if 'learned_trust' in methods:
        trust['learned_trust'] = T.Trust('learned', tr, captured, torch)
    ctx = (tr, captured, torch, trust)

    results = {}
    for j, (name, paths, gt, init) in enumerate(seqs):
        if name:
            print(f'\n[{j + 1}/{len(seqs)}] {name}', flush=True)
        results[name] = track(paths, gt, init, os.path.join(x.out, name), methods, ctx, x.bar, x.seed + j, x.video)
    if x.dataset:
        summary(results, methods)


if __name__ == '__main__':
    main()
