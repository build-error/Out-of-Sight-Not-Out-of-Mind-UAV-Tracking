"""Every number in the paper's results, recomputed from the saved runs in results/ (CPU, no tracking).

  python tools/make_tables.py            Table II (H1 per test set), Table III (H2), and the numbers quoted in the text
  python tools/make_tables.py --val      also the 'Ours' rows of Table I (UAV123 validation half)

Measures:
  R           frames from reappearance until the box has IoU >= 0.5 for 5 frames in a row, the run starting within
              30 frames; an event not recovered counts as 31 (the miss value)
  AUC         Success AUC over every frame of a sequence, on the sequences without full occlusion (see clean_names)
  intervals   95% percentile bootstrap of the paired mean difference, resampling whole sequences (10,000 draws)
  H1          recovery: the whole interval of delta R is below 0; accuracy: the whole interval of delta AUC is above -1
  H2          the Kalman region {c : (c - mu)' P^-1 (c - mu) <= q_k} at the logged prior; coverage = share of frames
              whose true centre is inside, area = pi q_k sqrt(det P) over ORTrack's 4x crop, (4 sqrt(w h))^2
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reacq import datasets, metrics, paths, smoothness  # noqa: E402

M = ('ortrack', 'score_trust', 'learned_trust')
SHORT = {'ortrack': 'ORTrack', 'score_trust': 'score trust', 'learned_trust': 'learned trust'}


def seq_of(event_id):
    """Sequence of an event id: o<version>_<sequence>_<start> (bar) or r<sequence>_<start> (real)."""
    return (event_id[3:] if event_id[0] == 'o' else event_id[1:]).rsplit('_', 1)[0]


def collect(eval_set, A99, D99):
    ds = datasets.dataset(eval_set)
    r = {m: dict(auc={}, sec=[0.0, 0], rec={'bar': {}, 'real': {}}, sm={}, h2=dict(hidden=[], reappear=[])) for m in M}
    sdir = os.path.join(paths.RESULTS, 'sequences', eval_set)
    for f in sorted(os.listdir(sdir)):
        d, n = np.load(os.path.join(sdir, f)), f[:-4]
        g = datasets.baseline(ds, n)['gt']
        for m in M:
            r[m]['auc'][n] = metrics.success_auc(d[m], g)
            r[m]['sec'][0] += float(d[m + '_sec'])
            r[m]['sec'][1] += len(d[m])
    evs = {e['id']: e for e in datasets.bar_events(eval_set)}
    edir = os.path.join(paths.RESULTS, 'events', eval_set)
    for f in sorted(os.listdir(edir)):
        d, eid = np.load(os.path.join(edir, f)), f[:-4]
        kind, ra = str(d['kind']), int(d['reappear'])
        for m in M:
            x = metrics.frames_to_recovery(metrics.frame_iou(d[m], d['gt']), ra)
            r[m]['rec'][kind][eid] = metrics.MISS if x < 0 else x
        if kind == 'bar':  # the true box is known behind the bar
            e, n = evs[eid], len(d['ortrack'])
            w0 = int(d['w0'])
            g = datasets.baseline(ds, e['seq'])['gt'][w0:w0 + n]
            for m in M:
                r[m]['sm'][eid] = smoothness.score(d[m], g, slice(e['s'] - w0, e['reappear'] - w0), A99, D99)
        for m in ('learned_trust',):  # H2, from the logged prior of each frame (Table III reports learned trust)
            lg, box, gm = d[m + '_log'], d[m], d['gt']
            if ra >= len(box) or not np.isfinite(gm[ra]).all():
                continue
            r[m]['h2']['reappear'].append(region(lg, box, ra, gm[ra]))
            if kind == 'bar':
                r[m]['h2']['hidden'] += [region(lg, box, i, g[i]) for i in range(max(ra - int(d['L']), 1), ra) if np.isfinite(g[i]).all()]
    return r


def region(lg, box, i, g):
    """(inside the region, area over the 4x crop) for the prior logged at frame i and the true box g."""
    mu, (a, b, c), q = lg[i, 6:8], lg[i, 8:11], lg[i, 11]
    P = np.array([[a, b], [b, c]])
    dc = g[:2] + g[2:] / 2 - mu
    return bool(dc @ np.linalg.solve(P, dc) <= q), float(np.pi * q * np.sqrt(np.linalg.det(P)) / (16 * box[i, 2] * box[i, 3]))


def clean_names(eval_set, names):
    """Sequences without full occlusion. On the test sets: the sequence's ground truth has no hidden frame. On the
    validation half (Table I, fixed during development): its whole parent video has none (44 of 66 sequences)."""
    if eval_set == 'uav123_val':
        ok = {s.split('/')[1] for v in datasets.split()['videos'].values() if not v['occluded'] for s in v['sequences']}
        return sorted(n for n in names if n in ok)
    ds = datasets.dataset(eval_set)
    return sorted(n for n in names if not np.isnan(datasets.baseline(ds, n)['gt']).any())


def compare(eval_set, a, b):
    """b against a: delta AUC (clean sequences), delta R (bar and real events), box jumps and centre error."""
    clean = clean_names(eval_set, a['auc'])
    out = dict(n_clean=len(clean), auc=metrics.seq_boot([100 * (b['auc'][n] - a['auc'][n]) for n in clean], clean),
               auc_a=100 * float(np.mean([a['auc'][n] for n in clean])), auc_b=100 * float(np.mean([b['auc'][n] for n in clean])),
               fps=b['sec'][1] / b['sec'][0])
    for kind in ('bar', 'real'):
        ev = sorted(a['rec'][kind])
        if ev:
            out['R_' + kind] = metrics.seq_boot([b['rec'][kind][e] - a['rec'][kind][e] for e in ev], [seq_of(e) for e in ev])
            out['R_' + kind + '_b'] = float(np.mean([b['rec'][kind][e] for e in ev]))
            out['recovered_' + kind] = [sum(b['rec'][kind][e] < metrics.MISS for e in ev), len(ev)]
    ids = sorted(a['sm'])
    for k in ('jump', 'centre_error'):
        out[k] = metrics.seq_boot([b['sm'][i][k] - a['sm'][i][k] for i in ids], [seq_of(i) for i in ids])
        out[k + '_a'] = float(np.nanmean([a['sm'][i][k] for i in ids]))
        out[k + '_b'] = float(np.nanmean([b['sm'][i][k] for i in ids]))
    return out


def ci(t, f='{:+.2f}'):
    return f'{f.format(t[0])} [{f.format(t[1])}, {f.format(t[2])}]'


def main(sets):
    A99, D99 = smoothness.reference()
    tab2, tab3, text = [], [], []
    for s in sets:
        r = collect(s, A99, D99)
        c = {(a, b): compare(s, r[a], r[b]) for a, b in (('ortrack', 'score_trust'), ('ortrack', 'learned_trust'),
                                                         ('score_trust', 'learned_trust'))}
        L, S = c[('ortrack', 'learned_trust')], c[('ortrack', 'score_trust')]
        name = datasets.NAMES[s]
        if 'R_bar' in L:
            R = '/'.join(f"{float(np.mean(list(r[m]['rec']['bar'].values()))):.1f}" for m in M)
            rec = '/'.join(str(sum(v < metrics.MISS for v in r[m]['rec']['bar'].values())) for m in M)
            h1r = 'yes' if L['R_bar'][2] < 0 else 'no'
        auc = '/'.join(f"{100 * np.mean([r[m]['auc'][n] for n in clean_names(s, r[m]['auc'])]):.1f}" for m in M)
        h1a = 'yes' if L['auc'][1] > -1 else 'no'
        tab2.append(f"{name:24s} R {R} | ΔR {ci(L['R_bar'], '{:+.1f}')} | recovered {rec} ({L['recovered_bar'][1]}) | H1 recovery {h1r} | "
                    f"AUC {auc} ({L['n_clean']}) | ΔAUC {ci(L['auc'])} | H1 accuracy {h1a}")
        h = r['learned_trust']['h2']
        cov = {k: 100 * np.mean([x for x, _ in h[k]]) for k in h if h[k]}
        area = float(np.mean([a for _, a in h['hidden'] + h['reappear']]))
        nb, nr = len(r['ortrack']['rec']['bar']), len(r['ortrack']['rec']['real'])
        tab3.append(f"{name:24s} {nb} bar + {nr} real | coverage hidden {cov.get('hidden', np.nan):.1f}% | "
                    f"coverage reappear {cov['reappear']:.1f}% | area {area:.2f}")
        t = [f'{name}:']
        for m, x in (('score trust', S), ('learned trust', L)):
            t.append(f"  {m} vs ORTrack: box jumps while hidden {x['jump_a']:.3f} -> {x['jump_b']:.3f} "
                     f"({100 * (1 - x['jump_b'] / x['jump_a']):.0f}% fewer, CI {ci(x['jump'], '{:+.3f}')}); centre error "
                     f"{x['centre_error_a']:.2f} -> {x['centre_error_b']:.2f} ({100 * (1 - x['centre_error_b'] / x['centre_error_a']):.0f}% lower, "
                     f"CI {ci(x['centre_error'])}); FPS {x['fps']:.1f}")
            if 'R_real' in x:
                t.append(f"  {m}: real occlusions recovered {x['recovered_real'][0]} of {x['recovered_real'][1]}")
        t.append(f"  ORTrack FPS {r['ortrack']['sec'][1] / r['ortrack']['sec'][0]:.1f}; "
                 f"real occlusions recovered by ORTrack "
                 f"{sum(v < metrics.MISS for v in r['ortrack']['rec']['real'].values())} of {len(r['ortrack']['rec']['real'])}")
        B = c[('score_trust', 'learned_trust')]
        t.append(f"  learned vs score trust: ΔR {ci(B['R_bar'], '{:+.1f}')}, ΔAUC {ci(B['auc'])}")
        text.append('\n'.join(t))
    print('Table II (R and AUC as ORTrack/score trust/learned trust, deltas learned trust minus ORTrack)')
    print('\n'.join(tab2))
    print('\nTable III (learned trust)')
    print('\n'.join(tab3))
    print('\nIn the text')
    print('\n'.join(text))


def validation():
    """'Ours' rows of Table I: delta AUC on the validation sequences without full occlusion, delta R on its bar events."""
    A99, D99 = smoothness.reference()
    r = collect('uav123_val', A99, D99)
    print('\nTable I, UAV123 validation half')
    for m in M[1:]:
        x = compare('uav123_val', r['ortrack'], r[m])
        print(f"  {SHORT[m]:13s} ΔAUC {ci(x['auc'])} on {x['n_clean']} sequences | ΔR {ci(x['R_bar'], '{:+.1f}')} on "
              f"{x['recovered_bar'][1]} bar events")


if __name__ == '__main__':
    main(datasets.TEST_SETS)
    if '--val' in sys.argv:
        validation()
