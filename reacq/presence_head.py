"""The learned trust signal: a small MLP that predicts whether the box ORTrack just gave is correct.

ORTrack stays frozen. From the forward pass it already makes, the head reads 582 numbers: the search token at the
Hann-windowed score peak (192), the mean search token (192), the mean template token (192), and six statistics of the
score map. Label: 1 if ORTrack's box has IoU >= 0.5 with a visible target, else 0. Its output p is mapped to a
calibrated probability by isotonic regression on the UAV123 validation half (tools/fit_calibration.py).
"""
import numpy as np

NFEAT = 582


def features(tracker, captured, torch):
    """The 582 features of the forward pass that just ran (needs ortrack.setup(with_output=True))."""
    o = captured['out']
    x = o['backbone_feat'][0].float()
    t, s = x[:-256], x[-256:]  # template tokens, then the 16x16 search tokens
    raw = o['score_map'].flatten().float()
    hann = raw * tracker.output_window.flatten().float()
    i = int(hann.argmax())
    fp, fm, ft = s[i], s.mean(0), t.mean(0)
    h2 = hann.view(16, 16).clone()
    r, c = divmod(i, 16)
    h2[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = 0  # second peak: outside the 3x3 cells around the first
    p = (raw / raw.sum()).clamp_min(1e-12)
    stats = torch.stack([raw.max(), hann.max(), h2.max() / hann.max().clamp_min(1e-6), -(p * p.log()).sum(),
                         raw.mean(), torch.nn.functional.cosine_similarity(fp, ft, 0)])
    return torch.cat([fp, fm, ft, stats]).cpu().numpy().astype(np.float32)


HANN_COLUMN = 192 * 3 + 1  # the feature that is ORTrack's own Hann score


class Head:
    """Standardise, then 582 -> 256 -> 64 -> 1 with ReLU and dropout 0.2. Saved with its standardisation."""

    def __init__(self, torch, mean=None, std=None):
        nn = torch.nn
        self.torch = torch
        self.net = nn.Sequential(nn.Linear(NFEAT, 256), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
        self.mean, self.std = mean, std

    def prob(self, X):
        t = self.torch
        self.net.eval()
        with t.no_grad():
            z = (t.as_tensor(X, dtype=t.float32) - self.mean) / self.std
            return t.sigmoid(self.net(z)).squeeze(-1).numpy()

    def save(self, path):
        self.torch.save(dict(net=self.net.state_dict(), mean=self.mean, std=self.std), path)

    @classmethod
    def load(cls, torch, path):
        d = torch.load(path)
        h = cls(torch, d['mean'], d['std'])
        h.net.load_state_dict(d['net'])
        return h


def auc(score, label):
    """ROC AUC: the probability that a random positive scores above a random negative (ties count half)."""
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):  # average ranks over ties
        k = i
        while k + 1 < len(s) and s[k + 1] == s[i]:
            k += 1
        ranks[order[i:k + 1]] = (i + k) / 2 + 1
        i = k + 1
    pos = label == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


assert auc(np.array([0.1, 0.4, 0.4, 0.9]), np.array([0, 0, 1, 1])) == 0.875
