"""Constant-velocity Kalman filter on the target box.

State x = (cx, cy, w, h, vx, vy) in pixels. ORTrack measures (cx, cy, w, h). White acceleration noise drives the
centre and a random walk drives the width and height. The tracker (reacq/tracker.py) rescales Q and R every frame by
the target's area, so the noise settings are in units of target size sqrt(w h).
"""
import numpy as np

C = np.hstack([np.eye(4), np.zeros((4, 2))])  # measurement matrix: ORTrack observes the box, not the velocity


def to_cbox(b):
    """(x, y, w, h) -> (cx, cy, w, h)."""
    b = np.asarray(b, float)
    return np.concatenate([b[..., :2] + b[..., 2:] / 2, b[..., 2:]], -1)


class KF:
    def __init__(self, cbox, qc, qwh, rc, rwh, rho=1.0):
        """cbox: first (cx, cy, w, h). qc: std of the centre acceleration (px / frame^2); qwh: std of the per-frame
        width and height change (px / frame); rc, rwh: std of ORTrack's centre and size error (px); rho: share of
        the velocity kept per frame (1 = plain constant velocity)."""
        self.x = np.concatenate([np.asarray(cbox, float), [0.0, 0.0]])
        self.P = np.diag([rc ** 2, rc ** 2, rwh ** 2, rwh ** 2, (4 * rc) ** 2, (4 * rc) ** 2])
        self.F = np.eye(6)
        self.F[0, 4] = self.F[1, 5] = 1
        self.F[4, 4] = self.F[5, 5] = rho
        G = np.zeros((6, 2))
        G[[0, 1], [0, 1]], G[[4, 5], [0, 1]] = 0.5, 1  # white acceleration on the centre
        self.Q = qc ** 2 * G @ G.T + np.diag([0, 0, qwh ** 2, qwh ** 2, 0, 0])
        self.R = np.diag([rc ** 2, rc ** 2, rwh ** 2, rwh ** 2])

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def d2(self, z):
        """Squared Mahalanobis distance of a measured (cx, cy, w, h) from the prediction (the innovation test)."""
        y = np.asarray(z) - C @ self.x
        return float(y @ np.linalg.solve(C @ self.P @ C.T + self.R, y))

    def update(self, z):
        S = C @ self.P @ C.T + self.R
        K = self.P @ C.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z) - C @ self.x)
        self.P = (np.eye(6) - K @ C) @ self.P


def _self_check():
    # a target moving 2 px/frame is tracked, then coasts on the same line; rho = 0.5 stops the coast early
    for rho, end in ((1.0, 78), (0.5, 62)):  # 58 + 2 + 1 + 0.5 + ... = 62
        kf = KF([0, 0, 10, 10], qc=0.1, qwh=0.1, rc=1.0, rwh=1.0)
        for t in range(1, 30):
            kf.predict()
            kf.update([2.0 * t, 0, 10, 10])
        kf.F[4, 4] = kf.F[5, 5] = rho
        for t in range(30, 40):
            kf.predict()
        assert abs(kf.x[0] - end) < 1, (rho, kf.x)
    # with correct noise settings the innovation test averages its expected value, 4 (degrees of freedom)
    kf, rng, d2 = KF([0, 0, 10, 10], qc=0.1, qwh=0.1, rc=1.0, rwh=1.0), np.random.default_rng(0), []
    for t in range(1, 200):
        kf.predict()
        z = np.array([5.0 * t, 0, 10, 10]) + rng.normal(0, 1, 4)
        d2.append(kf.d2(z))
        kf.update(z)
    assert 3 < np.mean(d2[50:]) < 5, np.mean(d2[50:])


if __name__ == '__main__':
    _self_check()
    print('ok')
