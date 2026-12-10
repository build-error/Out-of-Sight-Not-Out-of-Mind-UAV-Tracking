"""Camera motion between consecutive frames, used only to keep the synthetic bars fixed to the ground.

H[i] maps pixel coordinates in frame i-1 to frame i (H[0] = identity). Up to 400 corners are tracked with pyramidal
Lucas-Kanade flow at half resolution and a homography is fitted with RANSAC (OpenCV's random seed is reset once per
frame folder, so the result does not depend on the order folders are processed in). Also returned, per frame pair: the
mean absolute grey-level difference before (raw) and after (warped) alignment, the check that the frames line up.

The tracker itself never uses these homographies: the final method has no camera-motion step.
"""
import cv2
import numpy as np

SCALE = 0.5
S = np.diag([SCALE, SCALE, 1.0])
SEED = 0


def grey(path):
    g = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


def fit(prev, cur):
    """Homography prev -> cur at half resolution and its number of RANSAC inliers (0 = failed, identity)."""
    p0 = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01, minDistance=8)
    if p0 is None or len(p0) < 8:
        return np.eye(3), 0
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
    good = st.ravel() == 1
    if good.sum() < 8:
        return np.eye(3), 0
    H, inl = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 1.5)
    if H is None:
        return np.eye(3), 0
    return H, int(inl.sum())


def residual(prev, cur, H):
    """Mean |cur - prev| over the pixels both frames see: raw, and after warping prev by H."""
    h, w = cur.shape
    warped = cv2.warpPerspective(prev, H, (w, h))
    valid = cv2.warpPerspective(np.ones_like(prev), H, (w, h)) > 0
    d_raw = np.abs(cur.astype(np.int16) - prev).mean()
    d_warp = np.abs(cur.astype(np.int16) - warped)[valid].mean() if valid.any() else np.nan
    return d_raw, d_warp


def folder(frame_paths):
    """Homographies for one whole frame folder (sorted frame paths), in full-resolution pixels (float32, as stored),
    with the RANSAC inlier counts and the raw / aligned grey-level differences."""
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    n = len(frame_paths)
    H = np.tile(np.eye(3), (n, 1, 1))
    inliers = np.zeros(n, np.int32)
    raw, warped = np.full(n, np.nan), np.full(n, np.nan)
    prev = grey(frame_paths[0])
    for i in range(1, n):
        cur = grey(frame_paths[i])
        h, inliers[i] = fit(prev, cur)
        raw[i], warped[i] = residual(prev, cur, h)
        H[i] = np.linalg.inv(S) @ h @ S  # back to full-resolution pixels
        prev = cur
    return H.astype(np.float32), inliers, raw.astype(np.float32), warped.astype(np.float32)
