"""Hide a target behind a patch of real background (training data for the presence head only).

The 'masked' training crops show the scene with the target covered, so the head learns what an empty search region
looks like. The cover is a patch of the same frame cut from away from the target, so it has real texture rather than a
flat colour (a flat colour is used only if no such patch fits), and it is pasted with a 3 px soft edge.
"""
import cv2
import numpy as np

MARGIN = 0.1   # grow the target box by 10% per side so no edge pixels leak
FEATHER = 3    # px of soft edge


def chain(H, s, t):
    """Homography from frame s to frame t (t >= s); H[k] maps frame k-1 to frame k."""
    M = np.eye(3)
    for k in range(s + 1, t + 1):
        M = H[k] @ M
    return M


def grown(box, margin=MARGIN):
    x, y, w, h = box
    return np.array([x - margin * w, y - margin * h, x + w + margin * w, y + h + margin * h])


def region(gt, H, s, L):
    """Rectangle (x0, y0, x1, y1) in frame-s pixels covering the target's grown boxes over frames s .. s+L-1."""
    pts = []
    for t in range(s, s + L):
        x0, y0, x1, y1 = grown(gt[t])
        corners = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], float).T
        q = np.linalg.inv(chain(H, s, t)) @ corners  # frame t -> frame s
        pts.append((q[:2] / q[2]).T)
    pts = np.concatenate(pts)
    return np.concatenate([pts.min(0), pts.max(0)])


def make(img_s, gt, H, s, L, seed):
    """Cover patch and its top-left corner in frame-s pixels. Returns (patch, origin, 'texture' or 'flat')."""
    Hh, Ww = img_s.shape[:2]
    x0, y0, x1, y1 = region(gt, H, s, L)
    w, h = int(np.ceil(x1 - x0)), int(np.ceil(y1 - y0))
    rng = np.random.default_rng(seed)
    for _ in range(200):
        if w >= Ww or h >= Hh:
            break
        dx, dy = int(rng.integers(0, Ww - w + 1)), int(rng.integers(0, Hh - h + 1))
        if dx + w <= x0 - w / 2 or dx >= x1 + w / 2 or dy + h <= y0 - h / 2 or dy >= y1 + h / 2:
            return img_s[dy:dy + h, dx:dx + w].copy(), (x0, y0), 'texture'  # clear of the target and its surroundings
    X0, Y0 = int(max(0, x0)), int(max(0, y0))
    X1, Y1 = int(min(Ww, np.ceil(x1))), int(min(Hh, np.ceil(y1)))
    r = max(2, int(0.2 * max(w, h)))
    ring = np.zeros((Hh, Ww), bool)
    ring[max(0, Y0 - r):min(Hh, Y1 + r), max(0, X0 - r):min(Ww, X1 + r)] = True
    ring[Y0:Y1, X0:X1] = False  # the band around the region, not the region itself
    colour = img_s[ring].mean(0) if ring.any() else img_s.reshape(-1, img_s.shape[2]).mean(0)
    return np.full((h, w, img_s.shape[2]), colour, img_s.dtype), (x0, y0), 'flat'


def apply(img, patch, origin, M):
    """Paste the patch (made in frame s) into a frame whose homography from frame s is M.
    Returns the new image and the hard mask."""
    Hh, Ww = img.shape[:2]
    A = M @ np.array([[1, 0, origin[0]], [0, 1, origin[1]], [0, 0, 1.0]])  # patch pixels -> this frame
    lay = cv2.warpPerspective(patch, A, (Ww, Hh))
    m = cv2.warpPerspective(np.ones(patch.shape[:2], np.float32), A, (Ww, Hh))
    soft = np.maximum(m, cv2.GaussianBlur(m, (0, 0), FEATHER))[..., None]  # soft edge outside only
    lay = np.where(m[..., None] > 0, lay, cv2.dilate(lay, np.ones((2 * FEATHER + 1,) * 2, np.uint8)))
    return (img * (1 - soft) + lay * soft).astype(img.dtype), m
