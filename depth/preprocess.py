"""Depth clean-up for ToF artefacts: flying pixels, mask edges, support plane."""
import numpy as np
from scipy.ndimage import binary_erosion


def reject_flying(depth_mm, grad_mm=60.0):
    """Zero pixels whose depth differs from any 4-neighbour by more than grad_mm."""
    d = depth_mm.astype(np.float32)
    bad = np.zeros(d.shape, bool)
    for ax in (0, 1):
        for sh in (1, -1):
            n = np.roll(d, sh, ax)
            bad |= (np.abs(d - n) > grad_mm) & (n > 0)
    out = depth_mm.copy()
    out[bad] = 0
    return out


def surface_mask(depth_mm, K, jump_mm=12.0, tilt_deg=60.0):
    """Pixels that measure a surface well: not on a depth edge, not seen at a grazing angle. Boolean, same shape.

    Edge: within the 5 x 5 pixels around it the depth spans more than jump_mm (at 0.77 m and nearer; in proportion to the
    distance beyond that, since the pixels are farther apart there), or one of them has no depth.
    Grazing: the surface is tilted more than tilt_deg away from facing the pixel's own line of sight. The tilt comes from
    the slope of the smoothed depth, so it is only meaningful away from edges.
    ToF depth reads too far out along outlines and on steep surfaces, which averaging over frames does not remove."""
    import cv2
    z = depth_mm.astype(np.float32)
    has = z > 0
    k = np.ones((5, 5), np.uint8)
    lo = cv2.erode(z, k)                                           # 0 wherever a neighbour has no depth
    span = cv2.dilate(z, k) - lo
    keep = has & (lo > 0) & (span <= jump_mm * np.maximum(1.0, z / 770.0))
    w = cv2.GaussianBlur(has.astype(np.float32), (7, 7), 2.0)
    s = cv2.GaussianBlur(z, (7, 7), 2.0) / np.maximum(w, 1e-6)
    zu = cv2.Sobel(s, cv2.CV_32F, 1, 0, scale=0.125)
    zv = cv2.Sobel(s, cv2.CV_32F, 0, 1, scale=0.125)
    x = np.arange(z.shape[1], dtype=np.float32)[None] - np.float32(K[0, 2])
    y = np.arange(z.shape[0], dtype=np.float32)[:, None] - np.float32(K[1, 2])
    fx, fy = np.float32(K[0, 0]), np.float32(K[1, 1])
    nx, ny, nz = -fx * zu, -fy * zv, s + x * zu + y * zv            # surface normal; its product with the ray (x/fx, y/fy, 1) is s
    cos = s / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz) * np.sqrt((x / fx) ** 2 + (y / fy) ** 2 + 1.0), 1e-6)
    return keep & (cos >= np.cos(np.radians(tilt_deg)))


def erode_mask(mask, px=2):
    return binary_erosion(mask, iterations=px) if px > 0 else mask


def fit_plane_ransac(points, iters=200, tol_mm=8.0, seed=0):
    """Return (n, d) with n.p + d = 0 and the inlier mask; n oriented toward the camera origin."""
    rng = np.random.default_rng(seed)
    best, best_n, best_d = None, None, None
    for _ in range(iters):
        s = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = -n @ s[0]
        inl = np.abs(points @ n + d) < tol_mm
        if best is None or inl.sum() > best.sum():
            best, best_n, best_d = inl, n, d
    if best_d > 0:
        best_n, best_d = -best_n, -best_d
    return best_n, best_d, best


def remove_support_plane(depth_mm, K, tol_mm=8.0, sample=4000, seed=0):
    """Remove the couch/table: the dominant plane in the cloud. Returns (depth, plane)."""
    from .synth import backproject
    pts = backproject(depth_mm, K)
    valid = depth_mm > 0
    idx = np.flatnonzero(valid.ravel())
    if len(idx) < 100:
        return depth_mm, None
    rng = np.random.default_rng(seed)
    sub = rng.choice(idx, min(sample, len(idx)), replace=False)
    n, d, _ = fit_plane_ransac(pts.reshape(-1, 3)[sub], tol_mm=tol_mm, seed=seed)
    dist = pts @ n + d
    out = depth_mm.copy()
    out[(np.abs(dist) < tol_mm * 1.5)] = 0
    return out, (n, d)
