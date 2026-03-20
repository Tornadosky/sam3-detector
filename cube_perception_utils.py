#!/usr/bin/env python3
import numpy as np
from geometry_msgs.msg import Quaternion


def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        return v * 0.0
    return v / n


def quat_to_rotmat(q) -> np.ndarray:
    """geometry_msgs/Quaternion -> 3x3 rotation matrix"""
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ], dtype=np.float32)


def rotmat_to_quat(R: np.ndarray) -> Quaternion:
    """3x3 rotation matrix -> geometry_msgs/Quaternion"""
    R = R.astype(np.float32)

    # Ensure right-handed
    if np.linalg.det(R) < 0:
        R[:, 1] *= -1

    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + float(R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + float(R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + float(R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S

    return Quaternion(float(qx), float(qy), float(qz), float(qw))


def fit_plane_svd(pts: np.ndarray):
    """
    Least-squares plane fit.
    Returns (plane, centroid) where plane = [nx,ny,nz,d], ||n||=1, and n·x + d = 0.
    """
    c = np.mean(pts, axis=0)
    Q = pts - c
    _, _, vh = np.linalg.svd(Q, full_matrices=False)
    n = normalize(vh[-1])
    d = -float(np.dot(n, c))
    plane = np.array([n[0], n[1], n[2], d], dtype=np.float32)
    return plane, c.astype(np.float32)


def ransac_plane(
    pts: np.ndarray,
    thresh: float,
    max_iters: int,
    up: np.ndarray = None,
    weight_power: int = 8
):
    """
    RANSAC plane.
    If up is provided, use soft scoring: score = inliers_count * |n·up|^weight_power
    (so walls get ~0 score, but we don't hard reject).
    Returns (plane, inliers_mask, stats)
    """
    if pts.shape[0] < 50:
        return None, None, {"reason": "too_few_points", "N": int(pts.shape[0])}

    N = pts.shape[0]
    best_plane = None
    best_inliers = None
    best_score = -1.0
    best_count = 0
    best_dot = 0.0

    degenerate = 0

    for _ in range(max_iters):
        idx = np.random.choice(N, 3, replace=False)
        p1, p2, p3 = pts[idx]

        n = np.cross(p2 - p1, p3 - p1)
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            degenerate += 1
            continue
        n = n / nn
        d = -float(np.dot(n, p1))

        dist = np.abs(pts @ n + d)
        inliers = dist < thresh
        count = int(np.count_nonzero(inliers))

        if up is None:
            score = float(count)
            dot_abs = 1.0
        else:
            dot_abs = abs(float(np.dot(n, up)))
            score = float(count) * (dot_abs ** int(weight_power))

        if score > best_score:
            best_score = score
            best_plane = np.array([n[0], n[1], n[2], d], dtype=np.float32)
            best_inliers = inliers
            best_count = count
            best_dot = dot_abs

    stats = {
        "N": int(N),
        "best_score": float(best_score),
        "best_inliers": int(best_count),
        "best_dot_abs": float(best_dot),
        "degenerate": int(degenerate),
        "used_up": up is not None
    }
    return best_plane, best_inliers, stats
