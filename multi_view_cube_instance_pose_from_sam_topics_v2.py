#!/usr/bin/env python3
"""
Multi-view cube pose estimation from accurate SAM instance-label topics (ROS1).

This version is designed for the improved SAM3 setup where each visible cube is
usually segmented as its own instance in each camera. The node therefore treats
SAM instances as the primary cube-count prior and uses depth mainly to recover
3D pose.

Compared with the previous instance-based version, this file adds an edge-aware
pose refinement path for cubes that sit close to a camera or near an image
border:
- every matched cube chooses its *pose anchor* from the view with the best
  mask/geometry reliability, not necessarily from the reference-count view,
- projected-cube silhouette scoring is used for **all** instances, not only
  clearly top-visible ones,
- yaw/center search widens automatically for border / oblique views,
- border proximity and viewing angle reduce the influence of unreliable views.

Core idea:
- fit one shared table plane in ~target_frame from both cameras,
- estimate one rough pose per SAM instance in each camera,
- choose the camera with the highest reliable instance count as the *reference*
  view (this sets the final cube count, as requested),
- attach matching instances from the other view(s),
- refine each cube pose in the shared table frame by fitting a known-size cube
  to the fused 3D points and to the accurate instance mask silhouette.

Assumptions:
- labels topic is an instance label image (mono16/mono8 preferred). If a color
  image is provided, each non-black unique color is treated as one instance.
- hidden cubes with no instance in any camera cannot be reconstructed.
- orientation is for grasping / cube body pose, not printed sticker rotation.

Per view topics:
  - ~camX_cube_labels_topic : sensor_msgs/Image, instance labels
  - ~camX_table_mask_topic  : sensor_msgs/Image, table mask
  - ~camX_depth_topic       : sensor_msgs/Image, depth
  - ~camX_caminfo_topic     : sensor_msgs/CameraInfo
  - ~camX_rgb_topic         : optional RGB, only for nicer overlays / edge score

Outputs:
  - cube_poses              : geometry_msgs/PoseArray in ~target_frame
  - cube_markers            : visualization_msgs/MarkerArray
  - cube_count              : std_msgs/Int32
  - cube_pose_debug_topdown : sensor_msgs/Image, bgr8
  - cube_pose_debug_cam0    : sensor_msgs/Image, bgr8
  - cube_pose_debug_cam1    : sensor_msgs/Image, bgr8
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from collections import deque
from functools import partial
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import rospy
import tf2_ros

from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseArray, Pose, Quaternion, Point
from visualization_msgs.msg import MarkerArray, Marker
from std_msgs.msg import Empty, Header, Int32, String
from std_srvs.srv import Trigger, TriggerResponse

from cube_perception.msg import CubePrediction, CubePredictionArray


# =============================================================================
# Geometry helpers
# =============================================================================


def normalize(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < eps:
        return v.astype(np.float32)
    return (v / n).astype(np.float32)



def clean_frame(frame_id: str) -> str:
    return frame_id.lstrip("/") if isinstance(frame_id, str) else frame_id



def angle_wrap_pi(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)



def angle_wrap_half_pi(a: float) -> float:
    # Cube yaw is periodic modulo 90 degrees.
    return float((a + 0.25 * np.pi) % (0.5 * np.pi) - 0.25 * np.pi)



def periodic_angle_mean_thetas(theta_list: List[float], weight_list: List[float]) -> float:
    if not theta_list:
        return 0.0
    c = 0.0
    s = 0.0
    for th, w in zip(theta_list, weight_list):
        c += float(w) * np.cos(4.0 * float(th))
        s += float(w) * np.sin(4.0 * float(th))
    if abs(c) < 1e-9 and abs(s) < 1e-9:
        return 0.0
    return 0.25 * float(np.arctan2(s, c))


def weighted_mean(values: List[float], weights: List[float], default: float = 0.0) -> float:
    if not values:
        return float(default)
    if not weights or len(weights) != len(values):
        return float(np.mean(np.asarray(values, dtype=np.float64)))
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    s = float(np.sum(w))
    if s <= 1e-9:
        return float(np.mean(v))
    return float(np.sum(v * w) / s)



def quat_to_rotmat(q: Quaternion) -> np.ndarray:
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float32)



def rotmat_to_quat(R: np.ndarray) -> Quaternion:
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S

    q = np.array([x, y, z, w], dtype=np.float64)
    q /= (np.linalg.norm(q) + 1e-12)
    out = Quaternion()
    out.x, out.y, out.z, out.w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return out



def scale_intrinsics(fx: float, fy: float, cx: float, cy: float,
                     src_wh: Tuple[int, int], dst_wh: Tuple[int, int]) -> Tuple[float, float, float, float]:
    sw, sh = float(src_wh[0]), float(src_wh[1])
    dw, dh = float(dst_wh[0]), float(dst_wh[1])
    sx = (dw / sw) if sw > 0 else 1.0
    sy = (dh / sh) if sh > 0 else 1.0
    return fx * sx, fy * sy, cx * sx, cy * sy



def fit_plane_svd(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    centroid = np.mean(pts, axis=0)
    X = pts - centroid
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    n = normalize(vh[-1, :])
    d = -float(np.dot(n, centroid))
    return np.array([n[0], n[1], n[2], d], dtype=np.float32), centroid.astype(np.float32)



def ransac_plane(pts: np.ndarray, thresh: float, iters: int, up: np.ndarray,
                 min_inliers: int = 500, weight_power: int = 8) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if pts.shape[0] < 3:
        return None, None

    rng = np.random.default_rng(0)
    best_score = -1.0
    best_plane = None
    best_inliers = None
    up = normalize(up)
    wp = max(1, int(weight_power))
    n_pts = pts.shape[0]

    for _ in range(int(iters)):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(n))
        if nn < 1e-7:
            continue
        n = n / nn
        d = -float(np.dot(n, p0))

        dist = np.abs(pts @ n + d)
        inl = dist < float(thresh)
        cnt = int(np.count_nonzero(inl))
        if cnt < int(min_inliers):
            continue

        align = abs(float(np.dot(n, up)))
        score = float(cnt) * (align ** wp)
        if score > best_score:
            best_score = score
            best_plane = np.array([n[0], n[1], n[2], d], dtype=np.float32)
            best_inliers = inl

    return best_plane, best_inliers



def make_table_basis(n: np.ndarray, preferred_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = normalize(n)
    ref = np.asarray(preferred_x, dtype=np.float32)
    if float(np.linalg.norm(ref)) < 1e-6:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x = ref - float(np.dot(ref, n)) * n
    if float(np.linalg.norm(x)) < 1e-6:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        x = ref - float(np.dot(ref, n)) * n
    x = normalize(x)
    y = normalize(np.cross(n, x))
    x = normalize(np.cross(y, n))
    return x, y, n



def decode_depth_m(bridge: CvBridge, depth_msg: Image) -> Optional[np.ndarray]:
    try:
        raw = bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
    except Exception:
        return None
    if raw is None:
        return None
    if depth_msg.encoding in ("16UC1", "mono16"):
        depth_m = raw.astype(np.float32) / 1000.0
    else:
        depth_m = raw.astype(np.float32)
    depth_m[~np.isfinite(depth_m)] = np.nan
    depth_m[(depth_m <= 0.05) | (depth_m > 5.0)] = np.nan
    return depth_m



def resize_mask(mask: np.ndarray, shape_hw: Tuple[int, int]) -> np.ndarray:
    H, W = shape_hw
    if mask.shape[:2] == (H, W):
        return mask
    dtype = np.uint16 if mask.dtype == np.uint16 else np.uint8
    return cv2.resize(mask.astype(dtype), (W, H), interpolation=cv2.INTER_NEAREST)



def resize_rgb(img_bgr: np.ndarray, shape_hw: Tuple[int, int]) -> np.ndarray:
    H, W = shape_hw
    if img_bgr.shape[:2] == (H, W):
        return img_bgr
    return cv2.resize(img_bgr, (W, H), interpolation=cv2.INTER_LINEAR)



def project_points(pts_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = pts_cam[:, 0]
    Y = pts_cam[:, 1]
    Z = pts_cam[:, 2]
    good = Z > 1e-6
    u = fx * (X[good] / Z[good]) + cx
    v = fy * (Y[good] / Z[good]) + cy
    return u, v, good



def transform_points(pts: np.ndarray, R_target_cam: np.ndarray, t_target_cam: np.ndarray) -> np.ndarray:
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    return (pts @ R_target_cam.T) + t_target_cam[None, :]



def cube_corners(center_t: np.ndarray, R_cube_t: np.ndarray, cube_size: float) -> np.ndarray:
    s = float(cube_size) * 0.5
    corners_local = np.array([
        [-s, -s, -s], [ s, -s, -s], [ s,  s, -s], [-s,  s, -s],
        [-s, -s,  s], [ s, -s,  s], [ s,  s,  s], [-s,  s,  s],
    ], dtype=np.float32)
    return (corners_local @ R_cube_t.T) + center_t[None, :]



def color_for_index(i: int) -> Tuple[int, int, int]:
    palette = [
        (0, 255, 255),
        (255, 200, 0),
        (0, 220, 0),
        (255, 80, 255),
        (50, 180, 255),
        (180, 255, 80),
        (80, 80, 255),
        (255, 160, 120),
        (180, 120, 255),
        (120, 255, 180),
    ]
    return palette[i % len(palette)]



def decode_instance_labels_array(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr.astype(np.int32)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3].astype(np.uint8)
        flat = rgb.reshape(-1, 3)
        unique, inv = np.unique(flat, axis=0, return_inverse=True)
        labels = np.zeros((flat.shape[0],), dtype=np.int32)
        next_id = 1
        for idx, color in enumerate(unique):
            if int(color[0]) == 0 and int(color[1]) == 0 and int(color[2]) == 0:
                continue
            labels[inv == idx] = next_id
            next_id += 1
        return labels.reshape(rgb.shape[:2])
    # Fallback: first channel only.
    return arr[..., 0].astype(np.int32)


# =============================================================================
# Data containers
# =============================================================================


@dataclass
class ViewObservation:
    name: str
    stamp: rospy.Time
    depth_m: np.ndarray
    labels_img: np.ndarray
    cube_mask: np.ndarray
    table_mask: np.ndarray
    rgb_bgr: Optional[np.ndarray]
    fx: float
    fy: float
    cx: float
    cy: float
    cam_frame: str
    H: int
    W: int
    R_target_cam: Optional[np.ndarray] = None
    t_target_cam: Optional[np.ndarray] = None
    edge_img: Optional[np.ndarray] = None


@dataclass
class InstanceObservation:
    view_name: str
    label_id: int
    layer: int
    center_u: float
    center_v: float
    yaw: float
    yaw_confidence: float
    support_points: int
    top_height: float
    bottom_height: float
    top_visible: bool
    quality: float
    border_score: float
    head_on_score: float
    pose_anchor_score: float
    mask_bool: np.ndarray = field(repr=False)
    pts_uvh: np.ndarray = field(repr=False)
    mask_fit_score: float = 0.0


@dataclass
class FusedCube:
    layer: int
    center_u: float
    center_v: float
    yaw: float
    yaw_confidence: float
    support_points: int
    quality: float
    members: List[InstanceObservation] = field(default_factory=list)


class ViewBuffer:
    def __init__(self, name: str, bridge: CvBridge, depth_buffer_len: int):
        self.name = name
        self.bridge = bridge
        self.depth_buf: Deque[Tuple[float, Image]] = deque(maxlen=max(3, int(depth_buffer_len)))
        self.last_labels_msg: Optional[Image] = None
        self.last_table_msg: Optional[Image] = None
        self.last_rgb_msg: Optional[Image] = None
        self.last_info_msg: Optional[CameraInfo] = None

    def cb_labels(self, msg: Image) -> None:
        self.last_labels_msg = msg

    def cb_table(self, msg: Image) -> None:
        self.last_table_msg = msg

    def cb_rgb(self, msg: Image) -> None:
        self.last_rgb_msg = msg

    def cb_info(self, msg: CameraInfo) -> None:
        self.last_info_msg = msg

    def cb_depth(self, msg: Image) -> None:
        stamp = msg.header.stamp.to_sec() if msg.header.stamp is not None else rospy.Time.now().to_sec()
        self.depth_buf.append((float(stamp), msg))

    def ready(self) -> bool:
        return (self.last_labels_msg is not None and
                self.last_table_msg is not None and
                self.last_info_msg is not None and
                len(self.depth_buf) > 0)

    def median_depth_near(self, t_sec: float, num_depth_frames: int) -> Optional[np.ndarray]:
        if not self.depth_buf:
            return None
        times = np.array([x[0] for x in self.depth_buf], dtype=np.float64)
        idx0 = int(np.argmin(np.abs(times - float(t_sec))))
        k = max(1, int(num_depth_frames))
        half = k // 2
        a = max(0, idx0 - half)
        b = min(len(times), a + k)
        a = max(0, b - k)
        sel = list(range(a, b))
        stack = []
        for i in sel:
            depth_m = decode_depth_m(self.bridge, self.depth_buf[i][1])
            if depth_m is not None:
                stack.append(depth_m)
        if not stack:
            return None
        if len(stack) == 1:
            return stack[0]
        return np.nanmedian(np.stack(stack, axis=0), axis=0).astype(np.float32)

    def build_observation(self, num_depth_frames: int) -> Optional[ViewObservation]:
        if not self.ready():
            return None
        labels_msg = self.last_labels_msg
        table_msg = self.last_table_msg
        info_msg = self.last_info_msg
        stamp = labels_msg.header.stamp if labels_msg.header.stamp is not None else rospy.Time.now()
        t_sec = float(stamp.to_sec())

        depth_m = self.median_depth_near(t_sec, num_depth_frames)
        if depth_m is None:
            return None
        H, W = depth_m.shape[:2]

        try:
            labels = self.bridge.imgmsg_to_cv2(labels_msg, desired_encoding="passthrough")
        except Exception:
            return None
        try:
            table = self.bridge.imgmsg_to_cv2(table_msg, desired_encoding="passthrough")
        except Exception:
            return None

        labels = decode_instance_labels_array(np.asarray(labels))
        table = np.asarray(table)
        if table.ndim == 3:
            table = table[..., 0]

        labels = resize_mask(labels, (H, W)).astype(np.int32)
        table = resize_mask(table, (H, W))
        cube_mask = labels > 0
        table_mask = (table > 0) & (~cube_mask)

        rgb_bgr = None
        if self.last_rgb_msg is not None:
            try:
                rgb_bgr = self.bridge.imgmsg_to_cv2(self.last_rgb_msg, desired_encoding="bgr8")
                rgb_bgr = resize_rgb(rgb_bgr, (H, W))
            except Exception:
                rgb_bgr = None

        fx0 = float(info_msg.K[0])
        fy0 = float(info_msg.K[4])
        cx0 = float(info_msg.K[2])
        cy0 = float(info_msg.K[5])
        iw = int(info_msg.width) if int(info_msg.width) > 0 else W
        ih = int(info_msg.height) if int(info_msg.height) > 0 else H
        fx, fy, cx, cy = scale_intrinsics(fx0, fy0, cx0, cy0, (iw, ih), (W, H))

        cam_frame = clean_frame(info_msg.header.frame_id)
        if not cam_frame:
            return None

        edge_img = None
        if rgb_bgr is not None:
            gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            edge_img = cv2.Canny(gray, 60, 140)

        return ViewObservation(
            name=self.name,
            stamp=stamp,
            depth_m=depth_m,
            labels_img=labels,
            cube_mask=cube_mask,
            table_mask=table_mask,
            rgb_bgr=rgb_bgr,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            cam_frame=cam_frame,
            H=H,
            W=W,
            R_target_cam=None,
            t_target_cam=None,
            edge_img=edge_img,
        )


# =============================================================================
# Main node
# =============================================================================


class MultiViewCubeInstancePoseFromSAMTopics:
    def __init__(self):
        rospy.init_node("multi_view_cube_instance_pose_from_sam_topics")
        self.bridge = CvBridge()

        # Frames / TF.
        self.target_frame = clean_frame(rospy.get_param("~target_frame", "fr3_link0"))
        self.use_stamp_tf = bool(rospy.get_param("~use_stamp_tf", False))
        self.up_axis = normalize(np.array(rospy.get_param("~up_axis", [0.0, 0.0, 1.0]), dtype=np.float32))
        self.preferred_table_x = normalize(np.array(rospy.get_param("~preferred_table_x", [1.0, 0.0, 0.0]), dtype=np.float32))

        # Timing / buffers.
        self.min_interval_s = float(rospy.get_param("~min_interval_s", 0.75))
        self.num_depth_frames = int(rospy.get_param("~num_depth_frames", 7))
        self.depth_buffer_len = int(rospy.get_param("~depth_buffer_len", 40))
        self.require_both_views = bool(rospy.get_param("~require_both_views", False))

        # Scene prior.
        self.cube_size = float(rospy.get_param("~cube_size", 0.045))
        self.max_layers = int(rospy.get_param("~max_layers", 6))
        self.max_structure_height = float(rospy.get_param("~max_structure_height", 0.35))
        self.min_cube_height = float(rospy.get_param("~min_cube_height", 0.006))

        # Table plane.
        self.plane_stride = int(rospy.get_param("~plane_stride", 4))
        self.plane_ransac_thresh = float(rospy.get_param("~plane_ransac_thresh", 0.006))
        self.plane_ransac_iters = int(rospy.get_param("~plane_ransac_iters", 600))
        self.plane_weight_power = int(rospy.get_param("~plane_weight_power", 8))
        self.min_table_points = int(rospy.get_param("~min_table_points", 1200))

        # Instance extraction.
        self.min_mask_pixels = int(rospy.get_param("~min_mask_pixels", 40))
        self.min_instance_points = int(rospy.get_param("~min_instance_points", 18))
        self.max_points_per_instance = int(rospy.get_param("~max_points_per_instance", 900))
        self.top_band_margin_frac = float(rospy.get_param("~top_band_margin_frac", 0.22))
        self.min_top_points = int(rospy.get_param("~min_top_points", 10))
        self.top_visible_area_frac = float(rospy.get_param("~top_visible_area_frac", 0.06))
        self.side_center_correction_frac = float(rospy.get_param("~side_center_correction_frac", 0.18))
        self.use_reference_view_count_prior = bool(rospy.get_param("~use_reference_view_count_prior", True))
        self.mask_score_weight = float(rospy.get_param("~mask_score_weight", 0.70))
        self.point_score_weight = float(rospy.get_param("~point_score_weight", 0.80))
        self.border_full_score_margin_frac = float(rospy.get_param("~border_full_score_margin_frac", 0.10))
        self.anchor_use_best_member = bool(rospy.get_param("~anchor_use_best_member", True))

        # Cross-view matching.
        self.cross_view_match_dist_frac = float(rospy.get_param("~cross_view_match_dist_frac", 0.75))
        self.max_layer_diff_for_match = int(rospy.get_param("~max_layer_diff_for_match", 1))

        # Pose refinement.
        self.refine_enable = bool(rospy.get_param("~refine_enable", True))
        self.refine_coarse_center_frac = float(rospy.get_param("~refine_coarse_center_frac", 0.18))
        self.refine_fine_center_frac = float(rospy.get_param("~refine_fine_center_frac", 0.05))
        self.refine_coarse_step_frac = float(rospy.get_param("~refine_coarse_step_frac", 0.09))
        self.refine_fine_step_frac = float(rospy.get_param("~refine_fine_step_frac", 0.02))
        self.refine_yaw_search_deg = float(rospy.get_param("~refine_yaw_search_deg", 30.0))
        self.refine_yaw_coarse_deg = float(rospy.get_param("~refine_yaw_coarse_deg", 5.0))
        self.refine_yaw_fine_deg = float(rospy.get_param("~refine_yaw_fine_deg", 1.0))

        # Debug.
        self.publish_debug = bool(rospy.get_param("~publish_debug", True))
        self.debug_scale = int(rospy.get_param("~debug_scale", 10))
        self.draw_projected_overlays = bool(rospy.get_param("~draw_projected_overlays", True))

        # TF.
        self.tfbuf = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self.tflis = tf2_ros.TransformListener(self.tfbuf)

        # Views.
        self.views: List[ViewBuffer] = []
        self.view_publishers: Dict[str, rospy.Publisher] = {}
        self._setup_views()

        # Outputs.
        self.pose_pub = rospy.Publisher("cube_poses", PoseArray, queue_size=1, latch=True)
        self.marker_pub = rospy.Publisher("cube_markers", MarkerArray, queue_size=1, latch=True)
        self.count_pub = rospy.Publisher("cube_count", Int32, queue_size=1, latch=True)
        self.prediction_pub = rospy.Publisher("cube_predictions", CubePredictionArray, queue_size=1, latch=True)
        self.prediction_json_pub = rospy.Publisher("cube_predictions_json", String, queue_size=1, latch=True)
        self.debug_topdown_pub = rospy.Publisher("cube_pose_debug_topdown", Image, queue_size=1, latch=True)
        self.trigger_sub = rospy.Subscriber("trigger_prediction", Empty, self._cb_trigger_prediction, queue_size=1)
        self.trigger_service = rospy.Service("run_prediction", Trigger, self._srv_run_prediction)

        self.pending = True
        self.last_compute_wall = 0.0
        self.timer = rospy.Timer(rospy.Duration(0.25), self.cb_timer)

        rospy.loginfo("multi_view_cube_instance_pose_from_sam_topics: ready")
        rospy.loginfo(f"  target_frame={self.target_frame} cube_size={self.cube_size:.4f}")
        rospy.loginfo(f"  using reference-view count prior={self.use_reference_view_count_prior}")

    # ------------------------------------------------------------------
    # View setup
    # ------------------------------------------------------------------

    def _setup_views(self) -> None:
        configs = [
            dict(
                name="cam0",
                cube_labels_topic=str(rospy.get_param("~cam0_cube_labels_topic", "")).strip(),
                table_mask_topic=str(rospy.get_param("~cam0_table_mask_topic", "")).strip(),
                depth_topic=str(rospy.get_param("~cam0_depth_topic", "")).strip(),
                caminfo_topic=str(rospy.get_param("~cam0_caminfo_topic", "")).strip(),
                rgb_topic=str(rospy.get_param("~cam0_rgb_topic", "")).strip(),
            ),
            dict(
                name="cam1",
                cube_labels_topic=str(rospy.get_param("~cam1_cube_labels_topic", "")).strip(),
                table_mask_topic=str(rospy.get_param("~cam1_table_mask_topic", "")).strip(),
                depth_topic=str(rospy.get_param("~cam1_depth_topic", "")).strip(),
                caminfo_topic=str(rospy.get_param("~cam1_caminfo_topic", "")).strip(),
                rgb_topic=str(rospy.get_param("~cam1_rgb_topic", "")).strip(),
            ),
        ]

        self.subscribers: List[rospy.Subscriber] = []
        for cfg in configs:
            if not cfg["cube_labels_topic"]:
                continue
            if not cfg["table_mask_topic"] or not cfg["depth_topic"] or not cfg["caminfo_topic"]:
                rospy.logwarn(f"[{cfg['name']}] incomplete topic config, skipping this view")
                continue

            view = ViewBuffer(cfg["name"], self.bridge, self.depth_buffer_len)
            self.views.append(view)
            self.subscribers.append(rospy.Subscriber(cfg["cube_labels_topic"], Image, partial(self._cb_labels, view), queue_size=1))
            self.subscribers.append(rospy.Subscriber(cfg["table_mask_topic"], Image, partial(self._cb_table, view), queue_size=1))
            self.subscribers.append(rospy.Subscriber(cfg["depth_topic"], Image, partial(self._cb_depth, view), queue_size=10))
            self.subscribers.append(rospy.Subscriber(cfg["caminfo_topic"], CameraInfo, partial(self._cb_info, view), queue_size=1))
            if cfg["rgb_topic"]:
                self.subscribers.append(rospy.Subscriber(cfg["rgb_topic"], Image, partial(self._cb_rgb, view), queue_size=1))
            self.view_publishers[view.name] = rospy.Publisher(f"cube_pose_debug_{view.name}", Image, queue_size=1, latch=True)

        if not self.views:
            rospy.logerr("No valid camera views configured. Set ~cam0_* and/or ~cam1_* topics.")

    def _cb_labels(self, view: ViewBuffer, msg: Image) -> None:
        view.cb_labels(msg)
        self.pending = True

    def _cb_table(self, view: ViewBuffer, msg: Image) -> None:
        view.cb_table(msg)

    def _cb_depth(self, view: ViewBuffer, msg: Image) -> None:
        view.cb_depth(msg)

    def _cb_info(self, view: ViewBuffer, msg: CameraInfo) -> None:
        view.cb_info(msg)

    def _cb_rgb(self, view: ViewBuffer, msg: Image) -> None:
        view.cb_rgb(msg)

    # ------------------------------------------------------------------
    # Timer / main loop
    # ------------------------------------------------------------------

    def _run_prediction(self, reason: str) -> Tuple[bool, str]:
        success = self.compute_and_publish()
        self.last_compute_wall = rospy.Time.now().to_sec()
        self.pending = not success
        if not success:
            return False, f"Pose fusion failed during {reason}; waiting for fresh labels/depth/TF."
        return True, f"Pose fusion published updated predictions via {reason}."

    def _cb_trigger_prediction(self, _msg: Empty) -> None:
        success, message = self._run_prediction("topic trigger")
        if success:
            rospy.loginfo(f"[POSE_TRIGGER] {message}")
        else:
            rospy.logwarn(f"[POSE_TRIGGER] {message}")

    def _srv_run_prediction(self, _req: Trigger) -> TriggerResponse:
        success, message = self._run_prediction("service trigger")
        return TriggerResponse(success=bool(success), message=str(message))

    def cb_timer(self, _evt) -> None:
        if not self.pending:
            return
        now = rospy.Time.now().to_sec()
        if self.min_interval_s > 0.0 and (now - self.last_compute_wall) < self.min_interval_s:
            return
        success = self.compute_and_publish()
        self.last_compute_wall = now
        self.pending = not success

    def _lookup_target_from_cam(self, target_frame: str, cam_frame: str, stamp: rospy.Time) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        t = stamp if self.use_stamp_tf else rospy.Time(0)
        try:
            tfm = self.tfbuf.lookup_transform(target_frame, cam_frame, t, rospy.Duration(0.25))
        except Exception:
            return None
        R = quat_to_rotmat(tfm.transform.rotation)
        tvec = np.array([
            tfm.transform.translation.x,
            tfm.transform.translation.y,
            tfm.transform.translation.z,
        ], dtype=np.float32)
        return R, tvec

    def compute_and_publish(self) -> bool:
        observations: List[ViewObservation] = []
        for view in self.views:
            obs = view.build_observation(self.num_depth_frames)
            if obs is None:
                continue
            tf_rt = self._lookup_target_from_cam(self.target_frame, obs.cam_frame, obs.stamp)
            if tf_rt is None:
                rospy.logwarn_throttle(2.0, f"[{obs.name}] TF {self.target_frame} <- {obs.cam_frame} unavailable")
                continue
            obs.R_target_cam, obs.t_target_cam = tf_rt
            observations.append(obs)

        if not observations:
            return False
        if self.require_both_views and len(observations) < 2:
            rospy.logwarn_throttle(2.0, "Waiting for both camera views.")
            return False

        plane_fit = self._fit_table_plane(observations)
        if plane_fit is None:
            return False
        plane, plane_origin, table_x, table_y, table_n, table_pts_inl = plane_fit

        obs_by_name = {obs.name: obs for obs in observations}
        per_view_instances: Dict[str, List[InstanceObservation]] = {}
        for obs in observations:
            inst = self._extract_instance_observations(obs, plane_origin, table_x, table_y, table_n)
            per_view_instances[obs.name] = inst

        available = [(name, arr) for name, arr in per_view_instances.items() if arr]
        if not available:
            self._publish_empty(max((obs.stamp for obs in observations), default=rospy.Time.now()))
            if self.publish_debug:
                self._publish_debug_topdown([], None)
                self._publish_debug_overlays(observations, [], plane_origin, table_x, table_y, table_n)
            return True

        ref_view_name = self._select_reference_view(per_view_instances)
        ref_instances = list(per_view_instances.get(ref_view_name, []))
        if not ref_instances:
            self._publish_empty(max((obs.stamp for obs in observations), default=rospy.Time.now()))
            return True

        # One final cube per reference-view instance.
        groups: List[FusedCube] = []
        for inst in ref_instances:
            groups.append(FusedCube(
                layer=int(inst.layer),
                center_u=float(inst.center_u),
                center_v=float(inst.center_v),
                yaw=float(inst.yaw),
                yaw_confidence=float(inst.yaw_confidence),
                support_points=int(inst.support_points),
                quality=float(inst.quality),
                members=[inst],
            ))

        # Attach best matches from the remaining views, but never increase cube count beyond the reference count.
        for view_name, arr in per_view_instances.items():
            if view_name == ref_view_name or not arr:
                continue
            self._attach_view_instances_to_groups(groups, arr)

        if self.refine_enable:
            groups = [self._joint_refine_group_pose(g, obs_by_name, plane_origin, table_x, table_y, table_n) for g in groups]

        # Stable output ordering.
        groups.sort(key=lambda g: (g.center_v, g.center_u, g.layer))

        stamp = max((obs.stamp for obs in observations), default=rospy.Time.now())
        pose_msg, marker_msg, prediction_msg, prediction_json = self._build_outputs(
            groups, plane_origin, table_x, table_y, table_n, stamp
        )
        self.pose_pub.publish(pose_msg)
        self.marker_pub.publish(marker_msg)
        self.count_pub.publish(Int32(data=len(groups)))
        self.prediction_pub.publish(prediction_msg)
        self.prediction_json_pub.publish(String(data=prediction_json))

        if self.publish_debug:
            all_xy = []
            for gg in groups:
                all_xy.append([gg.center_u, gg.center_v])
            all_xy = np.asarray(all_xy, dtype=np.float32) if all_xy else None
            self._publish_debug_topdown(groups, all_xy)
            self._publish_debug_overlays(observations, groups, plane_origin, table_x, table_y, table_n)

        counts_msg = ", ".join(f"{name}:{len(per_view_instances.get(name, []))}" for name in sorted(per_view_instances.keys()))
        rospy.loginfo_throttle(1.0, f"[POSE] reference={ref_view_name} counts=({counts_msg}) final={len(groups)}")
        return True

    # ------------------------------------------------------------------
    # Plane fitting
    # ------------------------------------------------------------------

    def _fit_table_plane(self, observations: List[ViewObservation]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        all_table_pts = []
        for obs in observations:
            mask = obs.table_mask
            if int(mask.sum()) <= 0:
                continue
            pts_cam = self._backproject_mask(obs.depth_m, mask, obs.fx, obs.fy, obs.cx, obs.cy, stride=self.plane_stride)
            if pts_cam.shape[0] == 0:
                continue
            pts_target = transform_points(pts_cam, obs.R_target_cam, obs.t_target_cam)
            all_table_pts.append(pts_target)

        if not all_table_pts:
            rospy.logwarn("No table points could be backprojected from current observations.")
            return None

        table_pts = np.concatenate(all_table_pts, axis=0)
        if table_pts.shape[0] < int(self.min_table_points):
            rospy.logwarn(f"Too few table points for plane fit: {table_pts.shape[0]}")
            return None

        plane0, inliers = ransac_plane(
            table_pts,
            thresh=self.plane_ransac_thresh,
            iters=self.plane_ransac_iters,
            up=self.up_axis,
            min_inliers=max(600, self.min_table_points // 3),
            weight_power=self.plane_weight_power,
        )
        if plane0 is None or inliers is None or int(np.count_nonzero(inliers)) < 300:
            rospy.logwarn("Table plane RANSAC failed.")
            return None

        plane, plane_origin = fit_plane_svd(table_pts[inliers])
        n = normalize(plane[:3])
        d = float(plane[3])
        if float(np.dot(n, self.up_axis)) < 0.0:
            n = -n
            d = -d
            plane = np.array([n[0], n[1], n[2], d], dtype=np.float32)
        table_x, table_y, table_n = make_table_basis(n, self.preferred_table_x)
        return plane, plane_origin.astype(np.float32), table_x, table_y, table_n, table_pts[inliers]

    # ------------------------------------------------------------------
    # Point / projection helpers
    # ------------------------------------------------------------------

    def _backproject_mask(self, depth_m: np.ndarray, mask: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                          stride: int = 1) -> np.ndarray:
        ys, xs = np.where(mask)
        if ys.size == 0:
            return np.zeros((0, 3), dtype=np.float32)
        if stride > 1:
            sel = ((ys % stride) == 0) & ((xs % stride) == 0)
            ys = ys[sel]
            xs = xs[sel]
            if ys.size == 0:
                return np.zeros((0, 3), dtype=np.float32)
        Z = depth_m[ys, xs]
        good = np.isfinite(Z) & (Z > 0.05) & (Z < 5.0)
        ys = ys[good]
        xs = xs[good]
        Z = Z[good]
        if Z.size == 0:
            return np.zeros((0, 3), dtype=np.float32)
        X = (xs.astype(np.float32) - float(cx)) / float(fx) * Z.astype(np.float32)
        Y = (ys.astype(np.float32) - float(cy)) / float(fy) * Z.astype(np.float32)
        return np.stack([X, Y, Z.astype(np.float32)], axis=1)

    def _backproject_mask_with_pixels(self, depth_m: np.ndarray, mask: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ys, xs = np.where(mask)
        if ys.size == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
        Z = depth_m[ys, xs]
        good = np.isfinite(Z) & (Z > 0.05) & (Z < 5.0)
        ys = ys[good]
        xs = xs[good]
        Z = Z[good]
        if Z.size == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
        X = (xs.astype(np.float32) - float(cx)) / float(fx) * Z.astype(np.float32)
        Y = (ys.astype(np.float32) - float(cy)) / float(fy) * Z.astype(np.float32)
        pts = np.stack([X, Y, Z.astype(np.float32)], axis=1)
        return pts.astype(np.float32), xs.astype(np.int32), ys.astype(np.int32)

    def _fit_yaw_from_xy(self, pts_xy_centered: np.ndarray) -> Tuple[float, float]:
        pts = np.asarray(pts_xy_centered, dtype=np.float32)
        if pts.shape[0] < 6:
            return 0.0, 0.0
        hull = cv2.convexHull(pts.reshape(-1, 1, 2))
        try:
            rect = cv2.minAreaRect(hull)
            box = cv2.boxPoints(rect)
        except Exception:
            return 0.0, 0.0
        e0 = box[1] - box[0]
        e1 = box[2] - box[1]
        e = e1 if np.linalg.norm(e1) > np.linalg.norm(e0) else e0
        theta = angle_wrap_half_pi(float(np.arctan2(float(e[1]), float(e[0]))))
        widths = np.array(rect[1], dtype=np.float32)
        major = float(max(widths[0], widths[1]))
        minor = float(max(1e-6, min(widths[0], widths[1])))
        aspect = major / minor
        squareness = float(np.exp(-((aspect - 1.0) ** 2) / 0.15))
        conf = min(1.0, pts.shape[0] / 30.0) * (0.35 + 0.65 * squareness)
        return theta, conf

    def _estimate_layer_from_heights(self, h: np.ndarray) -> Tuple[int, float, float]:
        # Returns (layer, p05, p95). Uses a robust combination of top, middle, bottom height statistics.
        p05, p50, p95 = [float(x) for x in np.percentile(h, [5.0, 50.0, 95.0])]
        cands = np.arange(1, int(self.max_layers) + 1, dtype=np.float32)
        s = float(self.cube_size)
        e_top = np.abs(cands * s - p95)
        e_mid = np.abs((cands - 0.5) * s - p50)
        e_bot = np.abs((cands - 1.0) * s - p05)
        span = max(1e-6, p95 - p05)
        w_top = 1.8
        w_mid = 1.0
        w_bot = 0.9 if span > 0.30 * s else 0.45
        err = w_top * e_top + w_mid * e_mid + w_bot * e_bot
        best = int(np.argmin(err)) + 1
        best = int(np.clip(best, 1, int(self.max_layers)))
        return best, p05, p95


    def _border_score_for_mask(self, mask: np.ndarray, H: int, W: int) -> float:
        ys, xs = np.where(mask)
        if xs.size == 0:
            return 0.0
        margin = float(min(int(xs.min()), int(ys.min()), int(W - 1 - xs.max()), int(H - 1 - ys.max())))
        full_margin = max(4.0, float(self.border_full_score_margin_frac) * float(min(H, W)))
        return float(np.clip(margin / full_margin, 0.0, 1.0))

    def _head_on_score_for_instance(self, center_u: float, center_v: float, layer: int,
                                    plane_origin: np.ndarray, table_x: np.ndarray, table_y: np.ndarray,
                                    table_n: np.ndarray, cam_target_pos: np.ndarray) -> float:
        center_t = self._cube_center_target(center_u, center_v, layer, plane_origin, table_x, table_y, table_n)
        ray = cam_target_pos - center_t
        ray = normalize(ray)
        return float(np.clip(abs(float(np.dot(ray, table_n))), 0.0, 1.0))

    def _select_anchor_member(self, members: List[InstanceObservation]) -> InstanceObservation:
        def key(m: InstanceObservation):
            return (
                float(m.pose_anchor_score) + 0.55 * float(m.mask_fit_score),
                float(m.top_visible),
                float(m.border_score) + float(m.head_on_score),
                float(m.quality),
                int(m.support_points),
            )
        return max(members, key=key)

    def _build_dynamic_search(self, yaw_center: float, yaw_confidence: float,
                              border_score: float, head_on_score: float) -> Tuple[np.ndarray, float, float]:
        stable = (float(yaw_confidence) >= 0.28 and float(border_score) >= 0.45 and float(head_on_score) >= 0.35)
        center_scale = 1.0 if stable else 1.35
        if stable:
            coarse_ang = np.deg2rad(np.arange(-self.refine_yaw_search_deg, self.refine_yaw_search_deg + 1e-3,
                                              self.refine_yaw_coarse_deg, dtype=np.float32)) + float(yaw_center)
        else:
            coarse_ang = np.deg2rad(np.arange(-45.0, 45.0 + 1e-3,
                                              self.refine_yaw_coarse_deg, dtype=np.float32))
        coarse_ang = np.array([angle_wrap_half_pi(float(a)) for a in coarse_ang], dtype=np.float32)
        return coarse_ang, float(center_scale), 1.0 if stable else 1.45

    def _cube_center_target(self, center_u: float, center_v: float, layer: int,
                            plane_origin: np.ndarray, table_x: np.ndarray, table_y: np.ndarray, table_n: np.ndarray) -> np.ndarray:
        return plane_origin + center_u * table_x + center_v * table_y + ((float(layer) - 0.5) * self.cube_size) * table_n

    def _cube_rotation_target(self, yaw: float, table_x: np.ndarray, table_y: np.ndarray, table_n: np.ndarray) -> np.ndarray:
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        axis_x = normalize(c * table_x + s * table_y)
        axis_y = normalize(-s * table_x + c * table_y)
        return np.column_stack((axis_x, axis_y, table_n)).astype(np.float32)

    def _project_cube_hull(self, center_u: float, center_v: float, layer: int, yaw: float,
                           plane_origin: np.ndarray, table_x: np.ndarray, table_y: np.ndarray, table_n: np.ndarray,
                           obs: ViewObservation) -> Optional[np.ndarray]:
        center_t = self._cube_center_target(center_u, center_v, layer, plane_origin, table_x, table_y, table_n)
        R_cube = self._cube_rotation_target(yaw, table_x, table_y, table_n)
        corners_t = cube_corners(center_t.astype(np.float32), R_cube, self.cube_size)
        corners_cam = (corners_t - obs.t_target_cam[None, :]) @ obs.R_target_cam
        u, v, good = project_points(corners_cam, obs.fx, obs.fy, obs.cx, obs.cy)
        if int(np.count_nonzero(good)) < 8:
            return None
        pts2d = np.stack([u, v], axis=1).astype(np.float32)
        hull = cv2.convexHull(pts2d.reshape(-1, 1, 2))
        return hull[:, 0, :]

    def _mask_score_for_instance(self, inst: InstanceObservation, obs: ViewObservation, hull2d: Optional[np.ndarray]) -> Optional[float]:
        if hull2d is None or hull2d.shape[0] < 3:
            return None
        H, W = obs.H, obs.W
        pts = np.round(hull2d).astype(np.int32)
        mask_ys, mask_xs = np.where(inst.mask_bool)
        if mask_xs.size == 0:
            return None
        x0 = max(0, int(min(np.floor(np.min(pts[:, 0])) - 2, int(mask_xs.min()) - 2)))
        y0 = max(0, int(min(np.floor(np.min(pts[:, 1])) - 2, int(mask_ys.min()) - 2)))
        x1 = min(W, int(max(np.ceil(np.max(pts[:, 0])) + 3, int(mask_xs.max()) + 3)))
        y1 = min(H, int(max(np.ceil(np.max(pts[:, 1])) + 3, int(mask_ys.max()) + 3)))
        if x1 <= x0 or y1 <= y0:
            return None
        poly = pts.copy()
        poly[:, 0] -= x0
        poly[:, 1] -= y0
        fill = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        poly[:, 0] = np.clip(poly[:, 0], 0, fill.shape[1] - 1)
        poly[:, 1] = np.clip(poly[:, 1], 0, fill.shape[0] - 1)
        cv2.fillConvexPoly(fill, poly, 255)
        mask_crop = inst.mask_bool[y0:y1, x0:x1]
        inter = int(np.count_nonzero((fill > 0) & mask_crop))
        if inter <= 0:
            return 0.0
        area_fill = max(1, int(np.count_nonzero(fill > 0)))
        area_mask = max(1, int(np.count_nonzero(mask_crop)))
        union = max(1, int(np.count_nonzero((fill > 0) | mask_crop)))
        iou = float(inter) / float(union)
        precision = float(inter) / float(area_fill)
        recall = float(inter) / float(area_mask)
        return float(0.55 * iou + 0.20 * precision + 0.25 * recall)

    def _box_fit_score(self, pts_uvh: np.ndarray, center_u: float, center_v: float, layer: int, yaw: float) -> float:
        if pts_uvh.shape[0] == 0:
            return 0.0
        half = 0.5 * float(self.cube_size)
        z0 = (float(layer) - 0.5) * float(self.cube_size)
        dx = pts_uvh[:, 0] - float(center_u)
        dy = pts_uvh[:, 1] - float(center_v)
        dz = pts_uvh[:, 2] - float(z0)
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        qx = c * dx + s * dy
        qy = -s * dx + c * dy
        qz = dz
        dq = np.stack([np.abs(qx), np.abs(qy), np.abs(qz)], axis=1)
        outside = np.maximum(dq - half, 0.0)
        outside_pen = np.linalg.norm(outside, axis=1)
        surf_resid = np.min(np.abs(dq - half), axis=1)
        err = np.minimum(surf_resid + 2.5 * outside_pen, 0.05)
        score = 1.0 - float(np.mean(err) / 0.05)
        score += 0.10 * float(np.mean((outside_pen < 0.006).astype(np.float32)))
        return float(np.clip(score, 0.0, 1.2))

    def _pose_score(self, center_u: float, center_v: float, layer: int, yaw: float,
                    members: List[InstanceObservation], obs_by_name: Dict[str, ViewObservation],
                    plane_origin: np.ndarray, table_x: np.ndarray, table_y: np.ndarray, table_n: np.ndarray) -> float:
        if not members:
            return -1e9
        point_scores: List[float] = []
        point_weights: List[float] = []
        mask_scores: List[float] = []
        mask_weights: List[float] = []
        for mem in members:
            rel_w = max(0.15, 0.35 * float(mem.pose_anchor_score) + 0.30 * float(mem.border_score) + 0.35 * float(mem.head_on_score))
            point_scores.append(self._box_fit_score(mem.pts_uvh, center_u, center_v, layer, yaw))
            point_weights.append(rel_w)
            obs = obs_by_name.get(mem.view_name)
            if obs is not None:
                hull = self._project_cube_hull(center_u, center_v, layer, yaw, plane_origin, table_x, table_y, table_n, obs)
                ms = self._mask_score_for_instance(mem, obs, hull)
                if ms is not None:
                    mw = max(0.12, 0.20 + 0.25 * float(mem.top_visible) + 0.25 * float(mem.border_score) + 0.30 * float(mem.head_on_score) + 0.20 * float(mem.mask_fit_score))
                    mask_scores.append(ms)
                    mask_weights.append(mw)
        score = self.point_score_weight * weighted_mean(point_scores, point_weights, default=0.0)
        if mask_scores:
            score += self.mask_score_weight * weighted_mean(mask_scores, mask_weights, default=0.0)
        return float(score)

    def _build_layer_search_set(self, members: List[InstanceObservation]) -> List[int]:
        cand = set()
        if not members:
            return [1]
        layers = [int(m.layer) for m in members]
        mode = max(set(layers), key=layers.count)
        cand.add(mode)
        cand.add(int(np.clip(mode - 1, 1, self.max_layers)))
        cand.add(int(np.clip(mode + 1, 1, self.max_layers)))
        med = int(np.clip(round(float(np.median(layers))), 1, self.max_layers))
        cand.add(med)
        return sorted(int(x) for x in cand if 1 <= int(x) <= int(self.max_layers))

    # ------------------------------------------------------------------
    # Instance extraction
    # ------------------------------------------------------------------

    def _extract_instance_observations(self, obs: ViewObservation, plane_origin: np.ndarray,
                                       table_x: np.ndarray, table_y: np.ndarray, table_n: np.ndarray) -> List[InstanceObservation]:
        labels_img = obs.labels_img
        uniq = [int(x) for x in np.unique(labels_img) if int(x) > 0]
        out: List[InstanceObservation] = []

        cam_rel = obs.t_target_cam - plane_origin
        cam_u = float(np.dot(cam_rel, table_x))
        cam_v = float(np.dot(cam_rel, table_y))
        cam_target_pos = np.asarray(obs.t_target_cam, dtype=np.float32)

        for lid in uniq:
            mask = labels_img == int(lid)
            if int(np.count_nonzero(mask)) < int(self.min_mask_pixels):
                continue
            pts_cam, xs, ys = self._backproject_mask_with_pixels(obs.depth_m, mask, obs.fx, obs.fy, obs.cx, obs.cy)
            if pts_cam.shape[0] < int(self.min_instance_points):
                continue
            pts_target = transform_points(pts_cam, obs.R_target_cam, obs.t_target_cam)
            rel = pts_target - plane_origin[None, :]
            u = rel @ table_x
            v = rel @ table_y
            h = rel @ table_n
            valid = np.isfinite(h) & (h > float(self.min_cube_height) - 0.5 * self.cube_size) & (h < float(self.max_structure_height))
            if int(np.count_nonzero(valid)) < int(self.min_instance_points):
                continue
            u = u[valid].astype(np.float32)
            v = v[valid].astype(np.float32)
            h = h[valid].astype(np.float32)

            layer, p05, p95 = self._estimate_layer_from_heights(h)
            p50 = float(np.percentile(h, 50.0))
            top_band = h >= (p95 - float(self.top_band_margin_frac * self.cube_size))
            top_pts = np.stack([u[top_band], v[top_band]], axis=1).astype(np.float32)
            all_pts = np.stack([u, v], axis=1).astype(np.float32)

            top_visible = False
            if top_pts.shape[0] >= int(self.min_top_points):
                tw = float(np.max(top_pts[:, 0]) - np.min(top_pts[:, 0]))
                th = float(np.max(top_pts[:, 1]) - np.min(top_pts[:, 1]))
                if (tw * th) >= float(self.top_visible_area_frac * self.cube_size * self.cube_size):
                    top_visible = True

            if top_visible:
                ctr_top = np.median(top_pts, axis=0).astype(np.float32)
                ctr_all = np.median(all_pts, axis=0).astype(np.float32)
                center_xy = 0.75 * ctr_top + 0.25 * ctr_all
                yaw_init, yaw_conf = self._fit_yaw_from_xy(top_pts - center_xy[None, :])
                yaw_conf = float(np.clip(yaw_conf + 0.10, 0.0, 1.0))
            else:
                ctr_all = np.median(all_pts, axis=0).astype(np.float32)
                view_dir = np.array([ctr_all[0] - cam_u, ctr_all[1] - cam_v], dtype=np.float32)
                nrm = float(np.linalg.norm(view_dir))
                if nrm > 1e-6:
                    view_dir = view_dir / nrm
                    center_xy = ctr_all + float(self.side_center_correction_frac * self.cube_size) * view_dir
                else:
                    center_xy = ctr_all
                yaw_init, yaw_conf = self._fit_yaw_from_xy(all_pts - ctr_all[None, :])
                yaw_conf = float(np.clip(0.55 * yaw_conf, 0.0, 1.0))

            pts_uvh = np.stack([u, v, h], axis=1).astype(np.float32)
            if pts_uvh.shape[0] > int(self.max_points_per_instance):
                step = int(np.ceil(float(pts_uvh.shape[0]) / float(self.max_points_per_instance)))
                pts_uvh = pts_uvh[::step]

            center_u = float(center_xy[0])
            center_v = float(center_xy[1])
            yaw = float(angle_wrap_half_pi(yaw_init))
            border_score = self._border_score_for_mask(mask.astype(bool), obs.H, obs.W)
            head_on_score = self._head_on_score_for_instance(center_u, center_v, int(layer),
                                                             plane_origin, table_x, table_y, table_n,
                                                             cam_target_pos)
            yaw_conf = float(np.clip(yaw_conf * (0.30 + 0.35 * border_score + 0.35 * head_on_score), 0.0, 1.0))
            density_score = min(1.0, pts_uvh.shape[0] / 120.0)
            quality = float(np.clip(0.32 + 0.38 * density_score + 0.12 * float(top_visible) + 0.10 * border_score + 0.08 * head_on_score, 0.0, 1.15))
            pose_anchor_score = float(np.clip(0.25 + 0.22 * float(top_visible) + 0.22 * border_score + 0.18 * head_on_score + 0.18 * density_score, 0.0, 1.25))

            inst = InstanceObservation(
                view_name=obs.name,
                label_id=int(lid),
                layer=int(layer),
                center_u=center_u,
                center_v=center_v,
                yaw=yaw,
                yaw_confidence=float(yaw_conf),
                support_points=int(pts_uvh.shape[0]),
                top_height=float(p95),
                bottom_height=float(p05),
                top_visible=bool(top_visible),
                quality=quality,
                border_score=float(border_score),
                head_on_score=float(head_on_score),
                pose_anchor_score=float(pose_anchor_score),
                mask_fit_score=0.0,
                mask_bool=mask.astype(bool),
                pts_uvh=pts_uvh,
            )
            if self.refine_enable:
                inst = self._refine_single_instance(inst, obs, plane_origin, table_x, table_y, table_n)
            out.append(inst)

        return out

    def _refine_single_instance(self, inst: InstanceObservation, obs: ViewObservation,
                                plane_origin: np.ndarray, table_x: np.ndarray, table_y: np.ndarray, table_n: np.ndarray) -> InstanceObservation:
        members = [inst]
        base_u = float(inst.center_u)
        base_v = float(inst.center_v)
        base_yaw = float(inst.yaw)
        base_layer = int(inst.layer)
        best = (base_u, base_v, base_yaw, base_layer, self._pose_score(base_u, base_v, base_layer, base_yaw, members,
                                                                        {obs.name: obs}, plane_origin, table_x, table_y, table_n))

        coarse_ang, center_scale, yaw_scale = self._build_dynamic_search(base_yaw, inst.yaw_confidence,
                                                                         inst.border_score, inst.head_on_score)
        coarse_off = np.arange(-center_scale * self.refine_coarse_center_frac,
                               center_scale * self.refine_coarse_center_frac + 1e-6,
                               self.refine_coarse_step_frac, dtype=np.float32) * self.cube_size

        for du in coarse_off.tolist():
            for dv in coarse_off.tolist():
                for yaw in coarse_ang.tolist():
                    s = self._pose_score(base_u + float(du), base_v + float(dv), base_layer, float(yaw), members,
                                         {obs.name: obs}, plane_origin, table_x, table_y, table_n)
                    if s > best[4]:
                        best = (base_u + float(du), base_v + float(dv), float(yaw), base_layer, float(s))

        fine_off = np.arange(-center_scale * self.refine_fine_center_frac,
                             center_scale * self.refine_fine_center_frac + 1e-6,
                             self.refine_fine_step_frac, dtype=np.float32) * self.cube_size
        fine_ang = np.deg2rad(np.arange(-6.0 * yaw_scale, 6.0 * yaw_scale + 1e-3,
                                        self.refine_yaw_fine_deg, dtype=np.float32)) + best[2]
        fine_ang = np.array([angle_wrap_half_pi(float(a)) for a in fine_ang], dtype=np.float32)
        final_best = best
        for du in fine_off.tolist():
            for dv in fine_off.tolist():
                for yaw in fine_ang.tolist():
                    s = self._pose_score(best[0] + float(du), best[1] + float(dv), base_layer, float(yaw), members,
                                         {obs.name: obs}, plane_origin, table_x, table_y, table_n)
                    if s > final_best[4]:
                        final_best = (best[0] + float(du), best[1] + float(dv), float(yaw), base_layer, float(s))

        hull = self._project_cube_hull(float(final_best[0]), float(final_best[1]), base_layer,
                                       float(final_best[2]), plane_origin, table_x, table_y, table_n, obs)
        mask_fit = self._mask_score_for_instance(inst, obs, hull)
        mask_fit = float(mask_fit) if mask_fit is not None else 0.0
        new_quality = float(np.clip(0.55 * float(inst.quality) + 0.45 * float(final_best[4]), 0.0, 1.50))
        new_anchor = float(np.clip(0.55 * float(inst.pose_anchor_score) + 0.25 * float(mask_fit) + 0.10 * float(inst.border_score) + 0.10 * float(inst.head_on_score), 0.0, 1.50))
        new_yaw_conf = float(np.clip(max(float(inst.yaw_confidence), 0.55 * float(mask_fit)), 0.0, 1.0))

        return InstanceObservation(
            view_name=inst.view_name,
            label_id=inst.label_id,
            layer=inst.layer,
            center_u=float(final_best[0]),
            center_v=float(final_best[1]),
            yaw=float(angle_wrap_half_pi(final_best[2])),
            yaw_confidence=new_yaw_conf,
            support_points=int(inst.support_points),
            top_height=float(inst.top_height),
            bottom_height=float(inst.bottom_height),
            top_visible=bool(inst.top_visible),
            quality=new_quality,
            border_score=float(inst.border_score),
            head_on_score=float(inst.head_on_score),
            pose_anchor_score=new_anchor,
            mask_fit_score=mask_fit,
            mask_bool=inst.mask_bool,
            pts_uvh=inst.pts_uvh,
        )

    # ------------------------------------------------------------------
    # Matching / fusion
    # ------------------------------------------------------------------

    def _select_reference_view(self, per_view_instances: Dict[str, List[InstanceObservation]]) -> str:
        choices = []
        for name, arr in per_view_instances.items():
            if not arr:
                continue
            count = len(arr)
            qual = float(np.sum([x.quality + 0.45 * x.pose_anchor_score + 0.35 * x.mask_fit_score for x in arr]))
            top_vis = int(np.sum([1 for x in arr if x.top_visible]))
            support = int(np.sum([x.support_points for x in arr]))
            choices.append((count, qual, top_vis, support, name))
        if not choices:
            return sorted(per_view_instances.keys())[0]
        choices.sort(key=lambda t: (t[0], t[1], t[2], t[3], t[4]), reverse=True)
        return str(choices[0][4])

    def _hungarian_rect(self, cost: np.ndarray) -> np.ndarray:
        # Returns assignment for rows -> cols. Assumes n_rows <= n_cols.
        n, m = cost.shape
        u = np.zeros(n + 1, dtype=np.float64)
        v = np.zeros(m + 1, dtype=np.float64)
        p = np.zeros(m + 1, dtype=np.int32)
        way = np.zeros(m + 1, dtype=np.int32)
        for i in range(1, n + 1):
            p[0] = i
            j0 = 0
            minv = np.full(m + 1, np.inf, dtype=np.float64)
            used = np.zeros(m + 1, dtype=bool)
            while True:
                used[j0] = True
                i0 = p[j0]
                delta = np.inf
                j1 = 0
                for j in range(1, m + 1):
                    if used[j]:
                        continue
                    cur = float(cost[i0 - 1, j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
                for j in range(0, m + 1):
                    if used[j]:
                        u[p[j]] += delta
                        v[j] -= delta
                    else:
                        minv[j] -= delta
                j0 = j1
                if p[j0] == 0:
                    break
            while True:
                j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
                if j0 == 0:
                    break
        ans = -np.ones((n,), dtype=np.int32)
        for j in range(1, m + 1):
            if p[j] != 0:
                ans[p[j] - 1] = j - 1
        return ans

    def _attach_view_instances_to_groups(self, groups: List[FusedCube], instances: List[InstanceObservation]) -> None:
        if not groups or not instances:
            return
        s = float(self.cube_size)
        max_dist = float(self.cross_view_match_dist_frac * s)
        big = 1e6
        n_rows = len(instances)
        n_cols = len(groups)
        if n_rows > n_cols:
            # Reference-view count prior: never create more groups than reference. Match only the best subset.
            # Keep the strongest rows first.
            instances = sorted(instances, key=lambda x: (x.quality, x.support_points), reverse=True)[:n_cols]
            n_rows = len(instances)
        cost = np.full((n_rows, n_cols), big, dtype=np.float64)
        for i, inst in enumerate(instances):
            for j, grp in enumerate(groups):
                dist = float(np.hypot(inst.center_u - grp.center_u, inst.center_v - grp.center_v))
                if dist > max_dist:
                    continue
                layer_diff = abs(int(inst.layer) - int(grp.layer))
                if layer_diff > int(self.max_layer_diff_for_match):
                    continue
                yaw_diff = abs(angle_wrap_half_pi(float(inst.yaw) - float(grp.yaw)))
                yaw_pen = (yaw_diff / (0.25 * np.pi)) if grp.yaw_confidence > 0.15 and inst.yaw_confidence > 0.15 else 0.0
                top_bonus = -0.10 if (inst.top_visible and any(m.top_visible for m in grp.members)) else 0.0
                cost[i, j] = (dist / s) + 0.45 * float(layer_diff) + 0.10 * float(yaw_pen) + top_bonus

        assign = self._hungarian_rect(cost)
        for i in range(n_rows):
            j = int(assign[i])
            if j < 0:
                continue
            c = float(cost[i, j])
            if c >= 1.25 or c >= big * 0.5:
                continue
            inst = instances[i]
            grp = groups[j]
            grp.members.append(inst)
            # Re-anchor the group to the most reliable view, which is important for cubes close to a camera.
            anchor = self._select_anchor_member(grp.members)
            grp.center_u = float(anchor.center_u)
            grp.center_v = float(anchor.center_v)
            layer_votes = [m.layer for m in grp.members]
            grp.layer = int(max(set(layer_votes), key=layer_votes.count))
            grp.yaw = float(anchor.yaw)
            grp.yaw_confidence = float(anchor.yaw_confidence)
            grp.support_points = int(sum(m.support_points for m in grp.members))
            grp.quality = float(weighted_mean([m.quality for m in grp.members],
                                              [max(0.10, m.pose_anchor_score + 0.25 * m.mask_fit_score) for m in grp.members],
                                              default=float(anchor.quality)))

    def _joint_refine_group_pose(self, group: FusedCube, obs_by_name: Dict[str, ViewObservation],
                                 plane_origin: np.ndarray, table_x: np.ndarray, table_y: np.ndarray, table_n: np.ndarray) -> FusedCube:
        members = list(group.members)
        if not members:
            return group
        anchor = self._select_anchor_member(members) if self.anchor_use_best_member else None
        base_u = float(anchor.center_u if anchor is not None else group.center_u)
        base_v = float(anchor.center_v if anchor is not None else group.center_v)
        base_yaw = float(anchor.yaw if anchor is not None else group.yaw)
        base_yaw_conf = float(anchor.yaw_confidence if anchor is not None else group.yaw_confidence)
        base_border = float(anchor.border_score if anchor is not None else 1.0)
        base_head_on = float(anchor.head_on_score if anchor is not None else 1.0)
        layer_set = self._build_layer_search_set(members)
        mode_layer = int(max(set([m.layer for m in members]), key=[m.layer for m in members].count))
        base_score = self._pose_score(base_u, base_v, int(mode_layer), base_yaw, members, obs_by_name,
                                      plane_origin, table_x, table_y, table_n)
        best = (base_u, base_v, base_yaw, int(mode_layer), base_score)

        coarse_ang, center_scale, yaw_scale = self._build_dynamic_search(base_yaw, base_yaw_conf,
                                                                         base_border, base_head_on)
        coarse_off = np.arange(-center_scale * self.refine_coarse_center_frac,
                               center_scale * self.refine_coarse_center_frac + 1e-6,
                               self.refine_coarse_step_frac, dtype=np.float32) * self.cube_size

        for layer in layer_set:
            for du in coarse_off.tolist():
                for dv in coarse_off.tolist():
                    for yaw in coarse_ang.tolist():
                        s = self._pose_score(base_u + float(du), base_v + float(dv), int(layer), float(yaw), members,
                                             obs_by_name, plane_origin, table_x, table_y, table_n)
                        if s > best[4]:
                            best = (base_u + float(du), base_v + float(dv), float(yaw), int(layer), float(s))

        fine_off = np.arange(-center_scale * self.refine_fine_center_frac,
                             center_scale * self.refine_fine_center_frac + 1e-6,
                             self.refine_fine_step_frac, dtype=np.float32) * self.cube_size
        fine_ang = np.deg2rad(np.arange(-6.0 * yaw_scale, 6.0 * yaw_scale + 1e-3,
                                        self.refine_yaw_fine_deg, dtype=np.float32)) + best[2]
        fine_ang = np.array([angle_wrap_half_pi(float(a)) for a in fine_ang], dtype=np.float32)
        final_best = best
        for du in fine_off.tolist():
            for dv in fine_off.tolist():
                for yaw in fine_ang.tolist():
                    s = self._pose_score(best[0] + float(du), best[1] + float(dv), int(best[3]), float(yaw), members,
                                         obs_by_name, plane_origin, table_x, table_y, table_n)
                    if s > final_best[4]:
                        final_best = (best[0] + float(du), best[1] + float(dv), float(yaw), int(best[3]), float(s))

        return FusedCube(
            layer=int(final_best[3]),
            center_u=float(final_best[0]),
            center_v=float(final_best[1]),
            yaw=float(angle_wrap_half_pi(final_best[2])),
            yaw_confidence=float(weighted_mean([m.yaw_confidence for m in members],
                                               [max(0.10, m.pose_anchor_score + 0.30 * m.mask_fit_score) for m in members],
                                               default=base_yaw_conf)),
            support_points=int(group.support_points),
            quality=float(final_best[4]),
            members=members,
        )

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------

    def _build_outputs(self, cubes: List[FusedCube], plane_origin: np.ndarray,
                       table_x: np.ndarray, table_y: np.ndarray, table_n: np.ndarray,
                       stamp: rospy.Time) -> Tuple[PoseArray, MarkerArray, CubePredictionArray, str]:
        pa = PoseArray()
        pa.header = Header(frame_id=self.target_frame, stamp=stamp)

        ma = MarkerArray()
        clear = Marker()
        clear.header = Header(frame_id=self.target_frame, stamp=stamp)
        clear.action = Marker.DELETEALL if hasattr(Marker, "DELETEALL") else 3
        ma.markers.append(clear)
        mid = 0
        prediction_array = CubePredictionArray()
        prediction_array.header = Header(frame_id=self.target_frame, stamp=stamp)
        prediction_json_items: List[Dict[str, object]] = []

        for i, cube in enumerate(cubes):
            center_t = self._cube_center_target(cube.center_u, cube.center_v, cube.layer, plane_origin, table_x, table_y, table_n)
            R_cube = self._cube_rotation_target(cube.yaw, table_x, table_y, table_n)
            q = rotmat_to_quat(R_cube)

            pose = Pose()
            pose.position.x = float(center_t[0])
            pose.position.y = float(center_t[1])
            pose.position.z = float(center_t[2])
            pose.orientation = q
            pa.poses.append(pose)
            l1 = int(cube.layer) == 1
            l2 = int(cube.layer) == 2
            l3 = int(cube.layer) == 3

            pred = CubePrediction()
            pred.id = int(i)
            pred.pose = pose
            pred.layer = int(cube.layer)
            pred.l1 = bool(l1)
            pred.l2 = bool(l2)
            pred.l3 = bool(l3)
            pred.quality = float(cube.quality)
            prediction_array.cubes.append(pred)
            prediction_json_items.append({
                "id": int(i),
                "layer": int(cube.layer),
                "l1": bool(l1),
                "l2": bool(l2),
                "l3": bool(l3),
                "quality": float(cube.quality),
                "position": {
                    "x": float(center_t[0]),
                    "y": float(center_t[1]),
                    "z": float(center_t[2]),
                },
                "orientation": {
                    "x": float(q.x),
                    "y": float(q.y),
                    "z": float(q.z),
                    "w": float(q.w),
                },
            })

            col = color_for_index(i)
            mr, mg, mb = float(col[2]) / 255.0, float(col[1]) / 255.0, float(col[0]) / 255.0
            m = Marker()
            m.header = Header(frame_id=self.target_frame, stamp=stamp)
            m.ns = "cubes"
            m.id = mid
            mid += 1
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose = Pose()
            m.pose.position.x = pose.position.x
            m.pose.position.y = pose.position.y
            m.pose.position.z = pose.position.z
            m.pose.orientation = q
            m.scale.x = self.cube_size
            m.scale.y = self.cube_size
            m.scale.z = self.cube_size
            m.color.r, m.color.g, m.color.b, m.color.a = (mr, mg, mb, 0.55)
            ma.markers.append(m)

            t = Marker()
            t.header = Header(frame_id=self.target_frame, stamp=stamp)
            t.ns = "cube_text"
            t.id = mid
            mid += 1
            t.type = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            t.pose = Pose()
            t.pose.position.x = pose.position.x
            t.pose.position.y = pose.position.y
            t.pose.position.z = pose.position.z + 0.06
            t.pose.orientation = q
            t.scale.z = 0.04
            t.color.r, t.color.g, t.color.b, t.color.a = (mr, mg, mb, 1.0)
            t.text = f"{i}/L{cube.layer}"
            ma.markers.append(t)

        prediction_json = json.dumps({
            "frame_id": self.target_frame,
            "stamp": float(stamp.to_sec()),
            "count": int(len(prediction_json_items)),
            "cubes": prediction_json_items,
        }, sort_keys=True)
        return pa, ma, prediction_array, prediction_json

    def _publish_empty(self, stamp: rospy.Time) -> None:
        pa = PoseArray()
        pa.header = Header(frame_id=self.target_frame, stamp=stamp)
        self.pose_pub.publish(pa)
        ma = MarkerArray()
        clear = Marker()
        clear.header = Header(frame_id=self.target_frame, stamp=stamp)
        clear.action = Marker.DELETEALL if hasattr(Marker, 'DELETEALL') else 3
        ma.markers.append(clear)
        self.marker_pub.publish(ma)
        self.count_pub.publish(Int32(data=0))
        prediction_array = CubePredictionArray()
        prediction_array.header = Header(frame_id=self.target_frame, stamp=stamp)
        self.prediction_pub.publish(prediction_array)
        self.prediction_json_pub.publish(String(data=json.dumps({
            "frame_id": self.target_frame,
            "stamp": float(stamp.to_sec()),
            "count": 0,
            "cubes": [],
        }, sort_keys=True)))

    # ------------------------------------------------------------------
    # Debug images
    # ------------------------------------------------------------------

    def _publish_debug_topdown(self, cubes: List[FusedCube], all_cube_xy: Optional[np.ndarray]) -> None:
        if not self.publish_debug:
            return
        if cubes:
            uv = np.array([[c.center_u, c.center_v] for c in cubes], dtype=np.float32)
        elif all_cube_xy is not None and all_cube_xy.shape[0] > 0:
            uv = all_cube_xy.astype(np.float32)
        else:
            uv = np.zeros((0, 2), dtype=np.float32)

        if uv.shape[0] == 0:
            img = np.zeros((400, 400, 3), dtype=np.uint8)
            self.debug_topdown_pub.publish(self.bridge.cv2_to_imgmsg(img, "bgr8"))
            return

        pad = 2.0 * self.cube_size
        u_min = float(np.min(uv[:, 0])) - pad
        u_max = float(np.max(uv[:, 0])) + pad
        v_min = float(np.min(uv[:, 1])) - pad
        v_max = float(np.max(uv[:, 1])) + pad
        scale = float(self.debug_scale) / max(1e-6, 0.003)
        W = max(320, int(np.ceil((u_max - u_min) * scale)))
        H = max(320, int(np.ceil((v_max - v_min) * scale)))
        img = np.zeros((H, W, 3), dtype=np.uint8)

        for i, cube in enumerate(cubes):
            col = color_for_index(i)
            c = float(np.cos(cube.yaw))
            s = float(np.sin(cube.yaw))
            ax = np.array([c, s], dtype=np.float32)
            ay = np.array([-s, c], dtype=np.float32)
            half = 0.5 * self.cube_size
            ctr = np.array([cube.center_u, cube.center_v], dtype=np.float32)
            corners = np.stack([
                ctr - half * ax - half * ay,
                ctr + half * ax - half * ay,
                ctr + half * ax + half * ay,
                ctr - half * ax + half * ay,
            ], axis=0)
            pts2d = []
            for uu, vv in corners.tolist():
                x = int(round((float(uu) - u_min) * scale))
                y = int(round((v_max - float(vv)) * scale))
                pts2d.append([x, y])
            pts2d = np.asarray(pts2d, dtype=np.int32)
            cv2.polylines(img, [pts2d], True, col, 2, cv2.LINE_AA)
            cx = int(round((cube.center_u - u_min) * scale))
            cy = int(round((v_max - cube.center_v) * scale))
            cv2.circle(img, (cx, cy), 3, col, -1, cv2.LINE_AA)
            cv2.putText(img, f"{i}:L{cube.layer}", (cx + 4, max(12, cy - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2, cv2.LINE_AA)
        self.debug_topdown_pub.publish(self.bridge.cv2_to_imgmsg(img, "bgr8"))

    def _publish_debug_overlays(self, observations: List[ViewObservation], cubes: List[FusedCube],
                                plane_origin: np.ndarray, table_x: np.ndarray, table_y: np.ndarray, table_n: np.ndarray) -> None:
        if not self.publish_debug:
            return
        for obs in observations:
            pub = self.view_publishers.get(obs.name, None)
            if pub is None:
                continue
            if obs.rgb_bgr is not None:
                img = obs.rgb_bgr.copy()
            else:
                img = np.zeros((obs.H, obs.W, 3), dtype=np.uint8)
                img[obs.cube_mask] = (80, 80, 80)
                img[obs.table_mask] = (25, 25, 25)

            if self.draw_projected_overlays:
                for i, cube in enumerate(cubes):
                    col = color_for_index(i)
                    center_t = self._cube_center_target(cube.center_u, cube.center_v, cube.layer, plane_origin, table_x, table_y, table_n)
                    R_cube = self._cube_rotation_target(cube.yaw, table_x, table_y, table_n)
                    corners_t = cube_corners(center_t.astype(np.float32), R_cube, self.cube_size)
                    corners_cam = (corners_t - obs.t_target_cam[None, :]) @ obs.R_target_cam
                    u, v, good = project_points(corners_cam, obs.fx, obs.fy, obs.cx, obs.cy)
                    if int(np.count_nonzero(good)) < 8:
                        continue
                    pts2d = np.stack([u, v], axis=1).astype(np.int32)
                    edges = [
                        (0, 1), (1, 2), (2, 3), (3, 0),
                        (4, 5), (5, 6), (6, 7), (7, 4),
                        (0, 4), (1, 5), (2, 6), (3, 7),
                    ]
                    for a, b in edges:
                        cv2.line(img, tuple(pts2d[a]), tuple(pts2d[b]), col, 2, cv2.LINE_AA)
                    tx = int(np.mean(pts2d[:, 0]))
                    ty = int(np.min(pts2d[:, 1])) - 6
                    cv2.putText(img, f"{i}/L{cube.layer}", (tx, max(12, ty)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
            pub.publish(self.bridge.cv2_to_imgmsg(img, "bgr8"))


# =============================================================================
# Entry point
# =============================================================================


def main() -> None:
    node = MultiViewCubeInstancePoseFromSAMTopics()
    rospy.spin()


if __name__ == "__main__":
    main()
