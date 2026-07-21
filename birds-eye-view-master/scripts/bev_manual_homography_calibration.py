#!/usr/bin/env python3
"""
Manual multi-camera BEV homography calibration and feather blending.

Purpose
-------
Given:
  - raw/undistorted front, left, right images
  - the already-known front raw -> BEV homography H_front_to_bev
  - a front BEV reference image/canvas

This script lets you manually click ground-plane correspondences between:
  - left raw  <-> front raw
  - right raw <-> front raw

Then it computes:
  H_left_to_front, H_right_to_front
  H_left_to_bev  = H_front_to_bev @ H_left_to_front
  H_right_to_bev = H_front_to_bev @ H_right_to_front

At runtime, use H_front_to_bev, H_left_to_bev, H_right_to_bev to warp segmented masks
or probability maps into the same BEV canvas, then feather-blend them.

IMPORTANT
---------
1. Click only points on the same physical ground plane: ChArUco/ArUco corners, tape-grid
   intersections, lane markings, etc. Do not click vertical objects or rover body points.
2. The images used here must have the same coordinate frame as runtime segmentation masks:
   same undistortion, same resolution, same crop, same resize, same padding.
3. If the segmentation model outputs resized masks, resize them back to the raw camera image
   size before applying these homographies, or scale the homographies accordingly.

Dependencies
------------
  pip install opencv-python numpy

Examples
--------
Calibrate:
  python bev_manual_homography_calibration.py calibrate \
    --front front.png --left left.png --right right.png \
    --front-bev front_bev.png \
    --front-H H_front_to_bev.npy \
    --out homographies_bev.json

Blend segmentation probability/binary masks:
  python bev_manual_homography_calibration.py blend \
    --calib homographies_bev.json \
    --front-seg front_mask.png --left-seg left_mask.png --right-seg right_mask.png \
    --out final_bev_lane.png --debug-out debug_blend.png

Accepted H formats
------------------
.npy: 3x3 numpy array
.json: either [[...],[...],[...]] or {"H_front_to_bev": [[...]]}
.txt/.csv: 3 rows x 3 cols, whitespace or comma separated
"""

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ----------------------------- I/O helpers -----------------------------


def read_image(path: str, flags=cv2.IMREAD_UNCHANGED) -> np.ndarray:
    img = cv2.imread(path, flags)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def load_homography(path: str, preferred_key: Optional[str] = None) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        H = np.load(path)
    elif ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            key = preferred_key if preferred_key and preferred_key in data else None
            if key is None:
                for candidate in [
                    "H_front_to_bev",
                    "front_to_bev",
                    "H",
                    "homography",
                ]:
                    if candidate in data:
                        key = candidate
                        break
            if key is None:
                raise KeyError(
                    f"JSON homography file {path} is a dict but no known key was found. "
                    f"Expected one of: H_front_to_bev, front_to_bev, H, homography"
                )
            H = np.array(data[key], dtype=np.float64)
        else:
            H = np.array(data, dtype=np.float64)
    elif ext in [".txt", ".csv"]:
        text = open(path, "r", encoding="utf-8").read().strip()
        rows = []
        for line in text.splitlines():
            line = line.replace(",", " ")
            vals = [float(x) for x in line.split()]
            if vals:
                rows.append(vals)
        H = np.array(rows, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported homography format: {path}")

    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError(f"Homography from {path} must be 3x3, got {H.shape}")
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def save_calibration_json(
    path: str,
    H_front_to_bev: np.ndarray,
    H_left_to_front: np.ndarray,
    H_right_to_front: np.ndarray,
    H_left_to_bev: np.ndarray,
    H_right_to_bev: np.ndarray,
    front_size_wh: Tuple[int, int],
    left_size_wh: Tuple[int, int],
    right_size_wh: Tuple[int, int],
    bev_size_wh: Tuple[int, int],
    points_left_side: List[Tuple[float, float]],
    points_left_front: List[Tuple[float, float]],
    points_right_side: List[Tuple[float, float]],
    points_right_front: List[Tuple[float, float]],
    reproj_left: Dict,
    reproj_right: Dict,
):
    data = {
        "description": "Manual ground-plane homography calibration for front/left/right camera BEV stitching.",
        "coordinate_warning": "Runtime images/masks must have the same undistorted resolution/crop/resize as calibration images.",
        "image_sizes_wh": {
            "front_raw": list(front_size_wh),
            "left_raw": list(left_size_wh),
            "right_raw": list(right_size_wh),
            "bev_canvas": list(bev_size_wh),
        },
        "H_front_to_bev": H_front_to_bev.tolist(),
        "H_left_to_front": H_left_to_front.tolist(),
        "H_right_to_front": H_right_to_front.tolist(),
        "H_left_to_bev": H_left_to_bev.tolist(),
        "H_right_to_bev": H_right_to_bev.tolist(),
        "manual_points": {
            "left_raw_points": points_left_side,
            "left_matching_front_raw_points": points_left_front,
            "right_raw_points": points_right_side,
            "right_matching_front_raw_points": points_right_front,
        },
        "reprojection_report_px_in_front_raw_frame": {
            "left_to_front": reproj_left,
            "right_to_front": reproj_right,
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"[SAVED] {path}")


def load_calibration_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for key in ["H_front_to_bev", "H_left_to_bev", "H_right_to_bev"]:
        if key not in data:
            raise KeyError(f"Calibration JSON missing key: {key}")
        data[key] = np.array(data[key], dtype=np.float64)
    return data


# ----------------------- Manual point picking UI -----------------------


@dataclass
class PickerState:
    side_name: str
    front_img: np.ndarray
    side_img: np.ndarray
    canvas: np.ndarray
    scale: float
    split_x: int
    front_points: List[Tuple[float, float]]
    side_points: List[Tuple[float, float]]
    pending_side: Optional[Tuple[float, float]] = None
    pending_front: Optional[Tuple[float, float]] = None
    mouse_pos: Optional[Tuple[int, int]] = None


def to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.copy()


def build_pair_canvas(front_img: np.ndarray, side_img: np.ndarray, max_display_width: int = 1600) -> Tuple[np.ndarray, float, int]:
    front_bgr = to_bgr(front_img)
    side_bgr = to_bgr(side_img)

    h = max(front_bgr.shape[0], side_bgr.shape[0])
    w = front_bgr.shape[1] + side_bgr.shape[1]
    scale = min(1.0, max_display_width / float(w))

    def resize_keep(img):
        if scale == 1.0:
            return img
        return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    front_rs = resize_keep(front_bgr)
    side_rs = resize_keep(side_bgr)
    h_rs = max(front_rs.shape[0], side_rs.shape[0])
    w_rs = front_rs.shape[1] + side_rs.shape[1]
    canvas = np.zeros((h_rs + 70, w_rs, 3), dtype=np.uint8)
    canvas[: front_rs.shape[0], : front_rs.shape[1]] = front_rs
    canvas[: side_rs.shape[0], front_rs.shape[1] : front_rs.shape[1] + side_rs.shape[1]] = side_rs
    split_x = front_rs.shape[1]
    return canvas, scale, split_x


def draw_picker_state(state: PickerState) -> np.ndarray:
    out = state.canvas.copy()
    h, w = out.shape[:2]
    split_x = state.split_x
    scale = state.scale

    # Divider and bottom instruction panel
    cv2.line(out, (split_x, 0), (split_x, h), (0, 255, 255), 2)
    cv2.rectangle(out, (0, h - 70), (w, h), (25, 25, 25), -1)

    instructions = [
        f"{state.side_name.upper()} calibration: click a SIDE point, then its matching FRONT point. Ground-plane only.",
        "Keys: u=undo pair, c=clear pending, f=finish, q/ESC=quit, s=save screenshot",
    ]
    cv2.putText(out, instructions[0], (10, h - 43), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, instructions[1], (10, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 255, 200), 1, cv2.LINE_AA)
    cv2.putText(out, "FRONT RAW", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, f"{state.side_name.upper()} RAW", (split_x + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

    # Draw completed pairs
    for i, (sp, fp) in enumerate(zip(state.side_points, state.front_points), start=1):
        fx, fy = int(round(fp[0] * scale)), int(round(fp[1] * scale))
        sx, sy = int(round(sp[0] * scale)) + split_x, int(round(sp[1] * scale))
        color = tuple(int(c) for c in np.random.default_rng(i).integers(80, 255, size=3))
        cv2.circle(out, (fx, fy), 5, color, -1, cv2.LINE_AA)
        cv2.circle(out, (sx, sy), 5, color, -1, cv2.LINE_AA)
        cv2.line(out, (fx, fy), (sx, sy), color, 1, cv2.LINE_AA)
        cv2.putText(out, str(i), (fx + 7, fy - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        cv2.putText(out, str(i), (sx + 7, sy - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # Draw pending clicks
    if state.pending_side is not None:
        sx = int(round(state.pending_side[0] * scale)) + split_x
        sy = int(round(state.pending_side[1] * scale))
        cv2.circle(out, (sx, sy), 7, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "pending side", (sx + 10, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    if state.pending_front is not None:
        fx = int(round(state.pending_front[0] * scale))
        fy = int(round(state.pending_front[1] * scale))
        cv2.circle(out, (fx, fy), 7, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "pending front", (fx + 10, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

    cv2.putText(
        out,
        f"Completed pairs: {len(state.front_points)}   Pending: "
        f"side={state.pending_side is not None}, front={state.pending_front is not None}",
        (max(10, w - 560), h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 220, 120),
        1,
        cv2.LINE_AA,
    )
    return out


def picker_mouse_callback(event, x, y, flags, param):
    state: PickerState = param
    state.mouse_pos = (x, y)
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    # Ignore clicks in instruction area
    if y >= state.canvas.shape[0] - 70:
        return

    if x < state.split_x:
        # clicked front image
        fp = (float(x) / state.scale, float(y) / state.scale)
        state.pending_front = fp
        print(f"  pending FRONT point: {fp}")
    else:
        sp = (float(x - state.split_x) / state.scale, float(y) / state.scale)
        state.pending_side = sp
        print(f"  pending {state.side_name.upper()} point: {sp}")

    # Once both pending points exist, commit as one pair.
    if state.pending_side is not None and state.pending_front is not None:
        state.side_points.append(state.pending_side)
        state.front_points.append(state.pending_front)
        print(
            f"  committed pair #{len(state.front_points)}: "
            f"{state.side_name}=({state.pending_side[0]:.2f}, {state.pending_side[1]:.2f}) -> "
            f"front=({state.pending_front[0]:.2f}, {state.pending_front[1]:.2f})"
        )
        state.pending_side = None
        state.pending_front = None


def manual_pick_pairs(
    front_img: np.ndarray,
    side_img: np.ndarray,
    side_name: str,
    max_display_width: int = 1600,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    canvas, scale, split_x = build_pair_canvas(front_img, side_img, max_display_width=max_display_width)
    state = PickerState(
        side_name=side_name,
        front_img=front_img,
        side_img=side_img,
        canvas=canvas,
        scale=scale,
        split_x=split_x,
        front_points=[],
        side_points=[],
    )
    window = f"Manual correspondences: {side_name} -> front"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, picker_mouse_callback, state)

    print("\n" + "=" * 80)
    print(f"Manual picking for {side_name.upper()} -> FRONT")
    print("Click a point in the SIDE image and the matching point in the FRONT image.")
    print("Order within a pair does not matter; when both are clicked, the pair is committed.")
    print("Use only ground-plane points. Recommended: ChArUco/ArUco corners lying flat on ground.")
    print("Need at least 4 pairs; 8-20 well-spread pairs is better.")
    print("Keys: u undo last pair | c clear pending | f finish | q/ESC quit")
    print("=" * 80)

    while True:
        display = draw_picker_state(state)
        cv2.imshow(window, display)
        key = cv2.waitKey(20) & 0xFF
        if key in [ord("q"), 27]:
            cv2.destroyWindow(window)
            raise KeyboardInterrupt("User quit manual picking.")
        elif key == ord("u"):
            if state.front_points:
                fp = state.front_points.pop()
                sp = state.side_points.pop()
                print(f"  undone last pair: side={sp}, front={fp}")
        elif key == ord("c"):
            state.pending_front = None
            state.pending_side = None
            print("  cleared pending clicks")
        elif key == ord("s"):
            out_name = f"debug_picker_{side_name}.png"
            cv2.imwrite(out_name, display)
            print(f"  screenshot saved: {out_name}")
        elif key == ord("f"):
            if len(state.front_points) < 4:
                print("Need at least 4 completed pairs before finishing.")
            else:
                break

    cv2.destroyWindow(window)
    return state.side_points, state.front_points


# ------------------------- Homography estimation -------------------------


def reprojection_report(H: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray) -> Dict:
    src = src_pts.reshape(-1, 1, 2).astype(np.float64)
    proj = cv2.perspectiveTransform(src, H).reshape(-1, 2)
    err = np.linalg.norm(proj - dst_pts, axis=1)
    return {
        "count": int(len(err)),
        "mean": float(np.mean(err)),
        "median": float(np.median(err)),
        "rms": float(np.sqrt(np.mean(err ** 2))),
        "max": float(np.max(err)),
        "per_point_errors": [float(x) for x in err],
    }


def compute_side_to_front_homography(
    side_points: List[Tuple[float, float]],
    front_points: List[Tuple[float, float]],
    ransac_thresh_px: float = 3.0,
    name: str = "side",
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    if len(side_points) != len(front_points):
        raise ValueError("side_points and front_points must have same length")
    if len(side_points) < 4:
        raise ValueError("Need at least 4 correspondences")

    src = np.array(side_points, dtype=np.float64)  # side raw
    dst = np.array(front_points, dtype=np.float64)  # front raw

    method = cv2.RANSAC if len(src) >= 5 else 0
    H, inlier_mask = cv2.findHomography(src, dst, method, ransacReprojThreshold=ransac_thresh_px)
    if H is None:
        raise RuntimeError(f"cv2.findHomography failed for {name}")
    H = H / H[2, 2]
    inlier_mask = inlier_mask.reshape(-1).astype(bool) if inlier_mask is not None else np.ones(len(src), dtype=bool)

    report_all = reprojection_report(H, src, dst)
    report_inliers = reprojection_report(H, src[inlier_mask], dst[inlier_mask]) if np.any(inlier_mask) else {}
    report = {
        "ransac_threshold_px": float(ransac_thresh_px),
        "num_points": int(len(src)),
        "num_inliers": int(np.sum(inlier_mask)),
        "inlier_indices_0_based": [int(i) for i, ok in enumerate(inlier_mask) if ok],
        "all_points": report_all,
        "inliers_only": report_inliers,
    }
    return H, inlier_mask, report


# --------------------------- Warping/blending ---------------------------


def normalize_mask_to_float(mask: np.ndarray) -> np.ndarray:
    """Return HxW float32 in [0, 1]. Supports grayscale, RGB, RGBA."""
    if mask.ndim == 3:
        # If RGB mask, convert to grayscale. If semantic color labels, adapt externally.
        if mask.shape[2] == 4:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGRA2GRAY)
        else:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask = mask.astype(np.float32)
    if mask.max() > 1.5:
        mask /= 255.0
    return np.clip(mask, 0.0, 1.0)


def warp_to_bev(
    img: np.ndarray,
    H: np.ndarray,
    bev_size_wh: Tuple[int, int],
    is_mask_or_prob: bool = True,
    binary_mask: bool = False,
) -> np.ndarray:
    if is_mask_or_prob:
        interp = cv2.INTER_NEAREST if binary_mask else cv2.INTER_LINEAR
        return cv2.warpPerspective(img, H, bev_size_wh, flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.warpPerspective(img, H, bev_size_wh, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def footprint_weight(
    input_size_wh: Tuple[int, int],
    H: np.ndarray,
    bev_size_wh: Tuple[int, int],
    feather_radius_px: float = 80.0,
) -> np.ndarray:
    """
    Create a soft weight map in BEV based on each camera's valid warped footprint.
    Weight is high in the center of the valid footprint and fades near edges.
    """
    w, h = input_size_wh
    valid = np.ones((h, w), dtype=np.uint8) * 255
    valid_bev = cv2.warpPerspective(
        valid,
        H,
        bev_size_wh,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid_bin = (valid_bev > 0).astype(np.uint8)
    dist = cv2.distanceTransform(valid_bin, cv2.DIST_L2, 5).astype(np.float32)
    if feather_radius_px <= 1e-6:
        weight = valid_bin.astype(np.float32)
    else:
        weight = np.clip(dist / float(feather_radius_px), 0.0, 1.0)
    return weight


def blend_three_masks(
    front_seg: np.ndarray,
    left_seg: np.ndarray,
    right_seg: np.ndarray,
    H_front_to_bev: np.ndarray,
    H_left_to_bev: np.ndarray,
    H_right_to_bev: np.ndarray,
    bev_size_wh: Tuple[int, int],
    feather_radius_px: float = 80.0,
    threshold: float = 0.5,
    binary_input: bool = False,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Warp 3 segmentation masks/probability maps into BEV and feather-blend them.

    Recommended input: soft lane probability maps, not already-thresholded masks.
    If binary_input=True, nearest-neighbor is used during warp.
    """
    f = normalize_mask_to_float(front_seg)
    l = normalize_mask_to_float(left_seg)
    r = normalize_mask_to_float(right_seg)

    wf = warp_to_bev(f, H_front_to_bev, bev_size_wh, binary_mask=binary_input)
    wl = warp_to_bev(l, H_left_to_bev, bev_size_wh, binary_mask=binary_input)
    wr = warp_to_bev(r, H_right_to_bev, bev_size_wh, binary_mask=binary_input)

    Wf = footprint_weight((f.shape[1], f.shape[0]), H_front_to_bev, bev_size_wh, feather_radius_px)
    Wl = footprint_weight((l.shape[1], l.shape[0]), H_left_to_bev, bev_size_wh, feather_radius_px)
    Wr = footprint_weight((r.shape[1], r.shape[0]), H_right_to_bev, bev_size_wh, feather_radius_px)

    eps = 1e-6
    blended_prob = (Wf * wf + Wl * wl + Wr * wr) / (Wf + Wl + Wr + eps)
    blended_prob = np.clip(blended_prob, 0.0, 1.0)
    binary = (blended_prob >= threshold).astype(np.uint8) * 255

    debug = {
        "front_warped": wf,
        "left_warped": wl,
        "right_warped": wr,
        "W_front": Wf,
        "W_left": Wl,
        "W_right": Wr,
        "blended_prob": blended_prob,
    }
    return binary, debug


def make_debug_mosaic(debug: Dict[str, np.ndarray]) -> np.ndarray:
    panels = []
    names = ["front_warped", "left_warped", "right_warped", "W_front", "W_left", "W_right", "blended_prob"]
    for name in names:
        img = debug[name]
        disp = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        disp = cv2.cvtColor(disp, cv2.COLOR_GRAY2BGR)
        cv2.putText(disp, name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        panels.append(disp)
    # Make 2 rows
    h, w = panels[0].shape[:2]
    blank = np.zeros_like(panels[0])
    while len(panels) < 8:
        panels.append(blank.copy())
    row1 = np.hstack(panels[:4])
    row2 = np.hstack(panels[4:8])
    return np.vstack([row1, row2])


# ------------------------------ CLI modes ------------------------------


def cmd_calibrate(args):
    front = read_image(args.front, cv2.IMREAD_COLOR)
    left = read_image(args.left, cv2.IMREAD_COLOR)
    right = read_image(args.right, cv2.IMREAD_COLOR)
    front_bev = read_image(args.front_bev, cv2.IMREAD_COLOR)
    H_front_to_bev = load_homography(args.front_H, preferred_key="H_front_to_bev")

    bev_size_wh = (front_bev.shape[1], front_bev.shape[0])
    print(f"front raw size: {(front.shape[1], front.shape[0])}")
    print(f"left raw size:  {(left.shape[1], left.shape[0])}")
    print(f"right raw size: {(right.shape[1], right.shape[0])}")
    print(f"BEV size:       {bev_size_wh}")
    print("H_front_to_bev:\n", H_front_to_bev)

    left_points, left_front_points = manual_pick_pairs(front, left, "left", args.max_display_width)
    H_left_to_front, inliers_left, report_left = compute_side_to_front_homography(
        left_points,
        left_front_points,
        args.ransac_thresh,
        name="left_to_front",
    )
    print("\nH_left_to_front:\n", H_left_to_front)
    print("Left reprojection report:", json.dumps(report_left, indent=2))

    right_points, right_front_points = manual_pick_pairs(front, right, "right", args.max_display_width)
    H_right_to_front, inliers_right, report_right = compute_side_to_front_homography(
        right_points,
        right_front_points,
        args.ransac_thresh,
        name="right_to_front",
    )
    print("\nH_right_to_front:\n", H_right_to_front)
    print("Right reprojection report:", json.dumps(report_right, indent=2))

    H_left_to_bev = H_front_to_bev @ H_left_to_front
    H_right_to_bev = H_front_to_bev @ H_right_to_front
    H_left_to_bev /= H_left_to_bev[2, 2]
    H_right_to_bev /= H_right_to_bev[2, 2]

    print("\nH_left_to_bev = H_front_to_bev @ H_left_to_front:\n", H_left_to_bev)
    print("\nH_right_to_bev = H_front_to_bev @ H_right_to_front:\n", H_right_to_bev)

    save_calibration_json(
        args.out,
        H_front_to_bev,
        H_left_to_front,
        H_right_to_front,
        H_left_to_bev,
        H_right_to_bev,
        front_size_wh=(front.shape[1], front.shape[0]),
        left_size_wh=(left.shape[1], left.shape[0]),
        right_size_wh=(right.shape[1], right.shape[0]),
        bev_size_wh=bev_size_wh,
        points_left_side=left_points,
        points_left_front=left_front_points,
        points_right_side=right_points,
        points_right_front=right_front_points,
        reproj_left=report_left,
        reproj_right=report_right,
    )

    # Optional visual raw BEV stitch for sanity checking
    if args.preview_out:
        fbev = cv2.warpPerspective(front, H_front_to_bev, bev_size_wh, flags=cv2.INTER_LINEAR)
        lbev = cv2.warpPerspective(left, H_left_to_bev, bev_size_wh, flags=cv2.INTER_LINEAR)
        rbev = cv2.warpPerspective(right, H_right_to_bev, bev_size_wh, flags=cv2.INTER_LINEAR)
        # Simple valid-footprint feather blend for RGB sanity preview
        Wf = footprint_weight((front.shape[1], front.shape[0]), H_front_to_bev, bev_size_wh, args.feather_radius)
        Wl = footprint_weight((left.shape[1], left.shape[0]), H_left_to_bev, bev_size_wh, args.feather_radius)
        Wr = footprint_weight((right.shape[1], right.shape[0]), H_right_to_bev, bev_size_wh, args.feather_radius)
        denom = Wf + Wl + Wr + 1e-6
        rgb = (
            fbev.astype(np.float32) * Wf[..., None]
            + lbev.astype(np.float32) * Wl[..., None]
            + rbev.astype(np.float32) * Wr[..., None]
        ) / denom[..., None]
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        cv2.imwrite(args.preview_out, rgb)
        print(f"[SAVED] raw BEV stitch preview: {args.preview_out}")


def cmd_blend(args):
    calib = load_calibration_json(args.calib)
    Hf = calib["H_front_to_bev"]
    Hl = calib["H_left_to_bev"]
    Hr = calib["H_right_to_bev"]
    bev_size_wh = tuple(calib["image_sizes_wh"]["bev_canvas"])

    front_seg = read_image(args.front_seg, cv2.IMREAD_UNCHANGED)
    left_seg = read_image(args.left_seg, cv2.IMREAD_UNCHANGED)
    right_seg = read_image(args.right_seg, cv2.IMREAD_UNCHANGED)

    binary, debug = blend_three_masks(
        front_seg,
        left_seg,
        right_seg,
        Hf,
        Hl,
        Hr,
        bev_size_wh,
        feather_radius_px=args.feather_radius,
        threshold=args.threshold,
        binary_input=args.binary_input,
    )
    cv2.imwrite(args.out, binary)
    print(f"[SAVED] final binary BEV mask: {args.out}")

    if args.prob_out:
        prob8 = (debug["blended_prob"] * 255).astype(np.uint8)
        cv2.imwrite(args.prob_out, prob8)
        print(f"[SAVED] blended probability BEV mask: {args.prob_out}")

    if args.debug_out:
        mosaic = make_debug_mosaic(debug)
        cv2.imwrite(args.debug_out, mosaic)
        print(f"[SAVED] debug mosaic: {args.debug_out}")


def build_argparser():
    p = argparse.ArgumentParser(description="Manual side-camera to front/BEV homography calibration and mask feather blending.")
    sub = p.add_subparsers(dest="mode", required=True)

    pc = sub.add_parser("calibrate", help="Manually click side<->front ground-plane correspondences and save BEV homographies.")
    pc.add_argument("--front", required=True, help="Front raw/undistorted calibration image.")
    pc.add_argument("--left", required=True, help="Left raw/undistorted calibration image.")
    pc.add_argument("--right", required=True, help="Right raw/undistorted calibration image.")
    pc.add_argument("--front-bev", required=True, help="Front BEV reference image. Its size defines the BEV canvas size.")
    pc.add_argument("--front-H", required=True, help="Known H_front_to_bev file: .npy/.json/.txt/.csv")
    pc.add_argument("--out", default="homographies_bev.json", help="Output calibration JSON.")
    pc.add_argument("--preview-out", default="raw_bev_stitch_preview.png", help="Optional raw RGB BEV stitch sanity preview. Empty string disables.")
    pc.add_argument("--ransac-thresh", type=float, default=3.0, help="RANSAC reprojection threshold in front raw pixels.")
    pc.add_argument("--feather-radius", type=float, default=80.0, help="Feather radius for preview in BEV pixels.")
    pc.add_argument("--max-display-width", type=int, default=1600, help="Max width for manual picking window.")
    pc.set_defaults(func=cmd_calibrate)

    pb = sub.add_parser("blend", help="Warp and feather-blend 3 segmentation masks/probability maps into BEV.")
    pb.add_argument("--calib", required=True, help="Calibration JSON from calibrate mode.")
    pb.add_argument("--front-seg", required=True, help="Front segmentation mask/probability map in front raw image coordinates.")
    pb.add_argument("--left-seg", required=True, help="Left segmentation mask/probability map in left raw image coordinates.")
    pb.add_argument("--right-seg", required=True, help="Right segmentation mask/probability map in right raw image coordinates.")
    pb.add_argument("--out", default="final_bev_lane_binary.png", help="Output final binary BEV mask.")
    pb.add_argument("--prob-out", default="final_bev_lane_probability.png", help="Output blended probability BEV mask. Empty string disables.")
    pb.add_argument("--debug-out", default="debug_blend.png", help="Output debug mosaic. Empty string disables.")
    pb.add_argument("--feather-radius", type=float, default=80.0, help="Feather radius in BEV pixels.")
    pb.add_argument("--threshold", type=float, default=0.5, help="Threshold for final binary output.")
    pb.add_argument("--binary-input", action="store_true", help="Use nearest-neighbor warp; for already-binary masks. Prefer soft maps without this flag.")
    pb.set_defaults(func=cmd_blend)

    return p


def main():
    args = build_argparser().parse_args()
    # argparse returns empty strings if user passes ""; normalize for optional output args.
    for opt in ["preview_out", "prob_out", "debug_out"]:
        if hasattr(args, opt) and getattr(args, opt) == "":
            setattr(args, opt, None)
    args.func(args)


if __name__ == "__main__":
    main()
