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




# ----------------------- Automatic feature matching -----------------------


def load_optional_mask(path: Optional[str], image_shape_hw: Tuple[int, int], name: str = "mask") -> Optional[np.ndarray]:
    """Load a binary ROI/ground mask. White/nonzero pixels are allowed for feature detection."""
    if not path:
        return None
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Could not read {name}: {path}")
    h, w = image_shape_hw
    if m.shape[:2] != (h, w):
        print(f"[WARN] {name} size {m.shape[::-1]} does not match image size {(w, h)}. Resizing with nearest-neighbor.")
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return ((m > 0).astype(np.uint8) * 255)


def polygon_roi_mask_interactive(img: np.ndarray, title: str, max_display_width: int = 1400) -> np.ndarray:
    """
    Interactively draw a polygon ROI. Returns a binary mask in original image resolution.
    Keys: left click add point, u undo, c clear, f finish, q/ESC quit.
    """
    bgr = to_bgr(img)
    h0, w0 = bgr.shape[:2]
    scale = min(1.0, max_display_width / float(w0))
    disp_base = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else bgr.copy()
    pts: List[Tuple[int, int]] = []
    win = f"Draw ground/overlap ROI: {title}"

    def cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((int(round(x / scale)), int(round(y / scale))))
            print(f"  ROI point added for {title}: {pts[-1]}")

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, cb)
    print("\n" + "=" * 80)
    print(f"Draw ROI mask for: {title}")
    print("Click polygon corners around the GROUND-PLANE overlap area only.")
    print("Keys: u undo | c clear | f finish | q/ESC quit")
    print("=" * 80)

    while True:
        disp = disp_base.copy()
        scaled_pts = [(int(round(x * scale)), int(round(y * scale))) for x, y in pts]
        if len(scaled_pts) >= 2:
            cv2.polylines(disp, [np.array(scaled_pts, dtype=np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
        if len(scaled_pts) >= 3:
            overlay = disp.copy()
            cv2.fillPoly(overlay, [np.array(scaled_pts, dtype=np.int32)], (0, 180, 0))
            disp = cv2.addWeighted(overlay, 0.25, disp, 0.75, 0)
        for i, pt in enumerate(scaled_pts, start=1):
            cv2.circle(disp, pt, 5, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(disp, str(i), (pt[0] + 6, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(disp, "ground ROI only: u undo, c clear, f finish", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, disp)
        key = cv2.waitKey(20) & 0xFF
        if key in [ord('q'), 27]:
            cv2.destroyWindow(win)
            raise KeyboardInterrupt("User quit ROI drawing.")
        if key == ord('u') and pts:
            removed = pts.pop()
            print(f"  ROI point removed for {title}: {removed}")
        elif key == ord('c'):
            pts.clear()
            print(f"  ROI cleared for {title}")
        elif key == ord('f'):
            if len(pts) < 3:
                print("Need at least 3 polygon points to finish ROI.")
            else:
                break

    cv2.destroyWindow(win)
    mask = np.zeros((h0, w0), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
    return mask


def preprocess_for_features(img: np.ndarray, use_clahe: bool = True) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    return gray


def create_feature_detector(detector_name: str, nfeatures: int):
    detector_name = detector_name.lower()
    if detector_name == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise RuntimeError("This OpenCV build has no SIFT_create. Install/upgrade opencv-python or use --detector orb.")
        return cv2.SIFT_create(nfeatures=nfeatures), cv2.NORM_L2
    if detector_name == "orb":
        return cv2.ORB_create(
            nfeatures=nfeatures,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=15,
            firstLevel=0,
            WTA_K=2,
            scoreType=cv2.ORB_HARRIS_SCORE,
            patchSize=31,
            fastThreshold=8,
        ), cv2.NORM_HAMMING
    raise ValueError("detector must be 'sift' or 'orb'")


def ratio_test_matches(desc_a, desc_b, norm_type: int, ratio: float) -> List[cv2.DMatch]:
    bf = cv2.BFMatcher(norm_type, crossCheck=False)
    knn = bf.knnMatch(desc_a, desc_b, k=2)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def mutual_ratio_matches(desc_a, desc_b, norm_type: int, ratio: float) -> List[cv2.DMatch]:
    """Lowe ratio test in both directions, keeping only reciprocal matches."""
    ab = ratio_test_matches(desc_a, desc_b, norm_type, ratio)
    ba = ratio_test_matches(desc_b, desc_a, norm_type, ratio)
    reverse = {(m.queryIdx, m.trainIdx) for m in ba}  # query in b, train in a
    return [m for m in ab if (m.trainIdx, m.queryIdx) in reverse]


def auto_feature_homography_side_to_front(
    front_img: np.ndarray,
    side_img: np.ndarray,
    side_name: str,
    front_mask: Optional[np.ndarray] = None,
    side_mask: Optional[np.ndarray] = None,
    detector_name: str = "sift",
    nfeatures: int = 5000,
    ratio: float = 0.72,
    ransac_thresh_px: float = 3.0,
    min_inliers: int = 12,
    debug_matches_out: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Automatically estimate side raw -> front raw homography using ORB/SIFT in ground ROI masks.

    This does NOT magically know which features are planar. It becomes ground-plane-specific because
    the feature detector is only allowed to see pixels inside the supplied/drawn ground ROI masks,
    and then RANSAC keeps the dominant homography-consistent matches.
    """
    detector, norm_type = create_feature_detector(detector_name, nfeatures)
    front_gray = preprocess_for_features(front_img)
    side_gray = preprocess_for_features(side_img)

    kp_front, des_front = detector.detectAndCompute(front_gray, front_mask)
    kp_side, des_side = detector.detectAndCompute(side_gray, side_mask)
    if des_front is None or des_side is None or len(kp_front) < 4 or len(kp_side) < 4:
        raise RuntimeError(
            f"Not enough features for {side_name}. "
            f"front kps={len(kp_front)}, side kps={len(kp_side)}. Try larger ROI, SIFT, better texture/ChArUco, or more light."
        )

    matches = mutual_ratio_matches(des_side, des_front, norm_type, ratio)
    if len(matches) < 4:
        raise RuntimeError(
            f"Not enough tentative reciprocal matches for {side_name}: {len(matches)}. "
            f"Try --ratio 0.8, larger ROI, or --detector sift."
        )

    src = np.float64([kp_side[m.queryIdx].pt for m in matches])   # side raw pts
    dst = np.float64([kp_front[m.trainIdx].pt for m in matches])  # front raw pts
    H, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh_px)
    if H is None:
        raise RuntimeError(f"cv2.findHomography failed for automatic {side_name}->front matching")
    H = H / H[2, 2]
    inlier_mask = inlier_mask.reshape(-1).astype(bool)
    inliers = int(np.sum(inlier_mask))
    if inliers < min_inliers:
        print(
            f"[WARN] {side_name}: only {inliers} RANSAC inliers. "
            f"This may be unstable. Prefer at least {min_inliers}; use better ground texture/ChArUco/ROI."
        )

    report = reprojection_report(H, src[inlier_mask], dst[inlier_mask]) if inliers > 0 else {}
    full_report = {
        "detector": detector_name,
        "nfeatures": int(nfeatures),
        "ratio": float(ratio),
        "ransac_threshold_px": float(ransac_thresh_px),
        "num_keypoints_front": int(len(kp_front)),
        "num_keypoints_side": int(len(kp_side)),
        "num_tentative_mutual_ratio_matches": int(len(matches)),
        "num_inliers": int(inliers),
        "inlier_ratio": float(inliers / max(1, len(matches))),
        "inliers_only_reprojection_px_in_front_frame": report,
    }

    if debug_matches_out:
        inlier_matches = [m for m, ok in zip(matches, inlier_mask) if ok]
        # Draw side on left, front on right. Green lines are RANSAC inliers.
        dbg = cv2.drawMatches(
            side_img, kp_side,
            front_img, kp_front,
            inlier_matches[:200], None,
            matchColor=(0, 255, 0),
            singlePointColor=(80, 80, 255),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        cv2.putText(dbg, f"{side_name}->front {detector_name}: inliers {inliers}/{len(matches)}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(debug_matches_out, dbg)
        print(f"[SAVED] auto-match debug image: {debug_matches_out}")

    inlier_src = src[inlier_mask]
    inlier_dst = dst[inlier_mask]
    return H, inlier_src, inlier_dst, full_report


def save_raw_bev_stitch_preview(
    path: str,
    front: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    H_front_to_bev: np.ndarray,
    H_left_to_bev: np.ndarray,
    H_right_to_bev: np.ndarray,
    bev_size_wh: Tuple[int, int],
    feather_radius: float = 80.0,
):
    fbev = cv2.warpPerspective(front, H_front_to_bev, bev_size_wh, flags=cv2.INTER_LINEAR)
    lbev = cv2.warpPerspective(left, H_left_to_bev, bev_size_wh, flags=cv2.INTER_LINEAR)
    rbev = cv2.warpPerspective(right, H_right_to_bev, bev_size_wh, flags=cv2.INTER_LINEAR)
    Wf = footprint_weight((front.shape[1], front.shape[0]), H_front_to_bev, bev_size_wh, feather_radius)
    Wl = footprint_weight((left.shape[1], left.shape[0]), H_left_to_bev, bev_size_wh, feather_radius)
    Wr = footprint_weight((right.shape[1], right.shape[0]), H_right_to_bev, bev_size_wh, feather_radius)
    denom = Wf + Wl + Wr + 1e-6
    rgb = (
        fbev.astype(np.float32) * Wf[..., None]
        + lbev.astype(np.float32) * Wl[..., None]
        + rbev.astype(np.float32) * Wr[..., None]
    ) / denom[..., None]
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    cv2.imwrite(path, rgb)
    print(f"[SAVED] raw BEV stitch preview: {path}")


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
    invert_input: bool = False,
    output_lane_black: bool = False,
    merge_mode: str = "weighted",
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Warp 3 segmentation masks/probability maps into BEV and feather-blend them.

    Recommended input: soft lane probability maps, not already-thresholded masks.
    If binary_input=True, nearest-neighbor is used during warp.

    By default the code assumes lane/foreground is white/high and background is black/low.
    If your masks are lane=black and background=white, set invert_input=True so internally
    lane confidence becomes high before warping and feather blending.
    If you want the saved final binary image to be lane=black/background=white, set
    output_lane_black=True.

    merge_mode:
      - weighted: feather-weighted average. Good for RGB/probabilities, but can weaken thin lanes
                  if one camera sees lane and another camera sees background.
      - max:      pixelwise union/max of lane confidence. Usually best for binary lane masks.
      - soft-or:  probabilistic union: 1 - product(1-p). Good for soft lane probabilities.
    """
    f = normalize_mask_to_float(front_seg)
    l = normalize_mask_to_float(left_seg)
    r = normalize_mask_to_float(right_seg)

    if invert_input:
        f = 1.0 - f
        l = 1.0 - l
        r = 1.0 - r

    wf = warp_to_bev(f, H_front_to_bev, bev_size_wh, binary_mask=binary_input)
    wl = warp_to_bev(l, H_left_to_bev, bev_size_wh, binary_mask=binary_input)
    wr = warp_to_bev(r, H_right_to_bev, bev_size_wh, binary_mask=binary_input)

    Wf = footprint_weight((f.shape[1], f.shape[0]), H_front_to_bev, bev_size_wh, feather_radius_px)
    Wl = footprint_weight((l.shape[1], l.shape[0]), H_left_to_bev, bev_size_wh, feather_radius_px)
    Wr = footprint_weight((r.shape[1], r.shape[0]), H_right_to_bev, bev_size_wh, feather_radius_px)

    valid_f = (Wf > 0).astype(np.float32)
    valid_l = (Wl > 0).astype(np.float32)
    valid_r = (Wr > 0).astype(np.float32)

    merge_mode = merge_mode.lower()
    eps = 1e-6
    if merge_mode == "weighted":
        # Feather-weighted average. This is visually smooth, but for sparse binary lanes it can
        # suppress a lane if another overlapping camera predicts background at that pixel.
        blended_prob = (Wf * wf + Wl * wl + Wr * wr) / (Wf + Wl + Wr + eps)
    elif merge_mode == "max":
        # Lane union: if any camera sees a lane, keep it. Often best for binary lane masks.
        blended_prob = np.maximum.reduce([wf * valid_f, wl * valid_l, wr * valid_r])
    elif merge_mode == "soft-or":
        # Probabilistic union. Similar to max for binary masks, smoother for probabilities.
        pf = wf * valid_f
        pl = wl * valid_l
        pr = wr * valid_r
        blended_prob = 1.0 - (1.0 - pf) * (1.0 - pl) * (1.0 - pr)
    else:
        raise ValueError(f"Unknown merge_mode={merge_mode}. Use weighted, max, or soft-or.")

    blended_prob = np.clip(blended_prob, 0.0, 1.0)
    # Internally, binary_lane_white uses white/high pixels for lane.
    binary_lane_white = (blended_prob >= threshold).astype(np.uint8) * 255
    binary = 255 - binary_lane_white if output_lane_black else binary_lane_white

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



def cmd_calibrate_auto(args):
    """
    Automatic ORB/SIFT calibration constrained by ground/overlap ROI masks.

    The important trick is NOT the detector itself; it is masking. ORB/SIFT cannot know
    whether a feature is on the ground plane. By giving it only a ground-plane ROI and
    then using homography RANSAC, the estimated transform becomes much more relevant
    to lane/ground-plane BEV stitching.
    """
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

    # Pair-specific masks are best, because the front-left and front-right overlap regions differ.
    front_left_mask = load_optional_mask(
        args.front_mask_left_overlap or args.front_ground_mask,
        front.shape[:2],
        "front-left-overlap/front-ground mask",
    )
    front_right_mask = load_optional_mask(
        args.front_mask_right_overlap or args.front_ground_mask,
        front.shape[:2],
        "front-right-overlap/front-ground mask",
    )
    left_mask = load_optional_mask(args.left_mask, left.shape[:2], "left ground/overlap mask")
    right_mask = load_optional_mask(args.right_mask, right.shape[:2], "right ground/overlap mask")

    if args.interactive_roi:
        if front_left_mask is None:
            front_left_mask = polygon_roi_mask_interactive(front, "FRONT image ROI for LEFT overlap", args.max_display_width)
        if left_mask is None:
            left_mask = polygon_roi_mask_interactive(left, "LEFT image ground/overlap ROI", args.max_display_width)
        if front_right_mask is None:
            front_right_mask = polygon_roi_mask_interactive(front, "FRONT image ROI for RIGHT overlap", args.max_display_width)
        if right_mask is None:
            right_mask = polygon_roi_mask_interactive(right, "RIGHT image ground/overlap ROI", args.max_display_width)

    if args.save_roi_prefix:
        if front_left_mask is not None:
            cv2.imwrite(f"{args.save_roi_prefix}_front_left_overlap_mask.png", front_left_mask)
        if left_mask is not None:
            cv2.imwrite(f"{args.save_roi_prefix}_left_mask.png", left_mask)
        if front_right_mask is not None:
            cv2.imwrite(f"{args.save_roi_prefix}_front_right_overlap_mask.png", front_right_mask)
        if right_mask is not None:
            cv2.imwrite(f"{args.save_roi_prefix}_right_mask.png", right_mask)
        print(f"[SAVED] ROI masks with prefix: {args.save_roi_prefix}_*.png")

    if front_left_mask is None or left_mask is None or front_right_mask is None or right_mask is None:
        print("\n[WARN] You are running automatic feature matching without complete ROI masks.")
        print("       ORB/SIFT cannot know which features are on the ground plane by itself.")
        print("       For better calibration, use --interactive-roi or provide mask images.")

    left_debug = f"{args.debug_prefix}_left_matches.png" if args.debug_prefix else None
    right_debug = f"{args.debug_prefix}_right_matches.png" if args.debug_prefix else None

    H_left_to_front, left_pts, left_front_pts, report_left = auto_feature_homography_side_to_front(
        front_img=front,
        side_img=left,
        side_name="left",
        front_mask=front_left_mask,
        side_mask=left_mask,
        detector_name=args.detector,
        nfeatures=args.nfeatures,
        ratio=args.ratio,
        ransac_thresh_px=args.ransac_thresh,
        min_inliers=args.min_inliers,
        debug_matches_out=left_debug,
    )
    print("\nH_left_to_front:\n", H_left_to_front)
    print("Left automatic matching report:", json.dumps(report_left, indent=2))

    H_right_to_front, right_pts, right_front_pts, report_right = auto_feature_homography_side_to_front(
        front_img=front,
        side_img=right,
        side_name="right",
        front_mask=front_right_mask,
        side_mask=right_mask,
        detector_name=args.detector,
        nfeatures=args.nfeatures,
        ratio=args.ratio,
        ransac_thresh_px=args.ransac_thresh,
        min_inliers=args.min_inliers,
        debug_matches_out=right_debug,
    )
    print("\nH_right_to_front:\n", H_right_to_front)
    print("Right automatic matching report:", json.dumps(report_right, indent=2))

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
        points_left_side=[tuple(map(float, p)) for p in left_pts.tolist()],
        points_left_front=[tuple(map(float, p)) for p in left_front_pts.tolist()],
        points_right_side=[tuple(map(float, p)) for p in right_pts.tolist()],
        points_right_front=[tuple(map(float, p)) for p in right_front_pts.tolist()],
        reproj_left=report_left,
        reproj_right=report_right,
    )

    if args.preview_out:
        save_raw_bev_stitch_preview(
            args.preview_out,
            front,
            left,
            right,
            H_front_to_bev,
            H_left_to_bev,
            H_right_to_bev,
            bev_size_wh,
            feather_radius=args.feather_radius,
        )

def cmd_blend(args):
    calib = load_calibration_json(args.calib)
    Hf = calib["H_front_to_bev"]
    Hl = calib["H_left_to_bev"]
    Hr = calib["H_right_to_bev"]
    bev_size_wh = tuple(calib["image_sizes_wh"]["bev_canvas"])

    front_seg = read_image(args.front_seg, cv2.IMREAD_UNCHANGED)
    left_seg = read_image(args.left_seg, cv2.IMREAD_UNCHANGED)
    right_seg = read_image(args.right_seg, cv2.IMREAD_UNCHANGED)

    if args.output_lane_black and not args.invert_input:
        print("[WARN] You requested --output-lane-black but did NOT use --invert-input.")
        print("       If your INPUT masks are lane=black/background=white, this usually creates black camera-footprint blobs.")
        print("       For black-lane inputs, use BOTH: --invert-input --output-lane-black")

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
        invert_input=args.invert_input,
        output_lane_black=args.output_lane_black,
        merge_mode=args.merge_mode,
    )
    cv2.imwrite(args.out, binary)
    print(f"[SAVED] final binary BEV mask: {args.out}")

    if args.prob_out:
        prob8 = (debug["blended_prob"] * 255).astype(np.uint8)
        cv2.imwrite(args.prob_out, prob8)
        print(f"[SAVED] blended probability BEV mask: {args.prob_out}")

    if args.parts_out_dir:
        os.makedirs(args.parts_out_dir, exist_ok=True)
        for name in ["front_warped", "left_warped", "right_warped", "W_front", "W_left", "W_right", "blended_prob"]:
            img8 = (np.clip(debug[name], 0, 1) * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(args.parts_out_dir, f"{name}.png"), img8)
        # Friendly thresholded views using the requested final polarity.
        for name in ["front_warped", "left_warped", "right_warped", "blended_prob"]:
            lane_white = (debug[name] >= args.threshold).astype(np.uint8) * 255
            view = 255 - lane_white if args.output_lane_black else lane_white
            cv2.imwrite(os.path.join(args.parts_out_dir, f"{name}_threshold_view.png"), view)
        print(f"[SAVED] blend intermediate parts: {args.parts_out_dir}")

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

    pa = sub.add_parser(
        "calibrate-auto",
        help="Automatically match ORB/SIFT features inside ground-plane ROI masks and save BEV homographies.",
    )
    pa.add_argument("--front", required=True, help="Front raw/undistorted calibration image.")
    pa.add_argument("--left", required=True, help="Left raw/undistorted calibration image.")
    pa.add_argument("--right", required=True, help="Right raw/undistorted calibration image.")
    pa.add_argument("--front-bev", required=True, help="Front BEV reference image. Its size defines the BEV canvas size.")
    pa.add_argument("--front-H", required=True, help="Known H_front_to_bev file: .npy/.json/.txt/.csv")
    pa.add_argument("--out", default="homographies_bev_auto.json", help="Output calibration JSON.")
    pa.add_argument("--preview-out", default="raw_bev_stitch_preview_auto.png", help="Optional raw RGB BEV stitch sanity preview. Empty string disables.")

    # ROI masks: white/nonzero = allowed ground-plane feature area. Pair-specific front masks are best.
    pa.add_argument("--front-ground-mask", default=None, help="Optional general front ground ROI mask used for both overlaps if pair-specific masks are not given.")
    pa.add_argument("--front-mask-left-overlap", default=None, help="Optional front-image ROI mask for the front/left overlap ground area.")
    pa.add_argument("--front-mask-right-overlap", default=None, help="Optional front-image ROI mask for the front/right overlap ground area.")
    pa.add_argument("--left-mask", default=None, help="Optional left-image ROI mask for ground/overlap area.")
    pa.add_argument("--right-mask", default=None, help="Optional right-image ROI mask for ground/overlap area.")
    pa.add_argument("--interactive-roi", action="store_true", help="Draw missing ROI masks interactively before automatic matching.")
    pa.add_argument("--save-roi-prefix", default=None, help="If set, save ROI masks as <prefix>_*.png.")

    pa.add_argument("--detector", choices=["sift", "orb"], default="sift", help="Feature detector/descriptor. SIFT is usually better for calibration; ORB is faster.")
    pa.add_argument("--nfeatures", type=int, default=6000, help="Maximum features for SIFT/ORB.")
    pa.add_argument("--ratio", type=float, default=0.72, help="Lowe ratio-test threshold. Try 0.70-0.80 for SIFT, 0.75-0.90 for ORB.")
    pa.add_argument("--ransac-thresh", type=float, default=3.0, help="RANSAC reprojection threshold in front raw pixels.")
    pa.add_argument("--min-inliers", type=int, default=12, help="Warn if fewer RANSAC inliers remain.")
    pa.add_argument("--feather-radius", type=float, default=80.0, help="Feather radius for preview in BEV pixels.")
    pa.add_argument("--max-display-width", type=int, default=1600, help="Max width for ROI drawing windows.")
    pa.add_argument("--debug-prefix", default="auto", help="Prefix for debug match images. Empty string disables.")
    pa.set_defaults(func=cmd_calibrate_auto)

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
    pb.add_argument("--merge-mode", choices=["weighted", "max", "soft-or"], default="weighted", help="How to combine lane probabilities in overlaps. For binary lane masks, try max or soft-or instead of weighted feathering.")
    pb.add_argument("--parts-out-dir", default=None, help="Optional directory to save individual warped masks, weights, and thresholded views for debugging.")
    pb.add_argument("--binary-input", action="store_true", help="Use nearest-neighbor warp; for already-binary masks. Prefer soft maps without this flag.")
    pb.add_argument("--invert-input", action="store_true", help="Use this when input masks are lane=black/0 and background=white/255. Internally converts lane to high confidence before blending.")
    pb.add_argument("--output-lane-black", action="store_true", help="Save final binary output as lane=black/0 and background=white/255. Default output is lane=white.")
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
