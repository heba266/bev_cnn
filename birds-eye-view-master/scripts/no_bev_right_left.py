#!/usr/bin/env python3
"""
lane_concat_calib.py

Simple calibration tool for a 3-camera "lane concatenation" fallback
navigation system (no SLAM, no odometry, no BEV fusion, no stitching).

It lets you click lane-tape-marker points in a front / left / right
image, computes a 2D similarity transform (rotation + scale +
translation) from the left camera frame -> front camera frame and from
the right camera frame -> front camera frame, saves the transforms to
YAML, and visualizes the result by projecting the left/right points
into the front image.

Usage:
    python3 lane_concat_calib.py --front front.jpg --left left.jpg --right right.jpg \
        --out_left left_to_front.yaml --out_right right_to_front.yaml

Controls in each point-picking window:
    left click   -> add a point (in order)
    'u'          -> undo last point
    'r'          -> reset all points for this image
    ENTER / 'q'  -> confirm and move to next step (once required count reached)
    ESC          -> abort
"""

import argparse
import sys
from dataclasses import dataclass, asdict
from typing import List, Tuple

import cv2
import numpy as np
import yaml


Point = Tuple[float, float]


# --------------------------------------------------------------------------
# GUI point picking
# --------------------------------------------------------------------------

class PointPicker:
    """Interactive point picker for a single image."""

    def _init_(self, image: np.ndarray, window_name: str, labels: List[str]):
        """
        image      : BGR image to display (not modified in place)
        window_name: cv2 window title
        labels     : ordered list of point names, e.g.
                     ["left lane marker 1", "left lane marker 2", ...]
                     len(labels) == number of points required.
        """
        self.orig = image
        self.window_name = window_name
        self.labels = labels
        self.points: List[Point] = []

    def _redraw(self):
        disp = self.orig.copy()
        for i, (x, y) in enumerate(self.points):
            cv2.circle(disp, (int(x), int(y)), 6, (0, 0, 255), -1)
            cv2.putText(disp, f"{i+1}:{self.labels[i]}", (int(x) + 8, int(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        remaining = len(self.labels) - len(self.points)
        if remaining > 0:
            next_label = self.labels[len(self.points)]
            status = f"Click: {next_label}  ({remaining} left)"
        else:
            status = "All points picked. Press ENTER/'q' to confirm, 'u' undo, 'r' reset."
        cv2.putText(disp, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(self.window_name, disp)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < len(self.labels):
                self.points.append((float(x), float(y)))
                self._redraw()

    def run(self) -> List[Point]:
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self._on_mouse)
        self._redraw()

        while True:
            key = cv2.waitKey(20) & 0xFF
            if key == ord('u'):
                if self.points:
                    self.points.pop()
                    self._redraw()
            elif key == ord('r'):
                self.points = []
                self._redraw()
            elif key in (13, ord('q')):  # ENTER or q
                if len(self.points) == len(self.labels):
                    break
                # not enough points yet -> ignore
            elif key == 27:  # ESC
                cv2.destroyWindow(self.window_name)
                sys.exit("Aborted by user.")

        cv2.destroyWindow(self.window_name)
        return self.points


# --------------------------------------------------------------------------
# Similarity transform (closed form, 2 point correspondences)
# --------------------------------------------------------------------------

@dataclass
class SimilarityTransform:
    scale: float
    theta_rad: float
    tx: float
    ty: float

    def as_matrix(self) -> np.ndarray:
        """Return the 2x3 affine matrix [R*s | t] mapping src -> dst."""
        c, s = np.cos(self.theta_rad), np.sin(self.theta_rad)
        R = self.scale * np.array([[c, -s], [s, c]])
        M = np.hstack([R, np.array([[self.tx], [self.ty]])])
        return M  # shape (2,3)


def similarity_from_two_points(src_pts: List[Point], dst_pts: List[Point]) -> SimilarityTransform:
    """
    Closed-form similarity transform (scale + rotation + translation)
    from exactly two point correspondences, using complex-number algebra.

        w = a*z + b,   a = s * exp(i*theta)

    src_pts, dst_pts: each a list of exactly 2 (x, y) tuples.
    Returns the transform that maps src -> dst.
    """
    assert len(src_pts) == 2 and len(dst_pts) == 2, "Need exactly 2 point pairs"

    z1, z2 = complex(*src_pts[0]), complex(*src_pts[1])
    w1, w2 = complex(*dst_pts[0]), complex(*dst_pts[1])

    if z1 == z2:
        raise ValueError("The two source points must be distinct.")

    a = (w1 - w2) / (z1 - z2)
    b = w1 - a * z1

    scale = abs(a)
    theta = np.angle(a)
    return SimilarityTransform(scale=scale, theta_rad=theta, tx=b.real, ty=b.imag)


def apply_transform(M: np.ndarray, pts: List[Point]) -> np.ndarray:
    """Apply a 2x3 affine matrix to a list of (x, y) points -> Nx2 array."""
    pts_arr = np.array(pts, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.transform(pts_arr, M)
    return out.reshape(-1, 2)


# --------------------------------------------------------------------------
# YAML I/O
# --------------------------------------------------------------------------

def save_transform_yaml(path: str, name: str, tf: SimilarityTransform,
                         src_pts: List[Point], dst_pts: List[Point]):
    data = {
        "name": name,
        "description": "2D similarity transform mapping side-camera pixel "
                        "points to front-camera pixel points "
                        "(w = scale * R(theta) * z + t).",
        "scale": float(tf.scale),
        "theta_rad": float(tf.theta_rad),
        "theta_deg": float(np.degrees(tf.theta_rad)),
        "translation": {"tx": float(tf.tx), "ty": float(tf.ty)},
        "matrix_2x3": tf.as_matrix().tolist(),
        "calibration_points": {
            "src_points": [list(p) for p in src_pts],
            "dst_points": [list(p) for p in dst_pts],
        },
    }
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    print(f"[saved] {name} -> {path}")


# --------------------------------------------------------------------------
# Visualization
# --------------------------------------------------------------------------

def visualize(front_img: np.ndarray,
              front_pts: List[Point],
              left_proj: np.ndarray,
              right_proj: np.ndarray):
    disp = front_img.copy()

    # Original front-clicked markers (ground truth) in red
    for i, (x, y) in enumerate(front_pts):
        cv2.circle(disp, (int(x), int(y)), 8, (0, 0, 255), 2)
        cv2.putText(disp, f"F{i+1}", (int(x) + 10, int(y) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

    # Left camera points transformed into front frame, in green
    for i, (x, y) in enumerate(left_proj):
        cv2.drawMarker(disp, (int(x), int(y)), (0, 255, 0),
                        markerType=cv2.MARKER_CROSS, markerSize=16, thickness=2)
        cv2.putText(disp, f"L{i+1}'", (int(x) + 10, int(y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

    # Right camera points transformed into front frame, in yellow
    for i, (x, y) in enumerate(right_proj):
        cv2.drawMarker(disp, (int(x), int(y)), (0, 255, 255),
                        markerType=cv2.MARKER_CROSS, markerSize=16, thickness=2)
        cv2.putText(disp, f"R{i+1}'", (int(x) + 10, int(y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(disp, "Red circle = clicked front marker | Green/Yellow X = "
                       "transformed left/right marker (should overlap red)",
                (10, disp.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imshow("Verification (front frame)", disp)
    print("Verification window shown. Press any key to exit.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------
# Main calibration flow
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Lane concatenation calibration tool")
    parser.add_argument("--front", required=True, help="Path to front camera image")
    parser.add_argument("--left", required=True, help="Path to left camera image")
    parser.add_argument("--right", required=True, help="Path to right camera image")
    parser.add_argument("--out_left", default="left_to_front.yaml",
                         help="Output YAML for left->front transform")
    parser.add_argument("--out_right", default="right_to_front.yaml",
                         help="Output YAML for right->front transform")
    args = parser.parse_args()

    front_img = cv2.imread(args.front)
    left_img = cv2.imread(args.left)
    right_img = cv2.imread(args.right)

    if front_img is None or left_img is None or right_img is None:
        sys.exit("Error: could not load one or more images. Check paths.")

    # ---- Step 1: pick 4 points in the front image -----------------------
    front_labels = [
        "left lane marker 1",
        "left lane marker 2",
        "right lane marker 1",
        "right lane marker 2",
    ]
    print("== Step 1/3: click 4 points in the FRONT image ==")
    front_picker = PointPicker(front_img, "Front image - click 4 markers", front_labels)
    front_pts = front_picker.run()

    front_left_pts = front_pts[0:2]   # left lane markers, in front frame
    front_right_pts = front_pts[2:4]  # right lane markers, in front frame

    # ---- Step 2: pick 2 points in the left image -------------------------
    left_labels = ["left lane marker 1", "left lane marker 2"]
    print("== Step 2/3: click 2 points in the LEFT image ==")
    left_picker = PointPicker(left_img, "Left image - click 2 markers", left_labels)
    left_pts = left_picker.run()

    # ---- Step 3: pick 2 points in the right image ------------------------
    right_labels = ["right lane marker 1", "right lane marker 2"]
    print("== Step 3/3: click 2 points in the RIGHT image ==")
    right_picker = PointPicker(right_img, "Right image - click 2 markers", right_labels)
    right_pts = right_picker.run()

    # ---- Compute similarity transforms -----------------------------------
    tf_left_to_front = similarity_from_two_points(src_pts=left_pts, dst_pts=front_left_pts)
    tf_right_to_front = similarity_from_two_points(src_pts=right_pts, dst_pts=front_right_pts)

    print("\nLeft -> Front transform:")
    print(f"  scale={tf_left_to_front.scale:.4f}  "
          f"theta={np.degrees(tf_left_to_front.theta_rad):.2f} deg  "
          f"t=({tf_left_to_front.tx:.1f}, {tf_left_to_front.ty:.1f})")

    print("Right -> Front transform:")
    print(f"  scale={tf_right_to_front.scale:.4f}  "
          f"theta={np.degrees(tf_right_to_front.theta_rad):.2f} deg  "
          f"t=({tf_right_to_front.tx:.1f}, {tf_right_to_front.ty:.1f})")

    # ---- Save to YAML ------------------------------------------------------
    save_transform_yaml(args.out_left, "left_to_front", tf_left_to_front,
                         left_pts, front_left_pts)
    save_transform_yaml(args.out_right, "right_to_front", tf_right_to_front,
                         right_pts, front_right_pts)

    # ---- Visualize verification --------------------------------------------
    M_left = tf_left_to_front.as_matrix()
    M_right = tf_right_to_front.as_matrix()

    left_proj = apply_transform(M_left, left_pts)
    right_proj = apply_transform(M_right, right_pts)

    visualize(front_img, front_pts, left_proj, right_proj)


if __name__ == "_main_":
    main()