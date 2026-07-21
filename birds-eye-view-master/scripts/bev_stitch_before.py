"""
bev_stitch.py
=============
Merges BEV outputs from three cameras (front, left, right) into a single
rover-frame top-down image, using only:
  - The front camera's homography H_front  (from your CNN calibration)
  - The known physical geometry between cameras (hexagon side + yaw angles)
  - Each camera's own intrinsics (K, dist) for undistortion

HOW THE INTER-CAMERA TRANSFORM IS DERIVED
─────────────────────────────────────────
All cameras are on a regular hexagonal pole.  The front camera's H_front
maps its undistorted image pixels to ground-plane coordinates in the
front camera's own metric frame.

For the side cameras, we compute:
    H_left_canvas  = H_front_canvas @ T_left_to_front
    H_right_canvas = H_front_canvas @ T_right_to_front

where T_left_to_front / T_right_to_front are 3x3 ground-plane rigid
transforms encoding:
  1. The physical translation between camera optical centres
     (derived analytically from the hexagon's apothem and the face angles)
  2. The yaw rotation between each side camera's forward axis and the
     front camera's forward axis (+60 deg left, -60 deg right)
Both raw BGR images and segmentation masks are supported.  Use
is_segmentation=True for masks -- this switches interpolation to
NEAREST (so class labels are never blended/interpolated).

PHYSICAL SETUP
──────────────
  Hexagon side length : 6 cm
  All cameras height  : 83 cm
  Front  : yaw   0°
  Left   : yaw +60°  (60° left of front)
  Right  : yaw -60°  (60° right of front)
"""

import cv2
import numpy as np
import json
import argparse
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class IntrinsicsConfig:
    """Per-camera intrinsics. Load from your intrinsics_pinhole.json files."""
    K:    np.ndarray   # 3x3 camera matrix
    dist: np.ndarray   # distortion coefficients (1x5)

    @staticmethod
    def from_json(path: str) -> "IntrinsicsConfig":
        with open(path) as f:
            d = json.load(f)
        K    = np.array(d["K"],    dtype=np.float64)
        dist = np.array(d.get("dist", d.get("DIST")), dtype=np.float64)
        return IntrinsicsConfig(K=K, dist=dist)

    @staticmethod
    def identity() -> "IntrinsicsConfig":
        """Use when images are already undistorted or you have no intrinsics."""
        return IntrinsicsConfig(
            K    = np.eye(3, dtype=np.float64),
            dist = np.zeros((1, 5), dtype=np.float64)
        )


@dataclass
class StitcherConfig:
    # ── Hexagon / mounting geometry ──────────────────────────────────────────
    hexagon_side_m: float = 0.06    # measured side length of the pole (metres)
    front_yaw_deg:  float = 0.0     # front camera yaw (0 = rover forward)
    left_yaw_deg:   float = 60.0    # left camera yaw relative to rover forward
    right_yaw_deg:  float = -60.0   # right camera yaw relative to rover forward

    # ── Unified output canvas (rover frame: x=fwd, y=left) ───────────────────
    canvas_x_min: float = -1.5    # metres behind rover
    canvas_x_max: float =  5.5    # metres ahead of rover
    canvas_y_min: float = -4.5    # metres right of rover (negative y = right)
    canvas_y_max: float =  4.5    # metres left of rover
    canvas_ppm:   int   = 100     # output pixels per metre

    # ── Blending ─────────────────────────────────────────────────────────────
    blend_feather_px: int = 30    # feather width at seam edges (px)
                                   # set to 0 for hard edges (faster, no blending)


# ─────────────────────────────────────────────────────────────────────────────
#  GEOMETRY: inter-camera transform from known hexagon + yaw
# ─────────────────────────────────────────────────────────────────────────────

def hexagon_camera_positions(side_m: float,
                              yaw_front: float,
                              yaw_left:  float,
                              yaw_right: float) -> tuple:
    """
    Returns (pos_front, pos_left, pos_right) as (x,y) numpy arrays in
    rover frame (x=fwd, y=left), in metres.

    Camera sits on the OUTER face of the hexagonal pole.
    Face normal = direction camera points.
    Camera position from pole centre = apothem * face_normal_unit_vector.
    """
    apothem = side_m * np.sqrt(3) / 2

    def face_pos(yaw_deg):
        return apothem * np.array([np.cos(np.radians(yaw_deg)),
                                    np.sin(np.radians(yaw_deg))])

    return (face_pos(yaw_front),
            face_pos(yaw_left),
            face_pos(yaw_right))


def build_side_to_front_transform(side_yaw_deg: float,
                                   t_side_to_front_m: np.ndarray) -> np.ndarray:
    """
    Builds the 3x3 ground-plane rigid transform that maps a point expressed
    in the SIDE camera's local BEV frame into the FRONT camera's BEV frame.

    Components (applied right-to-left):
      1. Translate:  account for physical camera offset between side and front
      2. Rotate:     align side camera's forward axis with front camera's forward

    No scale correction is needed: left/right homographies are derived
    analytically from H_front, so the metric scale is identical across all
    three cameras and is already baked into H_front itself.

    Args:
        side_yaw_deg:       yaw of side camera relative to rover (e.g. +60 or -60)
        t_side_to_front_m:  translation [dx, dy] FROM side cam TO front cam (metres)

    Returns:
        3x3 homogeneous matrix T  such that  p_front = T @ p_side
    """
    # Rotation: side camera's axes -> front camera's axes.
    # The side camera looks in direction `side_yaw_deg` relative to rover forward.
    # Rotating by -side_yaw_deg brings it to rover forward = front camera's direction.
    yaw = np.radians(-side_yaw_deg)
    R = np.array([
        [ np.cos(yaw), np.sin(yaw), 0],
        [-np.sin(yaw), np.cos(yaw), 0],
        [0,             0,          1]
    ])

    # Translation: physical offset from side cam to front cam, in rover frame
    dx, dy = t_side_to_front_m
    T_trans = np.array([
        [1, 0, dx],
        [0, 1, dy],
        [0, 0,  1]
    ])

    # Order: first translate (to bring origins together), then rotate
    return R @ T_trans


# ─────────────────────────────────────────────────────────────────────────────
#  CANVAS MAPPING
# ─────────────────────────────────────────────────────────────────────────────

def build_canvas_transform(cfg: StitcherConfig) -> np.ndarray:
    """
    Builds the 3x3 transform that maps from the front camera's local BEV
    metric frame (metres, origin at front camera ground projection point)
    into canvas pixel coordinates.

    Canvas convention:
        row 0  = cfg.canvas_x_max (furthest forward)
        row N  = cfg.canvas_x_min (behind rover)
        col 0  = -cfg.canvas_y_max (furthest right, negative y)
        col M  = -cfg.canvas_y_min (furthest left)
    """
    ppm = cfg.canvas_ppm
    # x_m -> row:  row = (x_max - x_m) * ppm
    # y_m -> col:  col = (y_max - y_m) * ppm  (y positive = left = smaller col)
    return np.array([
        [-ppm,  0,    cfg.canvas_x_max * ppm],
        [ 0,   -ppm,  cfg.canvas_y_max * ppm],
        [ 0,    0,    1                      ]
    ], dtype=np.float64)


# ─────────────────────────────────────────────────────────────────────────────
#  BLENDING
# ─────────────────────────────────────────────────────────────────────────────

def make_valid_mask(warped: np.ndarray, is_seg: bool) -> np.ndarray:
    """
    Returns a float32 mask in [0,1] indicating which pixels contain
    real camera data vs the border fill.
    """
    if is_seg:
        # For segmentation masks, background fill = 255 (ignore label)
        # Valid pixels are anything != 255
        if warped.ndim == 3:
            gray = warped[:, :, 0]
        else:
            gray = warped
        valid = (gray != 255).astype(np.uint8) * 255
    else:
        # For BGR images, border fill = (30, 30, 30)
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) \
               if warped.ndim == 3 else warped
        valid = (gray > 40).astype(np.uint8) * 255
    return valid.astype(np.float32) / 255.0


def feather_mask(mask: np.ndarray, feather_px: int) -> np.ndarray:
    if feather_px <= 0:
        return mask
    k = feather_px * 2 + 1
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded  = cv2.erode((mask * 255).astype(np.uint8), kernel)
    blurred = cv2.GaussianBlur(eroded.astype(np.float32), (k, k), 0)
    return np.clip(blurred / 255.0, 0.0, 1.0)


def blend_into_canvas(canvas: np.ndarray,
                       acc_weight: np.ndarray,
                       warped: np.ndarray,
                       alpha: np.ndarray,
                       is_seg: bool) -> None:
    """
    Accumulates warped image into canvas using weighted blending.
    For segmentation masks, uses hard max-weight winner-takes-all
    (avoids meaningless class-label blending).
    Modifies canvas and acc_weight in-place.
    """
    a3 = alpha[:, :, np.newaxis] if warped.ndim == 3 else alpha
    if is_seg:
        # Winner-takes-all: wherever this camera's alpha > current best, overwrite
        better = alpha > acc_weight
        if warped.ndim == 3:
            canvas[better] = warped[better]
        else:
            canvas[better] = warped[better]
        acc_weight[:] = np.maximum(acc_weight, alpha)
    else:
        canvas[:] = canvas.astype(np.float32) + warped.astype(np.float32) * a3
        acc_weight[:] += alpha


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN STITCHER
# ─────────────────────────────────────────────────────────────────────────────

class BevStitcher:
    """
    Pre-computes all homographies once from:
      - H_front:  front camera image -> front camera ground frame (from CNN)
      - T_left_to_front, T_right_to_front: from hexagon geometry + yaw (analytic)
      - T_canvas: front camera ground frame -> canvas pixels

    Per-frame cost is then just three warpPerspective calls + blending.
    """

    def __init__(self,
                 H_front:      np.ndarray,
                 intrinsics_front: IntrinsicsConfig,
                 intrinsics_left:  IntrinsicsConfig,
                 intrinsics_right: IntrinsicsConfig,
                 cfg: StitcherConfig):

        self.cfg = cfg
        self.intr_front = intrinsics_front
        self.intr_left  = intrinsics_left
        self.intr_right = intrinsics_right

        canvas_h = int((cfg.canvas_x_max - cfg.canvas_x_min) * cfg.canvas_ppm)
        canvas_w = int((cfg.canvas_y_max - cfg.canvas_y_min) * cfg.canvas_ppm)
        self.canvas_size = (canvas_w, canvas_h)  # (width, height) for OpenCV

        # ── Camera positions from hexagon geometry ───────────────────────────
        pos_front, pos_left, pos_right = hexagon_camera_positions(
            cfg.hexagon_side_m,
            cfg.front_yaw_deg,
            cfg.left_yaw_deg,
            cfg.right_yaw_deg
        )

        # ── Inter-camera transforms ──────────────────────────────────────────
        t_left_to_front  = pos_front - pos_left
        t_right_to_front = pos_front - pos_right

        T_left_to_front = build_side_to_front_transform(
            side_yaw_deg      = cfg.left_yaw_deg,
            t_side_to_front_m = t_left_to_front,
        )
        T_right_to_front = build_side_to_front_transform(
            side_yaw_deg      = cfg.right_yaw_deg,
            t_side_to_front_m = t_right_to_front,
        )

        # ── Canvas mapping ───────────────────────────────────────────────────
        T_canvas = build_canvas_transform(cfg)

        # ── Final per-camera homographies: image pixel -> canvas pixel ───────
        self.H_final_front = T_canvas @ H_front
        self.H_final_left  = T_canvas @ T_left_to_front  @ H_front
        self.H_final_right = T_canvas @ T_right_to_front @ H_front

        print("[BevStitcher] Homographies built:")
        print(f"  Canvas: {canvas_w}x{canvas_h}px "
              f"({canvas_w/cfg.canvas_ppm:.1f}m x "
              f"{canvas_h/cfg.canvas_ppm:.1f}m) @ {cfg.canvas_ppm}px/m")
        print(f"  Hex apothem: {cfg.hexagon_side_m*np.sqrt(3)/2*100:.2f}cm")
        print(f"  t_left_to_front:  ({t_left_to_front[0]*100:+.2f}cm, "
              f"{t_left_to_front[1]*100:+.2f}cm)")
        print(f"  t_right_to_front: ({t_right_to_front[0]*100:+.2f}cm, "
              f"{t_right_to_front[1]*100:+.2f}cm)")

    def _undistort(self, img: np.ndarray,
                   intr: IntrinsicsConfig) -> np.ndarray:
        return cv2.undistort(img, intr.K, intr.dist)

    def _warp(self, img: np.ndarray,
               H: np.ndarray,
               is_seg: bool) -> np.ndarray:
        interp = cv2.INTER_NEAREST if is_seg else cv2.INTER_LINEAR
        fill   = 255 if is_seg else 30
        return cv2.warpPerspective(
            img, H, self.canvas_size,
            flags=interp,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(fill,) * (img.shape[2] if img.ndim == 3 else 1)
        )

    def stitch(self,
               front_raw: np.ndarray,
               left_raw:  np.ndarray,
               right_raw: np.ndarray,
               is_segmentation: bool = False,
               draw_overlay: bool = True) -> np.ndarray:
        """
        Warp and merge three camera frames into one rover-frame BEV canvas.

        Args:
            front_raw, left_raw, right_raw:
                Raw (distorted) frames from each camera, BGR or single-channel.
                For segmentation masks, each pixel is a class label (uint8).
            is_segmentation:
                False (default) = raw BGR images, use LINEAR interp + weighted blend
                True            = segmentation masks, use NEAREST interp + winner-takes-all
            draw_overlay:
                Draw distance grid, rover footprint, and scale bar on output.

        Returns:
            Merged canvas (same dtype/channels as input), rover-frame top-down view.
        """
        # 1. Undistort each camera with its own intrinsics
        f = self._undistort(front_raw, self.intr_front)
        l = self._undistort(left_raw,  self.intr_left)
        r = self._undistort(right_raw, self.intr_right)

        # 2. Warp each to canvas
        w_front = self._warp(f, self.H_final_front, is_segmentation)
        w_left  = self._warp(l, self.H_final_left,  is_segmentation)
        w_right = self._warp(r, self.H_final_right, is_segmentation)

        # 3. Build alpha masks + feather
        fp = self.cfg.blend_feather_px
        a_front = feather_mask(make_valid_mask(w_front, is_segmentation), fp)
        a_left  = feather_mask(make_valid_mask(w_left,  is_segmentation), fp)
        a_right = feather_mask(make_valid_mask(w_right, is_segmentation), fp)

        # 4. Blend / composite
        h, w = w_front.shape[:2]
        ch = w_front.shape[2] if w_front.ndim == 3 else 1

        if is_segmentation:
            # Winner-takes-all: no interpolation between class labels
            fill = 255  # ignore / background label
            canvas = np.full((h, w) if ch == 1 else (h, w, ch),
                              fill, dtype=np.uint8)
            acc_weight = np.zeros((h, w), dtype=np.float32)
            for warped, alpha in [(w_right, a_right),
                                   (w_left,  a_left),
                                   (w_front, a_front)]:  # front wins on overlap
                blend_into_canvas(canvas, acc_weight, warped, alpha, is_seg=True)
        else:
            # Weighted blend: smooth feathering in overlap zones
            canvas     = np.zeros((h, w, ch), dtype=np.float32)
            acc_weight = np.zeros((h, w),     dtype=np.float32)
            for warped, alpha in [(w_right, a_right),
                                   (w_left,  a_left),
                                   (w_front, a_front)]:
                blend_into_canvas(canvas, acc_weight, warped, alpha, is_seg=False)
            # Normalise
            safe_w = np.where(acc_weight > 0, acc_weight, 1.0)
            canvas /= safe_w[:, :, np.newaxis] if ch > 1 else safe_w
            no_data = acc_weight == 0
            canvas[no_data] = 30  # background fill
            canvas = np.clip(canvas, 0, 255).astype(np.uint8)

        if draw_overlay and not is_segmentation:
            self._draw_overlay(canvas)

        return canvas

    def _draw_overlay(self, canvas: np.ndarray) -> None:
        """Distance grid, rover footprint, and scale bar (in-place)."""
        cfg = self.cfg
        ppm = cfg.canvas_ppm
        h, w = canvas.shape[:2]

        # Forward distance lines
        for x_m in np.arange(np.ceil(cfg.canvas_x_min), cfg.canvas_x_max + 1):
            row = int((cfg.canvas_x_max - x_m) * ppm)
            if 0 <= row < h:
                col = (0, 80, 0) if x_m == 0 else (50, 50, 50)
                cv2.line(canvas, (0, row), (w, row), col, 1)
                cv2.putText(canvas, f"{x_m:.0f}m", (4, max(row - 3, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (130, 130, 130), 1)

        # Lateral lines
        for y_m in np.arange(np.ceil(cfg.canvas_y_min), cfg.canvas_y_max + 1):
            col = int((cfg.canvas_y_max - y_m) * ppm)
            if 0 <= col < w:
                colour = (0, 80, 0) if y_m == 0 else (50, 50, 50)
                cv2.line(canvas, (col, 0), (col, h), colour, 1)

        # Rover footprint (67cm wide, 50cm long, centred at x=0, y=0)
        rw, rl = 0.67, 0.50
        rx1 = int((cfg.canvas_y_max + rw/2) * ppm)
        rx2 = int((cfg.canvas_y_max - rw/2) * ppm)
        ry1 = int((cfg.canvas_x_max + rl/2) * ppm)
        ry2 = int((cfg.canvas_x_max - rl/2) * ppm)
        cv2.rectangle(canvas,
                      (min(rx1,rx2), min(ry1,ry2)),
                      (max(rx1,rx2), max(ry1,ry2)),
                      (0, 200, 0), 2)

        # 1m scale bar
        cv2.line(canvas, (10, h-15), (10 + ppm, h-15), (0, 200, 0), 2)
        cv2.putText(canvas, "1m", (12, h-18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Stitch three camera BEV images into one rover-frame canvas."
    )
    p.add_argument("--front",  required=False, help="Front camera image")
    p.add_argument("--left",   required=False, help="Left camera image")
    p.add_argument("--right",  required=False, help="Right camera image")
    p.add_argument("--H_json", default="bev_H.json",
                    help="JSON file with H_front matrix under key 'front'")
    p.add_argument("--intr_front", default=None,
                    help="intrinsics_pinhole.json for front camera "
                         "(omit if images already undistorted)")
    p.add_argument("--intr_left",  default=None,
                    help="intrinsics_pinhole.json for left camera")
    p.add_argument("--intr_right", default=None,
                    help="intrinsics_pinhole.json for right camera")
    p.add_argument("--seg", action="store_true",
                    help="Input images are segmentation masks "
                         "(uses NEAREST interp, winner-takes-all blend)")
    p.add_argument("--out", default="merged_bev.png")
    args = p.parse_args()

    # Load H_front
    with open(args.H_json) as f:
        d = json.load(f)
    H_front = np.array(d["front"]["H"] if "H" in d["front"] else d["front"])

    cfg = StitcherConfig()

    if not (args.front and args.left and args.right):
        print("[ERROR] Provide --front, --left, and --right.")
        return

    intr_front = IntrinsicsConfig.from_json(args.intr_front) \
                 if args.intr_front else IntrinsicsConfig.identity()
    intr_left  = IntrinsicsConfig.from_json(args.intr_left)  \
                 if args.intr_left  else IntrinsicsConfig.identity()
    intr_right = IntrinsicsConfig.from_json(args.intr_right) \
                 if args.intr_right else IntrinsicsConfig.identity()

    stitcher = BevStitcher(H_front, intr_front, intr_left, intr_right, cfg)

    front_img = cv2.imread(args.front)
    left_img  = cv2.imread(args.left)
    right_img = cv2.imread(args.right)

    merged = stitcher.stitch(front_img, left_img, right_img,
                              is_segmentation=args.seg)
    cv2.imwrite(args.out, merged)
    print(f"[SAVED] {args.out}")

    cv2.namedWindow("Merged BEV", cv2.WINDOW_NORMAL)
    cv2.imshow("Merged BEV", merged)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
