"""
bev_stitch.py
=============
Hybrid three-camera BEV stitcher:
  1. Extrinsics (hexagon geometry + yaw) gives initial coarse alignment
  2. ORB feature matching in the overlap zone refines the residual error ONCE
     at startup, producing a correction transform per camera pair
  3. Every subsequent frame uses the corrected homographies directly --
     zero feature matching cost at runtime

Works identically for raw BGR images (visualization) and segmentation
masks (occupancy grid) -- same corrected homographies, different
interpolation and blending strategy.

PHYSICAL SETUP
──────────────
  Hexagon side : 6 cm
  All cameras  : height 83 cm, same pole
  Front  : yaw   0°
  Left   : yaw +60°
  Right  : yaw -60°

USAGE
──────
  # One-time startup (takes ~1 second):
  stitcher = BevStitcher.build(
      H_front        = your_cnn_H,
      front_frame    = first_front_image,
      left_frame     = first_left_image,
      right_frame    = first_right_image,
      intr_front     = Intrinsics.from_json("intr_front.json"),
      intr_left      = Intrinsics.from_json("intr_left.json"),
      intr_right     = Intrinsics.from_json("intr_right.json"),
  )

  # Per-frame (very fast, just warpPerspective + blend):
  merged_raw = stitcher.stitch(front, left, right)
  merged_seg = stitcher.stitch(front_seg, left_seg, right_seg,
                                is_segmentation=True)
"""

import cv2
import numpy as np
import json
from dataclasses import dataclass, field
from typing import Optional, Tuple

import json, numpy as np

# ── Save refined homographies after build ─────────────────────
def save_refined_H(stitcher, path="bev_H_refined.json"):
    data = {
        "front": stitcher.H_fc.tolist(),
        "left":  stitcher.H_lc.tolist(),
        "right": stitcher.H_rc.tolist(),
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[SAVED] {path}")

# ── Load and use directly (skip ORB on next run) ───────────────
def load_refined_H(path="bev_H_refined.json"):
    with open(path) as f:
        d = json.load(f)
    return (np.array(d["front"]),
            np.array(d["left"]),
            np.array(d["right"]))

# ── Bypass BevStitcher.build() using saved H matrices ─────────
class BevStitcherFast:
    """
    Lightweight stitcher that uses pre-computed homographies directly.
    No ORB, no feature matching — just warp + blend every frame.
    Use this after you have run BevStitcher.build() once and saved the H.
    """
    def __init__(self, H_fc, H_lc, H_rc,
                 intr_front, intr_left, intr_right,
                 cfg: StitcherConfig):
        self.H_fc       = H_fc
        self.H_lc       = H_lc
        self.H_rc       = H_rc
        self.intr_front = intr_front
        self.intr_left  = intr_left
        self.intr_right = intr_right
        self.cfg        = cfg
        canvas_h = int((cfg.canvas_x_max - cfg.canvas_x_min) * cfg.canvas_ppm)
        canvas_w = int((cfg.canvas_y_max - cfg.canvas_y_min) * cfg.canvas_ppm)
        self.canvas_size = (canvas_w, canvas_h)

    def stitch(self, front_raw, left_raw, right_raw,
               is_segmentation=False, draw_overlay=True):
        # Exactly the same stitch logic as BevStitcher.stitch()
        # but using the pre-loaded H matrices
        from bev_stitch_1_ import (BevStitcher, _feather,
                                    _valid_mask, StitcherConfig)
        # Reuse the existing stitch method via delegation
        self.__class__ = BevStitcher
        self.canvas_size = self.canvas_size
        return BevStitcher.stitch(
            self, front_raw, left_raw, right_raw,
            is_segmentation=is_segmentation,
            draw_overlay=draw_overlay)

# ─────────────────────────────────────────────────────────────────────────────
#  INTRINSICS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Intrinsics:
    K:    np.ndarray
    dist: np.ndarray

    @staticmethod
    def from_json(path: str) -> "Intrinsics":
        with open(path) as f:
            d = json.load(f)
        return Intrinsics(
            K    = np.array(d["K"],    dtype=np.float64),
            dist = np.array(d.get("dist", d.get("DIST")), dtype=np.float64)
        )

    @staticmethod
    def identity() -> "Intrinsics":
        return Intrinsics(K=np.eye(3), dist=np.zeros((1, 5)))


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StitcherConfig:
    # Physical geometry
    hexagon_side_m: float = 0.06
    left_yaw_deg:   float =  60.0
    right_yaw_deg:  float = -60.0

    # Output canvas (rover frame: x=fwd positive, y=left positive)
    canvas_x_min: float = -1.5
    canvas_x_max: float =  5.5
    canvas_y_min: float = -4.5
    canvas_y_max: float =  4.5
    canvas_ppm:   int   = 100

    # Blending
    feather_px: int = 30

    # Undistortion
    skip_undistort: bool = False
    # Set True if your CNN was trained on raw (distorted) images.
    # Set False (default) if CNN was trained on undistorted images.

    # ORB refinement
    orb_n_features:    int   = 2000   # more features = more robust in overlap
    orb_min_matches:   int   = 20     # minimum good matches to trust refinement
    orb_lowe_ratio:    float = 0.75   # Lowe's ratio test threshold
    orb_ransac_thresh: float = 5.0    # RANSAC inlier threshold (pixels)

    # Overlap region for feature matching (in canvas pixels, relative to
    # the boundary between adjacent cameras).
    # Only features inside this band are used for refinement.
    overlap_band_px: int = 150


# ─────────────────────────────────────────────────────────────────────────────
#  GEOMETRY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _face_pos(side_m: float, yaw_deg: float) -> np.ndarray:
    a = side_m * np.sqrt(3) / 2
    return a * np.array([np.cos(np.radians(yaw_deg)),
                          np.sin(np.radians(yaw_deg))])


def _side_to_front_T(side_yaw_deg: float,
                      t_side_to_front: np.ndarray) -> np.ndarray:
    """3x3 ground-plane rigid: side cam frame -> front cam frame."""
    yaw = np.radians(-side_yaw_deg)
    R = np.array([[ np.cos(yaw), np.sin(yaw), 0],
                   [-np.sin(yaw), np.cos(yaw), 0],
                   [ 0,           0,           1]])
    T = np.array([[1, 0, t_side_to_front[0]],
                   [0, 1, t_side_to_front[1]],
                   [0, 0, 1                 ]])
    return R @ T


def _canvas_T(cfg: StitcherConfig) -> np.ndarray:
    """3x3: front cam ground frame (metres) -> canvas pixels."""
    ppm = cfg.canvas_ppm
    return np.array([[-ppm, 0,   cfg.canvas_x_max * ppm],
                      [0,  -ppm, cfg.canvas_y_max * ppm],
                      [0,   0,   1                     ]], dtype=np.float64)


# ─────────────────────────────────────────────────────────────────────────────
#  ORB REFINEMENT
# ─────────────────────────────────────────────────────────────────────────────

def _make_overlap_mask(canvas_shape: Tuple[int, int],
                        boundary_col: int,
                        band_px: int,
                        side: str) -> np.ndarray:
    """
    Creates a mask covering only the overlap band near the seam.
    side='left'  -> mask covers [boundary - band, boundary]
    side='right' -> mask covers [boundary, boundary + band]
    This focuses feature matching only where both cameras share ground,
    avoiding false matches from non-overlapping regions.
    """
    h, w = canvas_shape
    mask = np.zeros((h, w), dtype=np.uint8)
    if side == 'left':
        c1 = max(0, boundary_col - band_px)
        c2 = boundary_col
    else:
        c1 = boundary_col
        c2 = min(w, boundary_col + band_px)
    mask[:, c1:c2] = 255
    return mask


def _orb_refine(warp_ref: np.ndarray,
                 warp_src: np.ndarray,
                 overlap_mask_ref: np.ndarray,
                 overlap_mask_src: np.ndarray,
                 cfg: StitcherConfig) -> Tuple[Optional[np.ndarray], int]:
    """
    Estimates the RESIDUAL rigid correction (translation + rotation)
    between two already-extrinsics-aligned BEV images.

    warp_ref: front camera warped BEV (reference, stays fixed)
    warp_src: left or right camera warped BEV (gets corrected)
    overlap_mask_*: where to look for features (the overlap band only)

    Returns (correction_3x3, n_inliers).
    correction_3x3 is None if too few matches found.
    """
    orb = cv2.ORB_create(nfeatures=cfg.orb_n_features)

    # Convert to grayscale for detection
    gray_ref = cv2.cvtColor(warp_ref, cv2.COLOR_BGR2GRAY) \
               if warp_ref.ndim == 3 else warp_ref.copy()
    gray_src = cv2.cvtColor(warp_src, cv2.COLOR_BGR2GRAY) \
               if warp_src.ndim == 3 else warp_src.copy()

    # Detect + describe only in the overlap band
    kp_ref, des_ref = orb.detectAndCompute(gray_ref, overlap_mask_ref)
    kp_src, des_src = orb.detectAndCompute(gray_src, overlap_mask_src)

    if des_ref is None or des_src is None:
        print("[ORB] No descriptors found in overlap zone.")
        return None, 0
    if len(kp_ref) < 8 or len(kp_src) < 8:
        print(f"[ORB] Too few keypoints: ref={len(kp_ref)} src={len(kp_src)}")
        return None, 0

    # BFMatcher with Hamming (correct for ORB binary descriptors)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw_matches = bf.knnMatch(des_src, des_ref, k=2)

    # Lowe's ratio test to filter ambiguous matches
    good = []
    for m_pair in raw_matches:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < cfg.orb_lowe_ratio * n.distance:
                good.append(m)

    print(f"[ORB] Matches after Lowe's ratio test: {len(good)}")

    if len(good) < cfg.orb_min_matches:
        print(f"[ORB] Too few matches ({len(good)} < {cfg.orb_min_matches}). "
              f"Skipping refinement -- using extrinsics-only alignment.")
        return None, len(good)

    pts_src = np.float32([kp_src[m.queryIdx].pt for m in good])
    pts_ref = np.float32([kp_ref[m.trainIdx].pt for m in good])

    # Estimate RIGID transform (translation + rotation, NO scale, NO shear).
    # Using estimateAffinePartial2D rather than findHomography because:
    #   - The residual misalignment is small (extrinsics already got us close)
    #   - A rigid transform has only 4 DOF -- much more constrained and stable
    #     than a full 8-DOF homography, less prone to degenerate solutions
    #   - Scale between cameras is already fixed by the extrinsics geometry
    M, inlier_mask = cv2.estimateAffinePartial2D(
        pts_src, pts_ref,
        method=cv2.RANSAC,
        ransacReprojThreshold=cfg.orb_ransac_thresh,
        confidence=0.99
    )

    n_inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    print(f"[ORB] RANSAC inliers: {n_inliers}/{len(good)}")

    if M is None or n_inliers < cfg.orb_min_matches // 2:
        print("[ORB] RANSAC failed or too few inliers. "
              "Using extrinsics-only alignment.")
        return None, n_inliers

    # Convert 2x3 affine to 3x3 homogeneous
    correction = np.eye(3, dtype=np.float64)
    correction[:2, :] = M

    # Log what the correction actually looks like
    tx, ty = M[0, 2], M[1, 2]
    angle  = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    print(f"[ORB] Residual correction: "
          f"tx={tx:+.1f}px  ty={ty:+.1f}px  rot={angle:+.2f}deg")

    return correction, n_inliers


# ─────────────────────────────────────────────────────────────────────────────
#  BLENDING
# ─────────────────────────────────────────────────────────────────────────────

def _valid_mask(warped: np.ndarray, is_seg: bool) -> np.ndarray:
    gray = warped[:, :, 0] if warped.ndim == 3 else warped
    return ((gray != 255) if is_seg else (gray > 40)).astype(np.float32)


def _feather(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    k = px * 2 + 1
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded  = cv2.erode((mask * 255).astype(np.uint8), kernel)
    blurred = cv2.GaussianBlur(eroded.astype(np.float32), (k, k), 0)
    return np.clip(blurred / 255.0, 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN STITCHER CLASS
# ─────────────────────────────────────────────────────────────────────────────

class BevStitcher:
    """
    Build once at startup (includes ORB refinement pass).
    Call stitch() every frame -- no feature matching at runtime.
    """

    def __init__(self,
                 H_fc: np.ndarray,          # front: image -> canvas (final)
                 H_lc: np.ndarray,          # left:  image -> canvas (final)
                 H_rc: np.ndarray,          # right: image -> canvas (final)
                 intr_front: Intrinsics,
                 intr_left:  Intrinsics,
                 intr_right: Intrinsics,
                 cfg: StitcherConfig,
                 canvas_size: Tuple[int, int]):
        self.H_fc        = H_fc
        self.H_lc        = H_lc
        self.H_rc        = H_rc
        self.intr_front  = intr_front
        self.intr_left   = intr_left
        self.intr_right  = intr_right
        self.cfg         = cfg
        self.canvas_size = canvas_size   # (width, height) for OpenCV

    @classmethod
    def build(cls,
              H_front:     np.ndarray,
              front_frame: np.ndarray,
              left_frame:  np.ndarray,
              right_frame: np.ndarray,
              intr_front:  Intrinsics        = None,
              intr_left:   Intrinsics        = None,
              intr_right:  Intrinsics        = None,
              cfg:         StitcherConfig    = None) -> "BevStitcher":
        """
        Factory method. Call once at startup.

        Steps:
          1. Build initial homographies from extrinsics (hexagon + yaw)
          2. Warp the provided frames into the canvas
          3. Run ORB in each overlap band to find residual correction
          4. Compose correction into the final per-camera homographies
          5. Return a BevStitcher ready for per-frame stitch() calls
        """
        cfg        = cfg or StitcherConfig()
        intr_front = intr_front or Intrinsics.identity()
        intr_left  = intr_left  or Intrinsics.identity()
        intr_right = intr_right or Intrinsics.identity()

        canvas_h = int((cfg.canvas_x_max - cfg.canvas_x_min) * cfg.canvas_ppm)
        canvas_w = int((cfg.canvas_y_max - cfg.canvas_y_min) * cfg.canvas_ppm)
        canvas_size = (canvas_w, canvas_h)

        # ── Step 1: initial extrinsics-based homographies ────────────────────
        pos_front = _face_pos(cfg.hexagon_side_m, 0.0)
        pos_left  = _face_pos(cfg.hexagon_side_m, cfg.left_yaw_deg)
        pos_right = _face_pos(cfg.hexagon_side_m, cfg.right_yaw_deg)

        T_lf      = _side_to_front_T(cfg.left_yaw_deg,  pos_front - pos_left)
        T_rf      = _side_to_front_T(cfg.right_yaw_deg, pos_front - pos_right)
        T_canvas  = _canvas_T(cfg)

        H_fc_init = T_canvas @ H_front
        H_lc_init = T_canvas @ T_lf @ H_front
        H_rc_init = T_canvas @ T_rf @ H_front

        # ── Step 2: warp startup frames for ORB ─────────────────────────────
        def undistort(img, intr):
            if cfg.skip_undistort:
                return img
            return cv2.undistort(img, intr.K, intr.dist)

        def warp_bgr(img, H):
            return cv2.warpPerspective(img, H, canvas_size,
                                        flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT,
                                        borderValue=(30, 30, 30))

        wf = warp_bgr(undistort(front_frame, intr_front), H_fc_init)
        wl = warp_bgr(undistort(left_frame,  intr_left),  H_lc_init)
        wr = warp_bgr(undistort(right_frame, intr_right), H_rc_init)

        # ── Step 3: ORB refinement in overlap bands ──────────────────────────
        # Seam between front and left cameras:
        # In rover frame, left camera covers y > 0 (left side).
        # In canvas, y=0 maps to col = canvas_y_max * ppm.
        # Seam col for front/left is approximately at canvas centre (y=0 line).
        seam_col = int(cfg.canvas_y_max * cfg.canvas_ppm)  # y=0 in canvas
        band     = cfg.overlap_band_px

        print("\n[BevStitcher] Running ORB refinement on startup frame...")
        print(f"  Canvas: {canvas_w}x{canvas_h}px  seam_col={seam_col}")

        # Left overlap: front right half / left camera left half
        mask_f_for_left = _make_overlap_mask(
            (canvas_h, canvas_w), seam_col, band, side='right')
        mask_l_for_left = _make_overlap_mask(
            (canvas_h, canvas_w), seam_col, band, side='left')

        print("  Front <-> Left:")
        corr_l, n_l = _orb_refine(wf, wl, mask_f_for_left, mask_l_for_left, cfg)

        # Right overlap: front left half / right camera right half
        mask_f_for_right = _make_overlap_mask(
            (canvas_h, canvas_w), seam_col, band, side='left')
        mask_r_for_right = _make_overlap_mask(
            (canvas_h, canvas_w), seam_col, band, side='right')

        print("  Front <-> Right:")
        corr_r, n_r = _orb_refine(wf, wr, mask_f_for_right, mask_r_for_right, cfg)

        # ── Step 4: compose correction into final homographies ───────────────
        # correction is a canvas-space 2D rigid transform (pixels -> pixels)
        # H_final = correction @ H_init   (applied after the warp)
        # Equivalently, the corrected warpPerspective matrix absorbs it:
        # warp(img, H_final) == correction applied to warp(img, H_init)
        H_lc_final = (corr_l @ H_lc_init) if corr_l is not None else H_lc_init
        H_rc_final = (corr_r @ H_rc_init) if corr_r is not None else H_rc_init

        print(f"\n[BevStitcher] Ready.")
        print(f"  Left  correction: {'applied' if corr_l is not None else 'SKIPPED (extrinsics only)'}")
        print(f"  Right correction: {'applied' if corr_r is not None else 'SKIPPED (extrinsics only)'}")

        return cls(H_fc_init, H_lc_final, H_rc_final,
                    intr_front, intr_left, intr_right,
                    cfg, canvas_size)

    # ── per-frame API ────────────────────────────────────────────────────────

    def _undistort(self, img, intr):
        if self.cfg.skip_undistort:
            return img
        return cv2.undistort(img, intr.K, intr.dist)

    def _warp(self, img, H, is_seg):
        fill = 255 if is_seg else 30
        return cv2.warpPerspective(
            img, H, self.canvas_size,
            flags       = cv2.INTER_NEAREST if is_seg else cv2.INTER_LINEAR,
            borderMode  = cv2.BORDER_CONSTANT,
            borderValue = (fill,) * (img.shape[2] if img.ndim == 3 else 1)
        )

    def stitch(self,
               front_raw: np.ndarray,
               left_raw:  np.ndarray,
               right_raw: np.ndarray,
               is_segmentation: bool = False,
               draw_overlay:    bool = True) -> np.ndarray:
        """
        Per-frame merge. No feature matching here -- just warp + blend.

        front/left/right_raw : raw camera frames (BGR or single-channel mask)
        is_segmentation      : True for segmentation masks
        draw_overlay         : add grid + rover box (BGR only)
        """
        f = self._undistort(front_raw, self.intr_front)
        l = self._undistort(left_raw,  self.intr_left)
        r = self._undistort(right_raw, self.intr_right)

        wf = self._warp(f, self.H_fc, is_segmentation)
        wl = self._warp(l, self.H_lc, is_segmentation)
        wr = self._warp(r, self.H_rc, is_segmentation)

        fp = self.cfg.feather_px
        af = _feather(_valid_mask(wf, is_segmentation), fp)
        al = _feather(_valid_mask(wl, is_segmentation), fp)
        ar = _feather(_valid_mask(wr, is_segmentation), fp)

        h, w = wf.shape[:2]
        ch = wf.shape[2] if wf.ndim == 3 else 1

        if is_segmentation:
            canvas     = np.full((h, w) if ch == 1 else (h, w, ch),
                                  255, dtype=np.uint8)
            best_alpha = np.zeros((h, w), dtype=np.float32)
            for warp, alpha in [(wr, ar), (wl, al), (wf, af)]:
                better = alpha > best_alpha
                canvas[better] = warp[better]
                best_alpha = np.maximum(best_alpha, alpha)
        else:
            acc_col = np.zeros((h, w, ch), dtype=np.float32)
            acc_w   = np.zeros((h, w),     dtype=np.float32)
            for warp, alpha in [(wr, ar), (wl, al), (wf, af)]:
                acc_col += warp.astype(np.float32) * alpha[:, :, np.newaxis]
                acc_w   += alpha
            safe = np.where(acc_w > 0, acc_w, 1.0)
            result = acc_col / safe[:, :, np.newaxis]
            result[acc_w == 0] = 30
            canvas = np.clip(result, 0, 255).astype(np.uint8)

        if draw_overlay and not is_segmentation:
            self._overlay(canvas)
        return canvas

    def _overlay(self, canvas):
        cfg = self.cfg
        ppm = cfg.canvas_ppm
        h, w = canvas.shape[:2]
        for x in np.arange(np.ceil(cfg.canvas_x_min), cfg.canvas_x_max + 1):
            row = int((cfg.canvas_x_max - x) * ppm)
            if 0 <= row < h:
                cv2.line(canvas, (0, row), (w, row),
                         (0,80,0) if x == 0 else (50,50,50), 1)
                cv2.putText(canvas, f"{x:.0f}m", (4, max(row-3,10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120,120,120), 1)
        for y in np.arange(np.ceil(cfg.canvas_y_min), cfg.canvas_y_max + 1):
            col = int((cfg.canvas_y_max - y) * ppm)
            if 0 <= col < w:
                cv2.line(canvas, (col, 0), (col, h),
                         (0,80,0) if y == 0 else (50,50,50), 1)
        cx = int(cfg.canvas_y_max * ppm)
        cy = int(cfg.canvas_x_max * ppm)
        cv2.rectangle(canvas,
                      (cx - int(0.335*ppm), cy - int(0.25*ppm)),
                      (cx + int(0.335*ppm), cy + int(0.25*ppm)),
                      (0, 200, 0), 2)
        cv2.line(canvas, (10, h-15), (10+ppm, h-15), (0,200,0), 2)
        cv2.putText(canvas, "1m", (12, h-18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,200,0), 1)


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    p = argparse.ArgumentParser(
        description="Stitch three BEV images: extrinsics + ORB refinement.")
    p.add_argument("--front",          required=True)
    p.add_argument("--left",           required=True)
    p.add_argument("--right",          required=True)
    p.add_argument("--H_json",         default="bev_H.json")
    p.add_argument("--intr_front",     default=None)
    p.add_argument("--intr_left",      default=None)
    p.add_argument("--intr_right",     default=None)
    p.add_argument("--skip_undistort", action="store_true")
    p.add_argument("--seg",            action="store_true")
    p.add_argument("--out",            default="merged_bev.png")
    args = p.parse_args()

    with open(args.H_json) as f:
        d = json.load(f)
    entry   = d.get("front", d)
    H_front = np.array(entry["H"] if "H" in entry else entry)

    intr = lambda path: Intrinsics.from_json(path) if path \
                        else Intrinsics.identity()

    front_img = cv2.imread(args.front)
    left_img  = cv2.imread(args.left)
    right_img = cv2.imread(args.right)

    cfg = StitcherConfig(skip_undistort=args.skip_undistort)

    stitcher = BevStitcher.build(
        H_front      = H_front,
        front_frame  = front_img,
        left_frame   = left_img,
        right_frame  = right_img,
        intr_front   = intr(args.intr_front),
        intr_left    = intr(args.intr_left),
        intr_right   = intr(args.intr_right),
        cfg          = cfg
    )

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
