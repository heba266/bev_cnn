"""
Bird's Eye View (BEV) Transform via Homography
================================================
Configured with YOUR real calibration parameters:

  Intrinsics  : fx=397.780, fy=398.595, cx=611.335, cy=337.076
  Distortion  : k1=0.011484, k2=-0.032800, p1=-0.001237, p2=-0.000721, k3=0.005989
  Extrinsics  : height=0.58 m, pitch=45°, yaw=0°, roll=0°

Theory
------
A 3D point on the ground plane satisfies Y=0 (world coords).
Projection through the camera collapses to a 3×3 homography:

    H_cam = K · [r₀ | r₂ | t]

where r₀, r₂ are columns 0 and 2 of R (world→camera rotation).
Inverting gives image pixels → ground-plane metres.
A second affine maps ground metres → BEV pixels (scale + centering).

Usage
-----
    python bev_transform.py                   # synthetic chessboard demo
    python bev_transform.py --image road.jpg  # warp a real image
    python bev_transform.py --image road.jpg --undistort  # undistort first
"""

import argparse
import numpy as np
import cv2

# ============================================================
#  YOUR CALIBRATION PARAMETERS  (edit here if they change)
# ============================================================

# -- Intrinsics --
K = np.array([
    [397.78021817,   0.0,          611.3346216],
    [  0.0,        398.59493592,  337.07613534],
    [  0.0,          0.0,           1.0       ]
], dtype=np.float64)

# -- Distortion coefficients [k1, k2, p1, p2, k3] --
DIST = np.array([0.011484, -0.032800, -0.001237, -0.000721, 0.005989],
                dtype=np.float64)

# -- Image resolution (from cx/cy × 2, rounded to nearest common res) --
IMG_W, IMG_H = 1222, 674   # px  (adjust if your actual capture differs)

# -- Extrinsics --
CAM_HEIGHT = 0.58   # metres above ground plane
PITCH_DEG  = 45.0   # downward tilt (positive = nose-down)
YAW_DEG    = 0.0
ROLL_DEG   = 0.0

# -- BEV output settings --
BEV_SIZE  = (800, 800)   # pixels (W, H)
BEV_SCALE = 200.0        # pixels per metre  → 1 px ≈ 0.5 cm

# ============================================================


# ------------------------------------------------------------
#  Core math
# ------------------------------------------------------------

def rotation_from_euler(pitch_deg: float,
                         yaw_deg:   float,
                         roll_deg:  float) -> np.ndarray:
    """
    3×3 rotation matrix (world → camera), ZXY extrinsic convention.
    Pitch rotates around X (tilts camera down when positive).
    """
    p = np.radians(pitch_deg)
    y = np.radians(yaw_deg)
    r = np.radians(roll_deg)

    Rx = np.array([[1,  0,           0          ],
                   [0,  np.cos(p), -np.sin(p)  ],
                   [0,  np.sin(p),  np.cos(p)  ]])

    Ry = np.array([[ np.cos(r), 0, np.sin(r)],
                   [ 0,         1, 0         ],
                   [-np.sin(r), 0, np.cos(r)]])

    Rz = np.array([[np.cos(y), -np.sin(y), 0],
                   [np.sin(y),  np.cos(y), 0],
                   [0,          0,          1]])

    return Rz @ Rx @ Ry


def build_extrinsics(pitch_deg, yaw_deg, roll_deg, cam_height):
    """
    Build R and t from Euler angles + camera height above Y=0 ground.

    World convention:  X→right, Y→up, Z→forward
    Camera sits at world position [0, cam_height, 0].
    t = -R @ cam_origin   (world→camera translation)
    """
    R = rotation_from_euler(pitch_deg, yaw_deg, roll_deg)
    cam_origin = np.array([0.0, cam_height, 0.0])
    t = -R @ cam_origin
    return R, t


def homography_from_KRt(K: np.ndarray,
                          R: np.ndarray,
                          t: np.ndarray) -> np.ndarray:
    """
    3×3 homography: image pixel → ground plane (Y=0).

    Derivation: drop Y column of R since Y=0 on the ground.
        H = K · [r₀ | r₂ | t]
    Inverse maps image pixels to ground-plane coords [X, Z, 1].
    """
    r0 = R[:, 0:1]
    r2 = R[:, 2:3]
    tv = t.reshape(3, 1)
    H = K @ np.hstack([r0, r2, tv])
    return H


def bev_homography(K: np.ndarray,
                    R: np.ndarray,
                    t: np.ndarray,
                    bev_scale: float,
                    bev_size:  tuple) -> np.ndarray:
    """
    Full image-pixel → BEV-pixel homography.

    Steps:
      1. H_cam2gnd  : image px  → ground metres [X, Z]
      2. H_gnd2bev  : ground metres → BEV px  (scale + centre shift)
      3. H_bev = H_gnd2bev @ H_cam2gnd
    """
    H_cam2gnd = np.linalg.inv(homography_from_KRt(K, R, t))

    W, H = bev_size
    cx, cy = W / 2.0, H / 2.0

    # X→right, Z→forward (forward = up in image, so v-axis is flipped)
    H_gnd2bev = np.array([
        [ bev_scale,  0,          cx],
        [ 0,         -bev_scale,  cy],
        [ 0,          0,          1 ]
    ], dtype=np.float64)

    return H_gnd2bev @ H_cam2gnd


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 3×3 homography H to (N,2) array of points."""
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    out_h = (H @ pts_h.T).T
    return out_h[:, :2] / out_h[:, 2:3]


def undistort_image(img: np.ndarray,
                     K:   np.ndarray,
                     dist: np.ndarray) -> tuple:
    """
    Remove lens distortion and return the undistorted image plus
    the refined camera matrix for the undistorted image.
    """
    h, w = img.shape[:2]
    K_new, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h),
                                                alpha=0, newImgSize=(w, h))
    undist = cv2.undistort(img, K, dist, None, K_new)
    return undist, K_new


def warp_to_bev(image: np.ndarray,
                H_bev: np.ndarray,
                bev_size: tuple) -> np.ndarray:
    """Warp camera image to BEV using precomputed homography."""
    W, H = bev_size
    return cv2.warpPerspective(image, H_bev, (W, H),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0, 0, 0))


# ------------------------------------------------------------
#  Annotation helpers
# ------------------------------------------------------------

def draw_bev_grid(bev_img: np.ndarray,
                   bev_scale: float,
                   bev_size: tuple,
                   max_dist_m: float = 3.0) -> np.ndarray:
    """Draw metric grid, distance circles, and axis lines on BEV image."""
    out = bev_img.copy()
    W, H = bev_size
    cx, cy = W // 2, H // 2
    grid_col  = (70,  70,  70)
    ring_col  = (100, 100, 100)
    axis_col  = (50,  50,  200)
    label_col = (200, 200, 200)

    # Vertical / horizontal grid every 0.5 m
    step_px = int(bev_scale * 0.5)
    for dx in range(-W, W, step_px):
        cv2.line(out, (cx + dx, 0), (cx + dx, H), grid_col, 1)
    for dy in range(-H, H, step_px):
        cv2.line(out, (0, cy + dy), (W, cy + dy), grid_col, 1)

    # Axes
    cv2.line(out, (cx, 0), (cx, H), axis_col, 1)
    cv2.line(out, (0,  cy), (W, cy), axis_col, 1)

    # Distance rings + labels
    d = 0.5
    while d <= max_dist_m:
        r = int(d * bev_scale)
        cv2.circle(out, (cx, cy), r, ring_col, 1)
        cv2.putText(out, f"{d:.1f}m", (cx + r + 3, cy - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, label_col, 1)
        d += 0.5

    # Camera position marker
    cv2.circle(out, (cx, cy), 5, (0, 255, 255), -1)
    cv2.putText(out, "CAM", (cx + 7, cy + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    cv2.putText(out, "BEV  (forward = UP)", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 1)
    return out


# ------------------------------------------------------------
#  Main demo
# ------------------------------------------------------------

def demo(image_path: str = None, apply_undistort: bool = False):

    # ── Build extrinsics ────────────────────────────────────────────────
    R, t = build_extrinsics(PITCH_DEG, YAW_DEG, ROLL_DEG, CAM_HEIGHT)

    print("=" * 60)
    print("YOUR CAMERA PARAMETERS")
    print("=" * 60)
    print(f"\nIntrinsic matrix K:")
    print(K)
    print(f"\nDistortion coefficients:")
    print(DIST)
    print(f"\nExtrinsics:")
    print(f"  Height : {CAM_HEIGHT} m")
    print(f"  Pitch  : {PITCH_DEG}°  Yaw: {YAW_DEG}°  Roll: {ROLL_DEG}°")
    print(f"\nR (world→camera):")
    print(np.round(R, 5))
    print(f"\nt (translation):")
    print(np.round(t, 5))

    # ── Compute BEV homography ──────────────────────────────────────────
    # If we undistort first, the effective K changes → use K_new
    # For now, compute with original K; will refine below if undistorting
    H_bev = bev_homography(K, R, t, BEV_SCALE, BEV_SIZE)

    print(f"\nH_bev (image px → BEV px):")
    print(np.round(H_bev, 5))

    # ── Ground-point verification ───────────────────────────────────────
    print("\n── Ground-point round-trip check ──")
    gnd_pts = np.array([
        [0.0,  0.5],   # 0.5 m ahead, centre
        [0.0,  1.0],   # 1.0 m ahead, centre
        [0.3,  1.0],   # 1.0 m ahead, 30 cm right
        [-0.3, 1.0],   # 1.0 m ahead, 30 cm left
        [0.0,  2.0],   # 2.0 m ahead, centre
    ])

    def project_3d(K_, R_, t_, xz):
        pts3d = np.hstack([xz[:, 0:1],
                            np.zeros((len(xz), 1)),
                            xz[:, 1:2]])
        cam   = (R_ @ pts3d.T).T + t_
        img_h = (K_ @ cam.T).T
        return img_h[:, :2] / img_h[:, 2:3]

    img_pts = project_3d(K, R, t, gnd_pts)
    bev_pts = apply_homography(H_bev, img_pts)

    print(f"  {'World (X,Z) m':>18}  {'Image (u,v) px':>20}  {'BEV (u,v) px':>20}")
    for (x, z), ip, bp in zip(gnd_pts, img_pts, bev_pts):
        print(f"  ({x:+.2f}, {z:.2f})       →  "
              f"({ip[0]:7.1f}, {ip[1]:7.1f})  →  "
              f"({bp[0]:7.1f}, {bp[1]:7.1f})")

    # ── Image warp ──────────────────────────────────────────────────────
    if image_path:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot open: {image_path}")
        img = cv2.resize(img, (IMG_W, IMG_H))
    else:
        # Synthetic chessboard (stand-in for ground plane)
        img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        sq = 50
        for row in range(IMG_H // sq + 1):
            for col in range(IMG_W // sq + 1):
                if (row + col) % 2 == 0:
                    y0 = row * sq;  y1 = min(y0 + sq, IMG_H)
                    x0 = col * sq;  x1 = min(x0 + sq, IMG_W)
                    img[y0:y1, x0:x1] = 210
        cv2.line(img, (0, IMG_H // 2), (IMG_W, IMG_H // 2), (0, 0, 255), 2)
        cv2.putText(img, "Synthetic camera view", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
        cv2.putText(img,
                    f"fx={K[0,0]:.1f} fy={K[1,1]:.1f}  "
                    f"pitch={PITCH_DEG}deg  h={CAM_HEIGHT}m",
                    (20, IMG_H - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)

    # Optional: undistort before warping
    H_bev_final = H_bev
    if apply_undistort:
        img, K_new = undistort_image(img, K, DIST)
        # Recompute homography with the refined K
        H_bev_final = bev_homography(K_new, R, t, BEV_SCALE, BEV_SIZE)
        print("\n[Undistortion applied – using refined K_new]")
        print(K_new)

    bev_raw = warp_to_bev(img, H_bev_final, BEV_SIZE)
    bev_ann = draw_bev_grid(bev_raw, BEV_SCALE, BEV_SIZE, max_dist_m=3.0)

    cv2.imwrite("camera_view.png", img)
    cv2.imwrite("bev_output.png",  bev_ann)
    print("\nSaved: camera_view.png   bev_output.png")
    return img, bev_ann


# ------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BEV homography – your calibration")
    parser.add_argument("--image",      type=str,  default=None)
    parser.add_argument("--undistort",  action="store_true",
                        help="Remove lens distortion before warping")
    args = parser.parse_args()
    demo(args.image, apply_undistort=args.undistort)
