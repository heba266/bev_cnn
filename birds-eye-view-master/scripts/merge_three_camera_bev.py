import argparse
import os

import cv2
import numpy as np


# ============================================================
# Calibration and BEV Configuration
# ============================================================

K = np.array(
    [
        [397.78021817, 0.0, 611.3346216],
        [0.0, 398.59493592, 337.07613534],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

DIST = np.array([0.011484, -0.032800, -0.001237, -0.000721, 0.005989], dtype=np.float64)

IMG_W, IMG_H = 1222, 674
CAM_HEIGHT_M = 0.58

BEV_SCALE = 200.0
BEV_CANVAS_W = 1200
BEV_CANVAS_H = 1200
BEV_CANVAS_SIZE = (BEV_CANVAS_W, BEV_CANVAS_H)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DEFAULT_FRONT_H_PATH = os.path.join(REPO_ROOT, "output", "front_82_homography.txt")


# ============================================================
# Rotation and Ground-Plane Homographies
# ============================================================

def _rot_x(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rotation_world_to_camera_zxy(pitch_deg, yaw_deg, roll_deg):
    """
    World-to-camera rotation using the requested ZXY extrinsic Euler convention.

    The fixed world axes are X right, Y up, Z forward. The corresponding
    extrinsic order is Z, then X, then Y, so column-vector composition is:
        R = Ry(yaw) @ Rx(pitch) @ Rz(roll)
    """
    return _rot_y(yaw_deg) @ _rot_x(pitch_deg) @ _rot_z(roll_deg)


def build_extrinsics(pitch_deg, yaw_deg, roll_deg, height_m):
    """Build world-to-camera R and t for a camera at [0, height, 0]."""
    R = rotation_world_to_camera_zxy(pitch_deg, yaw_deg, roll_deg)
    camera_center_world = np.array([0.0, height_m, 0.0], dtype=np.float64)
    t = -R @ camera_center_world
    return R, t


def ground_to_bev_homography(scale=BEV_SCALE, canvas_size=BEV_CANVAS_SIZE):
    """Map ground metres [X, Z, 1] to BEV pixels, with forward Z going up."""
    w, h = canvas_size
    return np.array(
        [
            [scale, 0.0, w / 2.0],
            [0.0, -scale, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def camera_to_ground_homography(K_matrix, R, t):
    """Image pixels to ground metres for the Y=0 ground plane."""
    r0 = R[:, 0:1]
    r2 = R[:, 2:3]
    H_ground_to_cam = K_matrix @ np.hstack([r0, r2, t.reshape(3, 1)])
    return np.linalg.inv(H_ground_to_cam)


def derive_camera_bev_homography(pitch_deg, yaw_deg, roll_deg=0.0, height_m=CAM_HEIGHT_M):
    """Derive image-pixel to BEV-pixel homography from intrinsics and extrinsics."""
    R, t = build_extrinsics(pitch_deg, yaw_deg, roll_deg, height_m)
    H_cam_to_ground = camera_to_ground_homography(K, R, t)
    return ground_to_bev_homography() @ H_cam_to_ground


def load_front_homography(path=DEFAULT_FRONT_H_PATH):
    H = np.loadtxt(path, dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError("Expected a 3x3 front homography in {}".format(path))
    return H


def build_all_base_homographies(front_h_path=DEFAULT_FRONT_H_PATH):
    front_H = load_front_homography(front_h_path)
    left_H = derive_camera_bev_homography(pitch_deg=25.0, yaw_deg=-60.0, roll_deg=0.0)
    right_H = derive_camera_bev_homography(pitch_deg=25.0, yaw_deg=60.0, roll_deg=0.0)
    return {"front": front_H, "left": left_H, "right": right_H}


# ============================================================
# Warping and Canvas Layout
# ============================================================

def project_points(H, points_xy):
    pts = np.hstack([points_xy.astype(np.float64), np.ones((len(points_xy), 1))])
    out = (H @ pts.T).T
    return out[:, :2] / out[:, 2:3]


def image_corners(image):
    h, w = image.shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)


def compute_panorama_canvas(images, homographies):
    """Build a panorama canvas by expanding horizontally, keeping BEV height fixed."""
    all_corners = []
    for name, image in images.items():
        all_corners.append(project_points(homographies[name], image_corners(image)))
    all_corners = np.vstack(all_corners)

    min_x = min(int(np.floor(all_corners[:, 0].min())), 0)
    max_x = max(int(np.ceil(all_corners[:, 0].max())), BEV_CANVAS_W - 1)
    min_y = 0
    max_y = BEV_CANVAS_H - 1

    width = max(int(max_x - min_x + 1), BEV_CANVAS_W * 3)
    height = BEV_CANVAS_H
    translation = np.array([[1.0, 0.0, -min_x], [0.0, 1.0, -min_y], [0.0, 0.0, 1.0]])
    return (width, height), translation


def warp_with_mask(image, H, canvas_size):
    warped = cv2.warpPerspective(
        image,
        H,
        canvas_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    src_mask = np.ones(image.shape[:2], dtype=np.float32)
    mask = cv2.warpPerspective(
        src_mask,
        H,
        canvas_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped.astype(np.float32), np.clip(mask, 0.0, 1.0)


# ============================================================
# Weighted Alpha Blending
# ============================================================

def horizontal_camera_weights(canvas_size):
    width, height = canvas_size
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    x = np.repeat(x, height, axis=0)

    front = np.exp(-3.0 * x * x)
    left = np.clip(-x, 0.0, 1.0) ** 1.4
    right = np.clip(x, 0.0, 1.0) ** 1.4

    return {"front": front, "left": left, "right": right}


def blend_warped_views(warped_views, masks, canvas_size):
    base_weights = horizontal_camera_weights(canvas_size)
    accum = np.zeros_like(next(iter(warped_views.values())), dtype=np.float32)
    weight_sum = np.zeros(canvas_size[::-1], dtype=np.float32)

    for name in ("left", "front", "right"):
        weight = masks[name] * base_weights[name]
        accum += warped_views[name] * weight[..., None]
        weight_sum += weight

    valid = weight_sum > 1e-6
    merged = np.zeros_like(accum, dtype=np.float32)
    merged[valid] = accum[valid] / weight_sum[valid, None]
    return np.clip(merged, 0, 255).astype(np.uint8)


def merge_bev(front_img, left_img, right_img):
    """
    Merge three camera frames into one panoramic BEV image.

    Inputs are BGR OpenCV images. The front homography is loaded from
    output/front_82_homography.txt. Left/right homographies are derived from
    K and the requested extrinsics.
    """
    images = {"front": front_img, "left": left_img, "right": right_img}
    base_H = build_all_base_homographies()
    canvas_size, translation = compute_panorama_canvas(images, base_H)
    shifted_H = {name: translation @ H for name, H in base_H.items()}

    warped_views = {}
    masks = {}
    for name in ("front", "left", "right"):
        warped_views[name], masks[name] = warp_with_mask(images[name], shifted_H[name], canvas_size)

    return blend_warped_views(warped_views, masks, canvas_size)


# ============================================================
# Demo Images, I/O, and CLI
# ============================================================

def synthetic_chessboard(label, color):
    image = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    tile = 64
    for y in range(0, IMG_H, tile):
        for x in range(0, IMG_W, tile):
            if ((x // tile) + (y // tile)) % 2 == 0:
                image[y:y + tile, x:x + tile] = color
            else:
                image[y:y + tile, x:x + tile] = (35, 35, 35)
    cv2.putText(image, label, (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
    return image


def read_image_or_raise(path):
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read image: {}".format(path))
    return image


def maybe_undistort(image, do_undistort):
    if not do_undistort:
        return image
    return cv2.undistort(image, K, DIST, None, K)


def load_or_make_demo_images(args):
    if args.front and args.left and args.right:
        front = read_image_or_raise(args.front)
        left = read_image_or_raise(args.left)
        right = read_image_or_raise(args.right)
    elif not args.front and not args.left and not args.right:
        front = synthetic_chessboard("FRONT", (30, 105, 210))
        left = synthetic_chessboard("LEFT", (190, 80, 35))
        right = synthetic_chessboard("RIGHT", (45, 160, 70))
    else:
        raise ValueError("Pass --front, --left, and --right together, or pass none for synthetic demo images.")

    return (
        maybe_undistort(front, args.undistort),
        maybe_undistort(left, args.undistort),
        maybe_undistort(right, args.undistort),
    )


def print_homographies(front_img, left_img, right_img, front_h_path):
    images = {"front": front_img, "left": left_img, "right": right_img}
    base_H = build_all_base_homographies(front_h_path)
    canvas_size, translation = compute_panorama_canvas(images, base_H)
    shifted_H = {name: translation @ H for name, H in base_H.items()}

    print("Base camera-pixel -> 1200x1200 BEV homographies:")
    for name in ("front", "left", "right"):
        print("\n{}:\n{}".format(name, base_H[name]))

    print("\nMerged panorama canvas size (width, height):", canvas_size)
    print("\nShifted homographies used for cv2.warpPerspective into merged canvas:")
    for name in ("front", "left", "right"):
        print("\n{}:\n{}".format(name, shifted_H[name]))


def save_homographies(output_dir, front_img, left_img, right_img, front_h_path):
    images = {"front": front_img, "left": left_img, "right": right_img}
    base_H = build_all_base_homographies(front_h_path)
    _, translation = compute_panorama_canvas(images, base_H)
    shifted_H = {name: translation @ H for name, H in base_H.items()}

    os.makedirs(output_dir, exist_ok=True)
    for name in ("front", "left", "right"):
        np.savetxt(os.path.join(output_dir, name + "_base_homography.txt"), base_H[name])
        np.savetxt(os.path.join(output_dir, name + "_merged_homography.txt"), shifted_H[name])


def parse_args():
    parser = argparse.ArgumentParser(description="Merge front/left/right rover cameras into a panoramic BEV.")
    parser.add_argument("--front", default=None, help="Front camera image path.")
    parser.add_argument("--left", default=None, help="Left camera image path.")
    parser.add_argument("--right", default=None, help="Right camera image path.")
    parser.add_argument("--front-homography", default=DEFAULT_FRONT_H_PATH, help="Path to front_82_homography.txt.")
    parser.add_argument("--output", default="merged_bev.png", help="Output merged BEV image path.")
    parser.add_argument("--undistort", action="store_true", help="Undistort inputs before BEV warping.")
    parser.add_argument("--save-homographies", default="output", help="Directory for derived homography text files.")
    return parser.parse_args()


def main():
    args = parse_args()
    front_img, left_img, right_img = load_or_make_demo_images(args)

    global DEFAULT_FRONT_H_PATH
    DEFAULT_FRONT_H_PATH = args.front_homography

    merged = merge_bev(front_img, left_img, right_img)
    if not cv2.imwrite(args.output, merged):
        raise IOError("Could not write output image: {}".format(args.output))

    save_homographies(args.save_homographies, front_img, left_img, right_img, args.front_homography)
    print_homographies(front_img, left_img, right_img, args.front_homography)
    print("\nMerged BEV saved to:", args.output)
    print("Homographies saved to:", args.save_homographies)


if __name__ == "__main__":
    main()
