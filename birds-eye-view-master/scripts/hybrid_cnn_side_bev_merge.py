import argparse
import json
import os

import cv2
import numpy as np


# ============================================================
# Default Inputs From Your Current Rover Setup
# ============================================================

DEFAULT_FRONT_H = "output/front_82_homography.txt"
DEFAULT_FRONT_BEV = "output/front_82_bev.png"
DEFAULT_FRONT_IMG = "images/front_82.png"
DEFAULT_LEFT_IMG = "images/left_83_20.png"
DEFAULT_RIGHT_IMG = "images/right_83_20.png"
DEFAULT_FRONT_INTRINSICS = "intrinsics_front.json"
DEFAULT_LEFT_INTRINSICS = "intrinsics_left.json"
DEFAULT_RIGHT_INTRINSICS = "intrinsics_right.json"


# Rover/world coordinates:
#   X = left, Y = up, Z = forward.
#
# OpenCV camera coordinates:
#   x = right, y = down, z = forward.
#
CAMERA_EXTRINSICS = {
    "front": {
        "position_m": np.array([0.0, 410.99999713, 202.62938969], dtype=np.float64) / 1000.0,
        "pitch_deg": 0.0,
        "yaw_deg": 0.0,
        "roll_deg": 0.0,
    },
    "left": {
        "position_m": np.array([108.37605918, 408.1715704, 140.27608938], dtype=np.float64) / 1000.0,
        "pitch_deg": 20.0,
        "yaw_deg": 60.0,
        "roll_deg": 0.0,
    },
    "right": {
        "position_m": np.array([-108.37605918, 408.1715704, 140.27608938], dtype=np.float64) / 1000.0,
        "pitch_deg": 20.0,
        "yaw_deg": -60.0,
        "roll_deg": 0.0,
    },
}


# ============================================================
# Loading Calibration and Images
# ============================================================

def load_intrinsics(path):
    with open(path, "r") as f:
        data = json.load(f)
    K = np.array(data["K"], dtype=np.float64)
    dist = np.array(data.get("dist", data.get("DIST", [[0, 0, 0, 0, 0]])), dtype=np.float64).reshape(-1)
    return K, dist


def load_image(path):
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Could not read image: {}".format(path))
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def maybe_undistort(image, K, dist, enabled):
    if not enabled:
        return image
    return cv2.undistort(image, K, dist, None, K)


def adjusted_extrinsics(
    side_height_delta_cm,
    front_pitch_deg=None,
    left_pitch_deg=None,
    right_pitch_deg=None,
    left_yaw_deg=None,
    right_yaw_deg=None,
):
    extrinsics = {}
    for name, values in CAMERA_EXTRINSICS.items():
        extrinsics[name] = {
            "position_m": values["position_m"].copy(),
            "pitch_deg": values["pitch_deg"],
            "yaw_deg": values["yaw_deg"],
            "roll_deg": values["roll_deg"],
        }

    delta_m = side_height_delta_cm / 100.0
    side_height = extrinsics["front"]["position_m"][1] + delta_m
    extrinsics["left"]["position_m"][1] = side_height
    extrinsics["right"]["position_m"][1] = side_height

    if front_pitch_deg is not None:
        extrinsics["front"]["pitch_deg"] = front_pitch_deg
    if left_pitch_deg is not None:
        extrinsics["left"]["pitch_deg"] = left_pitch_deg
    if right_pitch_deg is not None:
        extrinsics["right"]["pitch_deg"] = right_pitch_deg
    if left_yaw_deg is not None:
        extrinsics["left"]["yaw_deg"] = left_yaw_deg
    if right_yaw_deg is not None:
        extrinsics["right"]["yaw_deg"] = right_yaw_deg
    return extrinsics


# ============================================================
# Camera Geometry
# ============================================================

def rot_x(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def camera_to_world_rotation(yaw_deg, pitch_deg, roll_deg):
    """
    OpenCV-camera axes expressed in rover/world coordinates.

    Rover/world: X left, Y up, Z forward.
    OpenCV camera: x right, y down, z optical-forward.

    yaw_deg is positive to rover-left. pitch_deg is positive downward. This
    avoids the usual Euler sign ambiguity and matches the physical description:
    front pitch=0 looks straight forward; side pitch=20 looks down 20 degrees.
    """
    yaw = np.deg2rad(yaw_deg)
    pitch_down = np.deg2rad(pitch_deg)

    forward_horizontal = np.array([np.sin(yaw), 0.0, np.cos(yaw)], dtype=np.float64)
    camera_x_right = np.array([-np.cos(yaw), 0.0, np.sin(yaw)], dtype=np.float64)
    world_down = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    camera_z_forward = np.cos(pitch_down) * forward_horizontal + np.sin(pitch_down) * world_down
    camera_y_down = -np.sin(pitch_down) * forward_horizontal + np.cos(pitch_down) * world_down

    R_cam_to_world = np.column_stack([camera_x_right, camera_y_down, camera_z_forward])
    if roll_deg:
        R_cam_to_world = R_cam_to_world @ rot_z(roll_deg)
    return R_cam_to_world


def world_to_camera_rotation(yaw_deg, pitch_deg, roll_deg):
    R_cam_to_world = camera_to_world_rotation(yaw_deg, pitch_deg, roll_deg)
    return R_cam_to_world.T


def image_to_ground_homography(K, extrinsics):
    """
    Build image-pixel -> rover ground-plane metres homography.

    Ground plane is rover/world Y=0. For a ground point [X, 0, Z, 1],
    projection is:
        p_img ~ K @ [r0 | r2 | t] @ [X, Z, 1]
    so the inverse maps image pixels to rover ground [X, Z, 1].
    """
    R = world_to_camera_rotation(
        yaw_deg=extrinsics["yaw_deg"],
        pitch_deg=extrinsics["pitch_deg"],
        roll_deg=extrinsics["roll_deg"],
    )
    C = extrinsics["position_m"].reshape(3)
    t = -R @ C

    r0 = R[:, 0:1]
    r2 = R[:, 2:3]
    H_ground_to_image = K @ np.hstack([r0, r2, t.reshape(3, 1)])
    return np.linalg.inv(H_ground_to_image)


def derive_hybrid_homographies(front_cnn_H, K_front, K_left, K_right, extrinsics):
    """
    Use the CNN front homography as the BEV anchor, then derive side image
    homographies into that same CNN BEV coordinate frame.
    """
    H_front_img_to_ground = image_to_ground_homography(K_front, extrinsics["front"])
    H_left_img_to_ground = image_to_ground_homography(K_left, extrinsics["left"])
    H_right_img_to_ground = image_to_ground_homography(K_right, extrinsics["right"])

    # Factor the learned front image->BEV homography into:
    #   learned ground->BEV = learned front image->BEV @ inverse(front image->ground)
    H_ground_to_front_cnn_bev = front_cnn_H @ np.linalg.inv(H_front_img_to_ground)

    H_left_to_front_cnn_bev = H_ground_to_front_cnn_bev @ H_left_img_to_ground
    H_right_to_front_cnn_bev = H_ground_to_front_cnn_bev @ H_right_img_to_ground

    return {
        "front": front_cnn_H,
        "left": H_left_to_front_cnn_bev,
        "right": H_right_to_front_cnn_bev,
        "front_img_to_ground": H_front_img_to_ground,
        "left_img_to_ground": H_left_img_to_ground,
        "right_img_to_ground": H_right_img_to_ground,
        "ground_to_front_cnn_bev": H_ground_to_front_cnn_bev,
    }


# ============================================================
# Warping and Blending
# ============================================================

def warp_to_front_bev_canvas(image, H, canvas_size, segmented=False, background_value=0):
    mask_src = np.ones(image.shape[:2], dtype=np.float32)
    interpolation = cv2.INTER_NEAREST if segmented else cv2.INTER_LINEAR
    border_value = background_value
    if image.ndim == 3:
        border_value = tuple([background_value] * image.shape[2])

    warped = cv2.warpPerspective(
        image,
        H,
        canvas_size,
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )
    mask = cv2.warpPerspective(
        mask_src,
        H,
        canvas_size,
        flags=cv2.INTER_NEAREST if segmented else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if segmented:
        return warped, np.clip(mask, 0.0, 1.0)
    return warped.astype(np.float32), np.clip(mask, 0.0, 1.0)


def foreground_mask(image, background_value=0):
    if image.ndim == 2:
        return (image != background_value).astype(np.float32)
    return (np.any(image != background_value, axis=2)).astype(np.float32)


def existing_bev_mask(front_bev, segmented=False, background_value=0):
    if segmented:
        return foreground_mask(front_bev, background_value=background_value)
    if front_bev.ndim == 2:
        return (front_bev > 5).astype(np.float32)
    gray = cv2.cvtColor(front_bev, cv2.COLOR_BGR2GRAY)
    return (gray > 5).astype(np.float32)


def horizontal_blend_weights(canvas_size):
    w, h = canvas_size
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    x = np.repeat(x, h, axis=0)

    front = np.exp(-3.0 * x * x)
    left = np.clip(-x, 0.0, 1.0) ** 1.2
    right = np.clip(x, 0.0, 1.0) ** 1.2
    return {"front": front, "left": left, "right": right}


def merge_weighted(front_bev, left_bev, right_bev, front_mask, left_mask, right_mask):
    h, w = front_bev.shape[:2]
    weights = horizontal_blend_weights((w, h))
    views = {
        "front": front_bev.astype(np.float32),
        "left": left_bev.astype(np.float32),
        "right": right_bev.astype(np.float32),
    }
    masks = {"front": front_mask, "left": left_mask, "right": right_mask}

    accum = np.zeros_like(views["front"], dtype=np.float32)
    denom = np.zeros((h, w), dtype=np.float32)

    for name in ("right", "left", "front"):
        weight = masks[name] * weights[name]
        accum += views[name] * weight[..., None]
        denom += weight

    merged = np.zeros_like(accum)
    valid = denom > 1e-6
    merged[valid] = accum[valid] / denom[valid, None]
    return np.clip(merged, 0, 255).astype(np.uint8)


def merge_segmented(front_bev, left_bev, right_bev, front_mask, left_mask, right_mask, background_value=0):
    merged = np.full_like(front_bev, background_value)

    for view, mask in ((right_bev, right_mask), (left_bev, left_mask), (front_bev, front_mask)):
        valid = mask > 0.5
        if view.ndim == 2:
            merged[valid] = view[valid]
        else:
            merged[valid] = view[valid]

    return merged


# ============================================================
# Main Pipeline
# ============================================================

def run(args):
    K_front, dist_front = load_intrinsics(args.front_intrinsics)
    K_left, dist_left = load_intrinsics(args.left_intrinsics)
    K_right, dist_right = load_intrinsics(args.right_intrinsics)
    front_H = np.loadtxt(args.front_homography, dtype=np.float64)
    if front_H.shape != (3, 3):
        raise ValueError("Expected 3x3 homography in {}".format(args.front_homography))

    front_img = maybe_undistort(load_image(args.front), K_front, dist_front, args.undistort)
    left_img = maybe_undistort(load_image(args.left), K_left, dist_left, args.undistort)
    right_img = maybe_undistort(load_image(args.right), K_right, dist_right, args.undistort)

    if args.front_bev:
        front_bev = load_image(args.front_bev)
    else:
        # Fallback: use the learned CNN homography to generate the front BEV.
        interp = cv2.INTER_NEAREST if args.segmented else cv2.INTER_LINEAR
        front_bev = cv2.warpPerspective(front_img, front_H, (args.canvas_width, args.canvas_height), flags=interp)

    canvas_h, canvas_w = front_bev.shape[:2]
    canvas_size = (canvas_w, canvas_h)

    extrinsics = adjusted_extrinsics(
        args.side_height_delta_cm,
        front_pitch_deg=args.front_pitch_deg,
        left_pitch_deg=args.left_pitch_deg,
        right_pitch_deg=args.right_pitch_deg,
        left_yaw_deg=args.left_yaw_deg,
        right_yaw_deg=args.right_yaw_deg,
    )
    homographies = derive_hybrid_homographies(front_H, K_front, K_left, K_right, extrinsics)
    left_bev, left_mask = warp_to_front_bev_canvas(
        left_img,
        homographies["left"],
        canvas_size,
        segmented=args.segmented,
        background_value=args.seg_background,
    )
    right_bev, right_mask = warp_to_front_bev_canvas(
        right_img,
        homographies["right"],
        canvas_size,
        segmented=args.segmented,
        background_value=args.seg_background,
    )
    front_mask = existing_bev_mask(front_bev, segmented=args.segmented, background_value=args.seg_background)

    if args.segmented:
        merged = merge_segmented(
            front_bev=front_bev,
            left_bev=left_bev,
            right_bev=right_bev,
            front_mask=front_mask,
            left_mask=left_mask * foreground_mask(left_bev, background_value=args.seg_background),
            right_mask=right_mask * foreground_mask(right_bev, background_value=args.seg_background),
            background_value=args.seg_background,
        )
    else:
        merged = merge_weighted(
            front_bev=front_bev,
            left_bev=left_bev,
            right_bev=right_bev,
            front_mask=front_mask,
            left_mask=left_mask,
            right_mask=right_mask,
        )

    os.makedirs(args.output_dir, exist_ok=True)
    suffix = "_seg" if args.segmented else ""
    cv2.imwrite(os.path.join(args.output_dir, "left_hybrid_bev{}.png".format(suffix)), left_bev.astype(np.uint8))
    cv2.imwrite(os.path.join(args.output_dir, "right_hybrid_bev{}.png".format(suffix)), right_bev.astype(np.uint8))
    cv2.imwrite(os.path.join(args.output_dir, "merged_hybrid_bev{}.png".format(suffix)), merged)

    np.savetxt(os.path.join(args.output_dir, "front_cnn_homography.txt"), homographies["front"])
    np.savetxt(os.path.join(args.output_dir, "left_hybrid_homography.txt"), homographies["left"])
    np.savetxt(os.path.join(args.output_dir, "right_hybrid_homography.txt"), homographies["right"])
    np.savetxt(os.path.join(args.output_dir, "ground_to_front_cnn_bev.txt"), homographies["ground_to_front_cnn_bev"])

    print("Applied left/right height delta: {:.3f} cm".format(args.side_height_delta_cm))
    print(
        "Using pitches front/left/right: {:.3f}, {:.3f}, {:.3f} deg".format(
            extrinsics["front"]["pitch_deg"],
            extrinsics["left"]["pitch_deg"],
            extrinsics["right"]["pitch_deg"],
        )
    )
    print(
        "Using yaws left/right: {:.3f}, {:.3f} deg".format(
            extrinsics["left"]["yaw_deg"],
            extrinsics["right"]["yaw_deg"],
        )
    )
    print("Front CNN homography:\n", homographies["front"])
    print("\nLeft image -> front CNN BEV homography:\n", homographies["left"])
    print("\nRight image -> front CNN BEV homography:\n", homographies["right"])
    print("\nSaved outputs to:", args.output_dir)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Derive side-camera homographies relative to the CNN front BEV and merge all three views."
    )
    parser.add_argument("--front-homography", default=DEFAULT_FRONT_H)
    parser.add_argument("--front-bev", default=DEFAULT_FRONT_BEV)
    parser.add_argument("--front", default=DEFAULT_FRONT_IMG)
    parser.add_argument("--left", default=DEFAULT_LEFT_IMG)
    parser.add_argument("--right", default=DEFAULT_RIGHT_IMG)
    parser.add_argument("--front-intrinsics", default=DEFAULT_FRONT_INTRINSICS)
    parser.add_argument("--left-intrinsics", default=DEFAULT_LEFT_INTRINSICS)
    parser.add_argument("--right-intrinsics", default=DEFAULT_RIGHT_INTRINSICS)
    parser.add_argument("--output-dir", default="output/hybrid_merge")
    parser.add_argument("--undistort", action="store_true", help="Use only if hardware undistortion is disabled.")
    parser.add_argument("--segmented", action="store_true", help="Use nearest-neighbor warping and label-safe compositing.")
    parser.add_argument("--seg-background", type=int, default=0, help="Background label/value for segmented images.")
    parser.add_argument(
        "--side-height-delta-cm",
        type=float,
        default=1.0,
        help="Extra height added to left/right camera Y positions, in centimetres.",
    )
    parser.add_argument("--front-pitch-deg", type=float, default=None)
    parser.add_argument("--left-pitch-deg", type=float, default=None)
    parser.add_argument("--right-pitch-deg", type=float, default=None)
    parser.add_argument("--left-yaw-deg", type=float, default=None)
    parser.add_argument("--right-yaw-deg", type=float, default=None)
    parser.add_argument("--canvas-width", type=int, default=2766, help="Used only if --front-bev is omitted.")
    parser.add_argument("--canvas-height", type=int, default=1439, help="Used only if --front-bev is omitted.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
