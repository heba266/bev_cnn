import argparse
import os

import cv2
import numpy as np


# ============================================================
# Rover Geometry Defaults
# ============================================================

# Rover/world coordinates:
#   X = left, Y = up, Z = forward.
#
# Only X/Z affect stitching already-generated BEV images. Y/height is already
# baked into each camera's independent BEV conversion.
CAMERA_POSES = {
    "front": {"x_m": 0.0, "z_m": 202.62938969 / 1000.0, "yaw_deg": 0.0},
    "left": {"x_m": 108.37605918 / 1000.0, "z_m": 140.27608938 / 1000.0, "yaw_deg": 60.0},
    "right": {"x_m": -108.37605918 / 1000.0, "z_m": 140.27608938 / 1000.0, "yaw_deg": -60.0},
}


# ============================================================
# BEV Image to Rover Canvas Homography
# ============================================================

def default_origin(image):
    h, w = image.shape[:2]
    return w / 2.0, h - 1.0


def source_bev_to_rover_canvas_homography(
    image,
    pose,
    pixels_per_meter,
    canvas_x_min,
    canvas_x_max,
    canvas_z_max,
    origin_u=None,
    origin_v=None,
):
    """
    Build homography from an independently generated camera BEV image into a
    common rover/world BEV canvas.

    Source BEV convention:
      u increases to image-right
      v increases downward
      camera-forward points upward in the BEV image
      origin is the camera ground point, defaulting to bottom-center

    Rover canvas convention:
      X = left, Z = forward
      positive X appears on the left side of the output image
      positive Z appears upward in the output image
    """
    if origin_u is None or origin_v is None:
        default_u, default_v = default_origin(image)
        origin_u = default_u if origin_u is None else origin_u
        origin_v = default_v if origin_v is None else origin_v

    src_px_to_local_m = np.array(
        [
            [1.0 / pixels_per_meter, 0.0, -origin_u / pixels_per_meter],
            [0.0, -1.0 / pixels_per_meter, origin_v / pixels_per_meter],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    yaw = np.deg2rad(pose["yaw_deg"])
    forward_xz = np.array([np.sin(yaw), np.cos(yaw)], dtype=np.float64)
    right_xz = np.array([-np.cos(yaw), np.sin(yaw)], dtype=np.float64)

    local_m_to_rover_xz = np.array(
        [
            [right_xz[0], forward_xz[0], pose["x_m"]],
            [right_xz[1], forward_xz[1], pose["z_m"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    rover_xz_to_canvas = np.array(
        [
            [-pixels_per_meter, 0.0, canvas_x_max * pixels_per_meter],
            [0.0, -pixels_per_meter, canvas_z_max * pixels_per_meter],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    return rover_xz_to_canvas @ local_m_to_rover_xz @ src_px_to_local_m


def canvas_size_from_bounds(x_min, x_max, z_min, z_max, pixels_per_meter):
    width = int(round((x_max - x_min) * pixels_per_meter))
    height = int(round((z_max - z_min) * pixels_per_meter))
    return max(width, 1), max(height, 1)


# ============================================================
# Warping and Blending
# ============================================================

def load_image(path, segmented=False):
    flag = cv2.IMREAD_UNCHANGED if segmented else cv2.IMREAD_COLOR
    image = cv2.imread(path, flag)
    if image is None:
        raise ValueError("Could not read image: {}".format(path))
    if not segmented and image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def warp_with_mask(image, H, canvas_size, segmented=False, background_value=0):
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

    mask_src = np.ones(image.shape[:2], dtype=np.uint8) * 255
    mask = cv2.warpPerspective(
        mask_src,
        H,
        canvas_size,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped, (mask.astype(np.float32) / 255.0)


def feather_mask(mask, feather_px):
    if feather_px <= 0:
        return mask
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    return np.clip(dist / float(feather_px), 0.0, 1.0).astype(np.float32)


def foreground_mask(image, background_value):
    if image.ndim == 2:
        return (image != background_value).astype(np.float32)
    return np.any(image != background_value, axis=2).astype(np.float32)


def blend_images(warped, masks, segmented=False, background_value=0, feather_px=25):
    names = ("right", "left", "front")

    if segmented:
        canvas = np.full_like(warped["front"], background_value)
        confidence = np.zeros(warped["front"].shape[:2], dtype=np.float32)
        for name in names:
            valid = masks[name] * foreground_mask(warped[name], background_value)
            better = valid > confidence
            canvas[better] = warped[name][better]
            confidence = np.maximum(confidence, valid)
        return canvas

    accum = np.zeros_like(warped["front"], dtype=np.float32)
    denom = np.zeros(warped["front"].shape[:2], dtype=np.float32)

    for name in names:
        alpha = feather_mask(masks[name], feather_px)
        accum += warped[name].astype(np.float32) * alpha[..., None]
        denom += alpha

    out = np.zeros_like(accum)
    valid = denom > 1e-6
    out[valid] = accum[valid] / denom[valid, None]
    return np.clip(out, 0, 255).astype(np.uint8)


# ============================================================
# Pipeline
# ============================================================

def stitch_independent_bevs(
    front_bev,
    left_bev,
    right_bev,
    pixels_per_meter,
    canvas_bounds,
    segmented=False,
    background_value=0,
    feather_px=25,
):
    x_min, x_max, z_min, z_max = canvas_bounds
    canvas_size = canvas_size_from_bounds(x_min, x_max, z_min, z_max, pixels_per_meter)
    images = {"front": front_bev, "left": left_bev, "right": right_bev}

    homographies = {}
    warped = {}
    masks = {}

    for name in ("front", "left", "right"):
        homographies[name] = source_bev_to_rover_canvas_homography(
            images[name],
            CAMERA_POSES[name],
            pixels_per_meter,
            canvas_x_min=x_min,
            canvas_x_max=x_max,
            canvas_z_max=z_max,
        )
        warped[name], masks[name] = warp_with_mask(
            images[name],
            homographies[name],
            canvas_size,
            segmented=segmented,
            background_value=background_value,
        )

    merged = blend_images(
        warped,
        masks,
        segmented=segmented,
        background_value=background_value,
        feather_px=feather_px,
    )
    return merged, warped, homographies


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stitch three independently converted BEV images using rover camera extrinsics."
    )
    parser.add_argument("--front-bev", required=True)
    parser.add_argument("--left-bev", required=True)
    parser.add_argument("--right-bev", required=True)
    parser.add_argument("--output-dir", default="output/independent_bev_stitch")
    parser.add_argument("--pixels-per-meter", type=float, default=200.0)
    parser.add_argument("--x-min", type=float, default=-3.0, help="Rover X-left minimum, metres.")
    parser.add_argument("--x-max", type=float, default=3.0, help="Rover X-left maximum, metres.")
    parser.add_argument("--z-min", type=float, default=-1.0, help="Rover Z-forward minimum, metres.")
    parser.add_argument("--z-max", type=float, default=5.0, help="Rover Z-forward maximum, metres.")
    parser.add_argument("--segmented", action="store_true")
    parser.add_argument("--seg-background", type=int, default=0)
    parser.add_argument("--feather-px", type=int, default=25)
    return parser.parse_args()


def main():
    args = parse_args()

    front = load_image(args.front_bev, segmented=args.segmented)
    left = load_image(args.left_bev, segmented=args.segmented)
    right = load_image(args.right_bev, segmented=args.segmented)

    merged, warped, homographies = stitch_independent_bevs(
        front,
        left,
        right,
        pixels_per_meter=args.pixels_per_meter,
        canvas_bounds=(args.x_min, args.x_max, args.z_min, args.z_max),
        segmented=args.segmented,
        background_value=args.seg_background,
        feather_px=args.feather_px,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    suffix = "_seg" if args.segmented else ""
    cv2.imwrite(os.path.join(args.output_dir, "merged_independent_bev{}.png".format(suffix)), merged)
    for name in ("front", "left", "right"):
        cv2.imwrite(os.path.join(args.output_dir, "{}_placed{}.png".format(name, suffix)), warped[name])
        np.savetxt(os.path.join(args.output_dir, "{}_bev_to_rover_canvas_homography.txt".format(name)), homographies[name])

    print("Saved stitched BEV outputs to:", args.output_dir)
    print("Canvas bounds X[left]=[{:.2f},{:.2f}] m, Z[forward]=[{:.2f},{:.2f}] m".format(
        args.x_min, args.x_max, args.z_min, args.z_max
    ))
    for name in ("front", "left", "right"):
        print("\n{} BEV image -> rover canvas homography:\n{}".format(name, homographies[name]))


if __name__ == "__main__":
    main()
