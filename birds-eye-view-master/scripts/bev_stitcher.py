import argparse
import json
import os
import sys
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

# ============================================================
# Updated Camera Extrinsics (based on your specifications)
# ============================================================
# Convention:
#   Rover/world coordinates:
#     X = left, Y = up, Z = forward.
#
#   OpenCV camera coordinates:
#     x = right, y = down, z = forward.
#
# Position & Orientation updates:
#   - Front position: [0.0, 410.99999713, 202.62938969] mm -> / 1000.0 to meters.
#     Front pitch: 30.0 deg (tilted 30 down)
#     Front yaw: 0.0 deg
#     Front roll: 0.0 deg
#
#   - Right position: [-108.37605918, 421.0, 140.27608938] mm -> / 1000.0 to meters.
#     Right pitch: 12.0 deg (tilted 12 down)
#     Right yaw: -60.0 deg (60 right of front)
#     Right roll: 0.0 deg
#
#   - Left position: [108.37605918, 421.0, 140.27608938] mm -> / 1000.0 to meters.
#     Left pitch: 12.0 deg (tilted 12 down)
#     Left yaw: 60.0 deg (60 left of front)
#     Left roll: 0.0 deg

CAMERA_EXTRINSICS = {
    "front": {
        "position_m": np.array([0.0, 410.99999713, 202.62938969], dtype=np.float64) / 1000.0,
        "pitch_deg": 30.0,
        "yaw_deg": 0.0,
        "roll_deg": 0.0,
    },
    "left": {
        "position_m": np.array([108.37605918, 421.0, 140.27608938], dtype=np.float64) / 1000.0,
        "pitch_deg": 12.0,
        "yaw_deg": 60.0,
        "roll_deg": 0.0,
    },
    "right": {
        "position_m": np.array([-108.37605918, 421.0, 140.27608938], dtype=np.float64) / 1000.0,
        "pitch_deg": 12.0,
        "yaw_deg": -60.0,
        "roll_deg": 0.0,
    },
}

# ============================================================
# Loading Calibration and Images
# ============================================================

def load_intrinsics(path):
    if not os.path.exists(path):
        print(f"Warning: Intrinsics file {path} not found. Creating a dummy calibration.")
        # Dummy intrinsics: f=1000, cx=640, cy=360 for a 1280x720 image
        K = np.array([[1000.0, 0.0, 640.0],
                      [0.0, 1000.0, 360.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.zeros(5, dtype=np.float64)
        return K, dist

    with open(path, "r") as f:
        data = json.load(f)
    K = np.array(data["K"], dtype=np.float64)
    dist = np.array(data.get("dist", data.get("DIST", [[0, 0, 0, 0, 0]])), dtype=np.float64).reshape(-1)
    return K, dist


def load_image(path):
    if not os.path.exists(path):
        print(f"Warning: Image {path} not found. Creating a placeholder image.")
        # Create a placeholder gradient image (360x640)
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(img, os.path.basename(path), (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        return img
    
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
# Manual Point Selection Alignment Tool
# ============================================================

def get_manual_matches(img_ref, img_target, title_ref="Reference (Front BEV)", title_target="Target BEV"):
    """
    Opens two windows side-by-side to allow manual selection of matching feature points.
    Click alternatingly: Click on Ref window, then the corresponding point on Target window.
    """
    print(f"\n--- Manual Calibration Alignment for: {title_target} ---")
    print("Instructions:")
    print("1. Find a distinctive landmark / point visible in BOTH images.")
    print("2. Left-click the point in the REFERENCE window (Front BEV).")
    print("3. Left-click the exact same physical point in the TARGET window.")
    print("4. Repeat this for at least 4 pairs of points (more points = better alignment).")
    print("5. Press 'q' or 'ENTER' when finished to calculate the correction.")
    print("6. Press 'c' to clear all points and start over.")

    ref_points = []
    target_points = []
    
    # Make copies to draw crosshairs on
    disp_ref = img_ref.copy()
    disp_target = img_target.copy()

    def on_click_ref(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(ref_points) == len(target_points):
                ref_points.append([x, y])
                cv2.circle(disp_ref, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(disp_ref, str(len(ref_points)), (x+8, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.imshow(title_ref, disp_ref)
                print(f"Ref Point {len(ref_points)} registered: ({x}, {y}). Now click matching target point.")
            else:
                print("Please click the corresponding point on the target window first!")

    def on_click_target(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(target_points) < len(ref_points):
                target_points.append([x, y])
                cv2.circle(disp_target, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(disp_target, str(len(target_points)), (x+8, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow(title_target, disp_target)
                print(f"Target Point {len(target_points)} registered: ({x}, {y}).")
            else:
                print("Please click a point on the reference window first!")

    cv2.namedWindow(title_ref, cv2.WINDOW_NORMAL)
    cv2.namedWindow(title_target, cv2.WINDOW_NORMAL)
    cv2.imshow(title_ref, disp_ref)
    cv2.imshow(title_target, disp_target)
    
    cv2.setMouseCallback(title_ref, on_click_ref)
    cv2.setMouseCallback(title_target, on_click_target)

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q') or key == 13: # 'q' or Enter
            break
        elif key == ord('c'):
            ref_points.clear()
            target_points.clear()
            disp_ref = img_ref.copy()
            disp_target = img_target.copy()
            cv2.imshow(title_ref, disp_ref)
            cv2.imshow(title_target, disp_target)
            print("Cleared all points. Restarting.")

    cv2.destroyWindow(title_ref)
    cv2.destroyWindow(title_target)

    # Ensure equal number of points
    min_pts = min(len(ref_points), len(target_points))
    pts_ref = np.array(ref_points[:min_pts], dtype=np.float32)
    pts_target = np.array(target_points[:min_pts], dtype=np.float32)
    return pts_ref, pts_target


# ============================================================
# Feature Detection and Alignment (ORB/SIFT/Manual)
# ============================================================

def align_bev_homography(front_bev, side_bev, H_side, alignment_mode="manual", min_matches=4):
    """
    Corrects the derived side BEV homography relative to the front BEV homography.
    Aligns the overlapping regions using ORB feature matching or Interactive Manual Clicking.
    
    H_side is the original derived side image -> front cnn bev homography.
    """
    if alignment_mode == "none":
        return H_side

    # 1. Automatic alignment using ORB Features
    if alignment_mode == "orb":
        print("Running ORB-based automatic alignment...")
        # Convert to grayscale
        gray_front = cv2.cvtColor(front_bev, cv2.COLOR_BGR2GRAY) if front_bev.ndim == 3 else front_bev
        gray_side = cv2.cvtColor(side_bev, cv2.COLOR_BGR2GRAY) if side_bev.ndim == 3 else side_bev

        # Setup detector and matcher
        detector = cv2.ORB_create(nfeatures=2000)
        kp_front, des_front = detector.detectAndCompute(gray_front, None)
        kp_side, des_side = detector.detectAndCompute(gray_side, None)

        if des_front is None or des_side is None:
            print("Feature extraction failed! Falling back to unadjusted homography.")
            return H_side

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = matcher.match(des_front, des_side)
        matches = sorted(matches, key=lambda x: x.distance)

        # Retrieve matching coordinates (already warped to BEV space)
        pts_front = np.float32([kp_front[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts_side = np.float32([kp_side[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        if len(matches) >= min_matches:
            # Compute correction homography in BEV space: BEV_side -> BEV_front
            H_corr, mask = cv2.findHomography(pts_side, pts_front, cv2.RANSAC, 5.0)
            if H_corr is not None:
                print(f"Automatic ORB alignment successful! (Used {np.sum(mask)}/{len(matches)} inliers)")
                # New homography: img -> BEV_side -> BEV_front (corrected BEV space)
                return H_corr @ H_side
            else:
                print("Homography estimation failed from matches.")
        else:
            print(f"Not enough good ORB features matched ({len(matches)} < {min_matches}).")

        print("Falling back to manual point matching...")
        alignment_mode = "manual"

    # 2. Interactive Manual Point Selection Tool
    if alignment_mode == "manual":
        pts_ref, pts_target = get_manual_matches(front_bev, side_bev)
        if len(pts_ref) >= 4:
            # H_corr maps: Target (side_bev) coordinates -> Reference (front_bev) coordinates
            H_corr, mask = cv2.findHomography(pts_target, pts_ref, cv2.RANSAC, 5.0)
            if H_corr is not None:
                print("Successfully calculated correction homography from manual points!")
                return H_corr @ H_side
            else:
                print("Homography estimation failed from manual points. Using default extrinsics.")
        else:
            print(f"Insufficient manual points registered ({len(pts_ref)} clicked, need at least 4). Using default extrinsics.")

    return H_side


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
    # Load calibration parameters
    K_front, dist_front = load_intrinsics(args.front_intrinsics)
    K_left, dist_left = load_intrinsics(args.left_intrinsics)
    K_right, dist_right = load_intrinsics(args.right_intrinsics)
    
    # Load or generate Front Homography
    if os.path.exists(args.front_homography):
        front_H = np.loadtxt(args.front_homography, dtype=np.float64)
    else:
        print(f"Warning: Front homography file {args.front_homography} not found. Constructing analytical homography.")
        front_extrinsics = CAMERA_EXTRINSICS["front"]
        front_H = image_to_ground_homography(K_front, front_extrinsics)
        
    if front_H.shape != (3, 3):
        raise ValueError("Expected 3x3 homography in {}".format(args.front_homography))

    # Load and undistort images
    front_img = maybe_undistort(load_image(args.front), K_front, dist_front, args.undistort)
    left_img = maybe_undistort(load_image(args.left), K_left, dist_left, args.undistort)
    right_img = maybe_undistort(load_image(args.right), K_right, dist_right, args.undistort)

    # Load or fallback warp Front BEV
    if args.front_bev and os.path.exists(args.front_bev):
        front_bev = load_image(args.front_bev)
    else:
        # Fallback: use the front homography to generate the front BEV.
        interp = cv2.INTER_NEAREST if args.segmented else cv2.INTER_LINEAR
        front_bev = cv2.warpPerspective(front_img, front_H, (args.canvas_width, args.canvas_height), flags=interp)

    canvas_h, canvas_w = front_bev.shape[:2]
    canvas_size = (canvas_w, canvas_h)

    # Calculate adjusted extrinsics using specified arguments or new base configuration
    extrinsics = adjusted_extrinsics(
        args.side_height_delta_cm,
        front_pitch_deg=args.front_pitch_deg,
        left_pitch_deg=args.left_pitch_deg,
        right_pitch_deg=args.right_pitch_deg,
        left_yaw_deg=args.left_yaw_deg,
        right_yaw_deg=args.right_yaw_deg,
    )
    
    # Derive hybrid analytical homographies using updated setup
    homographies = derive_hybrid_homographies(front_H, K_front, K_left, K_right, extrinsics)

    # Step 1: Initial (analytical) warp of sides into BEV canvas for comparison
    left_bev_init, left_mask_init = warp_to_front_bev_canvas(
        left_img, homographies["left"], canvas_size, segmented=args.segmented, background_value=args.seg_background
    )
    right_bev_init, right_mask_init = warp_to_front_bev_canvas(
        right_img, homographies["right"], canvas_size, segmented=args.segmented, background_value=args.seg_background
    )

    # Step 2: Feature alignment / manual adjustment to correct human placement error
    print(f"\n--- Refining Side Camera Alignment (Mode: {args.alignment_mode}) ---")
    
    # Correct left camera homography
    H_left_final = align_bev_homography(
        front_bev, left_bev_init.astype(np.uint8), homographies["left"], alignment_mode=args.alignment_mode
    )
    # Correct right camera homography
    H_right_final = align_bev_homography(
        front_bev, right_bev_init.astype(np.uint8), homographies["right"], alignment_mode=args.alignment_mode
    )

    # Store corrected final homographies
    homographies["left"] = H_left_final
    homographies["right"] = H_right_final

    # Step 3: Final warp with calibrated/aligned homographies
    left_bev, left_mask = warp_to_front_bev_canvas(
        left_img, homographies["left"], canvas_size, segmented=args.segmented, background_value=args.seg_background
    )
    right_bev, right_mask = warp_to_front_bev_canvas(
        right_img, homographies["right"], canvas_size, segmented=args.segmented, background_value=args.seg_background
    )
    front_mask = existing_bev_mask(front_bev, segmented=args.segmented, background_value=args.seg_background)

    # Step 4: Final composite merging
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

    # Save final warped images and homographies
    os.makedirs(args.output_dir, exist_ok=True)
    suffix = "_seg" if args.segmented else ""
    cv2.imwrite(os.path.join(args.output_dir, "left_hybrid_bev{}.png".format(suffix)), left_bev.astype(np.uint8))
    cv2.imwrite(os.path.join(args.output_dir, "right_hybrid_bev{}.png".format(suffix)), right_bev.astype(np.uint8))
    cv2.imwrite(os.path.join(args.output_dir, "merged_hybrid_bev{}.png".format(suffix)), merged)

    np.savetxt(os.path.join(args.output_dir, "front_cnn_homography.txt"), homographies["front"])
    np.savetxt(os.path.join(args.output_dir, "left_hybrid_homography.txt"), homographies["left"])
    np.savetxt(os.path.join(args.output_dir, "right_hybrid_homography.txt"), homographies["right"])
    np.savetxt(os.path.join(args.output_dir, "ground_to_front_cnn_bev.txt"), homographies["ground_to_front_cnn_bev"])

    print("\n============================================================")
    print("Process Finished Successfully!")
    print("============================================================")
    print("Applied left/right height delta: {:.3f} cm".format(args.side_height_delta_cm))
    print("Using pitches front/left/right: {:.3f}, {:.3f}, {:.3f} deg".format(
        extrinsics["front"]["pitch_deg"],
        extrinsics["left"]["pitch_deg"],
        extrinsics["right"]["pitch_deg"],
    ))
    print("Using yaws left/right: {:.3f}, {:.3f} deg".format(
        extrinsics["left"]["yaw_deg"],
        extrinsics["right"]["yaw_deg"],
    ))
    print("Saved outputs to:", args.output_dir)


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
        default=0.0,
        help="Extra height added to left/right camera Y positions, in centimetres.",
    )
    parser.add_argument("--front-pitch-deg", type=float, default=None)
    parser.add_argument("--left-pitch-deg", type=float, default=None)
    parser.add_argument("--right-pitch-deg", type=float, default=None)
    parser.add_argument("--left-yaw-deg", type=float, default=None)
    parser.add_argument("--right-yaw-deg", type=float, default=None)
    parser.add_argument("--canvas-width", type=int, default=2766, help="Used only if --front-bev is omitted.")
    parser.add_argument("--canvas-height", type=int, default=1439, help="Used only if --front-bev is omitted.")
    
    # New alignment arguments
    parser.add_argument(
        "--alignment-mode",
        choices=["none", "orb", "manual"],
        default="none",
        help="Feature refinement mode: 'none' for pure extrinsics, 'orb' for auto matching, 'manual' for clicking identical points."
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
