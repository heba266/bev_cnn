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
# Camera Extrinsics (y is up, x is left, z is forward)
# ============================================================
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
        print(f"Warning: Intrinsics file '{path}' not found. Creating a dummy calibration.")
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


def load_image(path, check_segmented=False):
    """
    Loads an image, and if check_segmented is enabled, detects if it is an inverted mask
    (black lanes on white background) and auto-inverts it to standard (white lanes on black background).
    """
    if not os.path.exists(path):
        print(f"Warning: Image '{path}' not found. Creating a visible placeholder pattern.")
        # Create a bright checkerboard/grid placeholder
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        for r in range(0, 720, 80):
            for c in range(0, 1280, 80):
                if (r // 80 + c // 80) % 2 == 0:
                    img[r:r+80, c:c+80] = [60, 60, 60]
                else:
                    img[r:r+80, c:c+80] = [120, 120, 120]
        cv2.putText(img, f"MISSING FILE: {os.path.basename(path)}", (50, 360), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        return img
    
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Could not read image: {}".format(path))
        
    if image.ndim == 2:
        pass
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        
    # Standardize resolutions slightly off (e.g. 639x480, 642x487) back to standard 640x480
    h, w = image.shape[:2]
    if (w, h) != (640, 480) and check_segmented:
        print(f"Aligning resolution of '{os.path.basename(path)}' from ({w}x{h}) to standard (640x480)")
        image = cv2.resize(image, (640, 480), interpolation=cv2.INTER_NEAREST)

    # Auto-Inversion check if it is a segmented mask
    if check_segmented:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        white_ratio = np.sum(binary == 255) / binary.size
        if white_ratio > 0.5:
            print(f"Detected inverted mask in '{os.path.basename(path)}' (black lanes, white background). Inverting internally...")
            # Invert image internally so lanes are white (255) and background is black (0)
            if image.ndim == 3:
                image = cv2.bitwise_not(image)
            else:
                image = cv2.bitwise_not(binary)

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
    H_front_img_to_ground = image_to_ground_homography(K_front, extrinsics["front"])
    H_left_img_to_ground = image_to_ground_homography(K_left, extrinsics["left"])
    H_right_img_to_ground = image_to_ground_homography(K_right, extrinsics["right"])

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

def get_manual_matches_raw(img_front_bev, img_side_raw, H_side_analytical, canvas_size, title_ref="Front BEV Canvas", title_target="Raw Side Image"):
    print(f"\n--- Manual Calibration Alignment: {title_target} -> {title_ref} ---")
    print("Instructions:")
    print("1. Find a distinctive ground landmark/lane line visible in BOTH images.")
    print("2. Left-click the point in the REFERENCE window (Front BEV Canvas).")
    print("3. Left-click the exact same landmark in the RAW Target Camera window.")
    print("4. Repeat this for at least 4 pairs of points (more points = better alignment).")
    print("5. Press 'q' or 'ENTER' when finished.")
    print("6. Press 'c' to clear points and start over.")

    ref_points = []
    target_points = []
    
    max_display_height = 800
    h_ref, w_ref = img_front_bev.shape[:2]
    scale_ref = 1.0
    if h_ref > max_display_height:
        scale_ref = max_display_height / h_ref
    disp_ref = cv2.resize(img_front_bev, (int(w_ref * scale_ref), int(h_ref * scale_ref)))

    h_tgt, w_tgt = img_side_raw.shape[:2]
    scale_tgt = 1.0
    if h_tgt > max_display_height:
        scale_tgt = max_display_height / h_tgt
    disp_target = cv2.resize(img_side_raw, (int(w_tgt * scale_tgt), int(h_tgt * scale_tgt)))

    draw_ref = disp_ref.copy()
    draw_target = disp_target.copy()

    def on_click_ref(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(ref_points) == len(target_points):
                orig_x = int(x / scale_ref)
                orig_y = int(y / scale_ref)
                ref_points.append([orig_x, orig_y])
                
                cv2.circle(draw_ref, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(draw_ref, str(len(ref_points)), (x+8, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow(title_ref, draw_ref)
                print(f"Ref Point {len(ref_points)} registered: ({orig_x}, {orig_y}). Now click matching Raw Side point.")
            else:
                print("Please click the corresponding point on the Raw Side window first!")

    def on_click_target(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(target_points) < len(ref_points):
                orig_x = int(x / scale_tgt)
                orig_y = int(y / scale_tgt)
                target_points.append([orig_x, orig_y])
                
                cv2.circle(draw_target, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(draw_target, str(len(target_points)), (x+8, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow(title_target, draw_target)
                print(f"Raw Target Point {len(target_points)} registered: ({orig_x}, {orig_y}).")
            else:
                print("Please click a point on the Front BEV window first!")

    cv2.namedWindow(title_ref, cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(title_target, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(title_ref, draw_ref)
    cv2.imshow(title_target, draw_target)
    
    cv2.setMouseCallback(title_ref, on_click_ref)
    cv2.setMouseCallback(title_target, on_click_target)

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q') or key == 13: # 'q' or Enter
            break
        elif key == ord('c'):
            ref_points.clear()
            target_points.clear()
            draw_ref = disp_ref.copy()
            draw_target = disp_target.copy()
            cv2.imshow(title_ref, draw_ref)
            cv2.imshow(title_target, draw_target)
            print("Cleared all points. Restarting.")

    cv2.destroyWindow(title_ref)
    cv2.destroyWindow(title_target)

    min_pts = min(len(ref_points), len(target_points))
    pts_ref = np.array(ref_points[:min_pts], dtype=np.float32)
    pts_target = np.array(target_points[:min_pts], dtype=np.float32)
    return pts_ref, pts_target


# ============================================================
# Feature Detection & Alignment Pipeline
# ============================================================

def align_bev_homography(front_bev, side_bev_init, side_img_raw, H_side_analytical, canvas_size, alignment_mode="manual", min_matches=4):
    if alignment_mode == "none":
        return H_side_analytical

    # 1. ORB Alignment Attempt
    if alignment_mode == "orb":
        print("Running ORB-based automatic alignment...")
        gray_front = cv2.cvtColor(front_bev, cv2.COLOR_BGR2GRAY) if front_bev.ndim == 3 else front_bev
        gray_side = cv2.cvtColor(side_bev_init, cv2.COLOR_BGR2GRAY) if side_bev_init.ndim == 3 else side_bev_init

        detector = cv2.ORB_create(nfeatures=3000)
        kp_front, des_front = detector.detectAndCompute(gray_front, None)
        kp_side, des_side = detector.detectAndCompute(gray_side, None)

        if des_front is not None and des_side is not None:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = matcher.match(des_front, des_side)
            matches = sorted(matches, key=lambda x: x.distance)

            if len(matches) >= min_matches:
                pts_front = np.float32([kp_front[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                pts_side_bev = np.float32([kp_side[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

                H_corr, mask = cv2.findHomography(pts_side_bev, pts_front, cv2.RANSAC, 5.0)
                if H_corr is not None:
                    print(f"Automatic ORB alignment successful! (Used {np.sum(mask)}/{len(matches)} matches)")
                    return H_corr @ H_side_analytical
                else:
                    print("Homography estimation failed from matches.")
            else:
                print(f"Not enough good ORB matches ({len(matches)} < {min_matches}).")
        else:
            print("Feature extraction failed (likely due to missing images/placeholders).")

        print("--> ORB alignment failed! Falling back to MANUAL mode.")
        alignment_mode = "manual"

    # 2. Manual Alignment
    if alignment_mode == "manual":
        pts_canvas, pts_raw = get_manual_matches_raw(
            front_bev, side_img_raw, H_side_analytical, canvas_size
        )
        if len(pts_canvas) >= 4:
            H_direct, mask = cv2.findHomography(pts_raw, pts_canvas, cv2.RANSAC, 5.0)
            if H_direct is not None:
                print("Direct manual Homography calculated successfully!")
                return H_direct
            else:
                print("Homography estimation failed from manual inputs. Using analytical model.")
        else:
            print(f"Insufficient manual points clicked ({len(pts_canvas)}/4 required). Using analytical model.")

    return H_side_analytical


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
    """
    Overlay-merge of segmented lane marks. Since lanes are white (255) and background is 0,
    we can use a safe overlay logic.
    """
    merged = np.full_like(front_bev, background_value)

    # Clean valid maps
    left_valid = left_mask * foreground_mask(left_bev, background_value)
    right_valid = right_mask * foreground_mask(right_bev, background_value)
    front_valid = front_mask * foreground_mask(front_bev, background_value)

    # Stitch using prioritised overlays
    v_right = right_valid > 0.5
    merged[v_right] = right_bev[v_right]
    
    v_left = left_valid > 0.5
    merged[v_left] = left_bev[v_left]
    
    v_front = front_valid > 0.5
    merged[v_front] = front_bev[v_front]

    return merged


# ============================================================
# Main Pipeline
# ============================================================

def run(args):
    # Verify critical paths
    critical_missing = False
    for path_name, path_val in [
        ("--front", args.front),
        ("--left", args.left),
        ("--right", args.right)
    ]:
        if not os.path.exists(path_val):
            print(f"ERROR: Crucial image file is missing at path: '{path_val}'")
            critical_missing = True
            
    if critical_missing:
        print("\nPlease fix paths. Continuing with placeholder generators so pipeline doesn't break...")

    # Load calibrations
    K_front, dist_front = load_intrinsics(args.front_intrinsics)
    K_left, dist_left = load_intrinsics(args.left_intrinsics)
    K_right, dist_right = load_intrinsics(args.right_intrinsics)
    
    # Load or generate Front Homography
    if os.path.exists(args.front_homography):
        front_H = np.loadtxt(args.front_homography, dtype=np.float64)
    else:
        print(f"Warning: Front homography file '{args.front_homography}' not found. Constructing analytical homography.")
        front_extrinsics = CAMERA_EXTRINSICS["front"]
        front_H = image_to_ground_homography(K_front, front_extrinsics)
        
    if front_H.shape != (3, 3):
        raise ValueError("Expected 3x3 homography in {}".format(args.front_homography))

    # Load images (with checking and resolving inverted masks internally!)
    front_img = maybe_undistort(load_image(args.front, check_segmented=args.segmented), K_front, dist_front, args.undistort)
    left_img = maybe_undistort(load_image(args.left, check_segmented=args.segmented), K_left, dist_left, args.undistort)
    right_img = maybe_undistort(load_image(args.right, check_segmented=args.segmented), K_right, dist_right, args.undistort)

    # Load or fallback warp Front BEV
    if args.front_bev and os.path.exists(args.front_bev):
        front_bev = load_image(args.front_bev, check_segmented=args.segmented)
    else:
        interp = cv2.INTER_NEAREST if args.segmented else cv2.INTER_LINEAR
        front_bev = cv2.warpPerspective(front_img, front_H, (args.canvas_width, args.canvas_height), flags=interp)

    canvas_h, canvas_w = front_bev.shape[:2]
    canvas_size = (canvas_w, canvas_h)

    # Calculate analytical extrinsics
    extrinsics = adjusted_extrinsics(
        args.side_height_delta_cm,
        front_pitch_deg=args.front_pitch_deg,
        left_pitch_deg=args.left_pitch_deg,
        right_pitch_deg=args.right_pitch_deg,
        left_yaw_deg=args.left_yaw_deg,
        right_yaw_deg=args.right_yaw_deg,
    )
    
    # Derive analytical homographies
    homographies = derive_hybrid_homographies(front_H, K_front, K_left, K_right, extrinsics)

    # Step 1: Analytical warp of sides into BEV canvas (initial estimate)
    left_bev_init, left_mask_init = warp_to_front_bev_canvas(
        left_img, homographies["left"], canvas_size, segmented=args.segmented, background_value=args.seg_background
    )
    right_bev_init, right_mask_init = warp_to_front_bev_canvas(
        right_img, homographies["right"], canvas_size, segmented=args.segmented, background_value=args.seg_background
    )

    # Step 2: Refined Alignment (with auto-fallback to manual, and raw-matching fixes)
    print(f"\n--- Refining Side Camera Alignment (Mode: {args.alignment_mode}) ---")
    
    H_left_final = align_bev_homography(
        front_bev, left_bev_init.astype(np.uint8), left_img, homographies["left"], canvas_size, alignment_mode=args.alignment_mode
    )
    H_right_final = align_bev_homography(
        front_bev, right_bev_init.astype(np.uint8), right_img, homographies["right"], canvas_size, alignment_mode=args.alignment_mode
    )

    # Update with corrected homographies
    homographies["left"] = H_left_final
    homographies["right"] = H_right_final

    # Step 3: Final corrected warp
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
            left_mask=left_mask,
            right_mask=right_mask,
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

    # Save outputs
    os.makedirs(args.output_dir, exist_ok=True)
    suffix = "_seg" if args.segmented else ""
    
    # Save standard merged (white lanes on black background)
    cv2.imwrite(os.path.join(args.output_dir, "left_hybrid_bev{}.png".format(suffix)), left_bev.astype(np.uint8))
    cv2.imwrite(os.path.join(args.output_dir, "right_hybrid_bev{}.png".format(suffix)), right_bev.astype(np.uint8))
    cv2.imwrite(os.path.join(args.output_dir, "merged_hybrid_bev{}.png".format(suffix)), merged)
    
    # Also save an inverted merged version matching your input style (black lanes on white background)
    if args.segmented:
        merged_inverted = cv2.bitwise_not(merged)
        cv2.imwrite(os.path.join(args.output_dir, "merged_hybrid_bev{}_inverted.png".format(suffix)), merged_inverted)

    np.savetxt(os.path.join(args.output_dir, "front_cnn_homography.txt"), homographies["front"])
    np.savetxt(os.path.join(args.output_dir, "left_hybrid_homography.txt"), homographies["left"])
    np.savetxt(os.path.join(args.output_dir, "right_hybrid_homography.txt"), homographies["right"])
    np.savetxt(os.path.join(args.output_dir, "ground_to_front_cnn_bev.txt"), homographies["ground_to_front_cnn_bev"])

    print("\n============================================================")
    print("Process Finished Successfully!")
    print("============================================================")
    print("Saved standard stitched BEV to: ", os.path.join(args.output_dir, "merged_hybrid_bev{}.png".format(suffix)))
    if args.segmented:
        print("Saved inverted stitched BEV to: ", os.path.join(args.output_dir, "merged_hybrid_bev{}_inverted.png".format(suffix)))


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
