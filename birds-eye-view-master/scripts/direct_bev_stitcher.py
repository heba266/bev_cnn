import argparse
import os
import cv2
import numpy as np

def load_image(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found at: {path}")
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not decode image at: {path}")
    return img


def get_manual_matches_direct(img_front_bev, img_side_raw, title_ref="Front BEV Canvas (Ground plane)", title_target="Raw Side Image (Perspective)"):
    """
    Directly maps points from Raw Side Image onto Front BEV Canvas coordinates.
    This generates a 100% direct homography ignoring all physical camera extrinsics.
    """
    print(f"\n--- Direct Image-to-BEV Alignment: {title_target} -> {title_ref} ---")
    print("Instructions:")
    print("1. Find a distinctive physical ground point (like a lane intersection or corner) visible in BOTH windows.")
    print("2. Left-click the point in the REFERENCE window (Front BEV Canvas).")
    print("3. Left-click the exact same point in the RAW side target window.")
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
                print(f"BEV Canvas Point {len(ref_points)}: ({orig_x}, {orig_y}). Click matching Raw Side point.")

    def on_click_target(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(target_points) < len(ref_points):
                orig_x = int(x / scale_tgt)
                orig_y = int(y / scale_tgt)
                target_points.append([orig_x, orig_y])
                
                cv2.circle(draw_target, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(draw_target, str(len(target_points)), (x+8, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow(title_target, draw_target)
                print(f"Raw Side Point {len(target_points)}: ({orig_x}, {orig_y}).")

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
            print("Cleared clicked points.")

    cv2.destroyWindow(title_ref)
    cv2.destroyWindow(title_target)

    min_pts = min(len(ref_points), len(target_points))
    return np.array(ref_points[:min_pts], dtype=np.float32), np.array(target_points[:min_pts], dtype=np.float32)


def compute_direct_homography(img_front_bev, img_side_raw, mode="manual", min_matches=4):
    """
    Computes direct homography mapping raw side image pixels directly onto Front BEV canvas coordinates.
    """
    if mode == "orb":
        print("Finding matching features using ORB...")
        g_ref = cv2.cvtColor(img_front_bev, cv2.COLOR_BGR2GRAY)
        g_tgt = cv2.cvtColor(img_side_raw, cv2.COLOR_BGR2GRAY)
        
        detector = cv2.ORB_create(nfeatures=5000)
        kp_ref, des_ref = detector.detectAndCompute(g_ref, None)
        kp_tgt, des_tgt = detector.detectAndCompute(g_tgt, None)
        
        if des_ref is not None and des_tgt is not None:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = matcher.match(des_ref, des_tgt)
            matches = sorted(matches, key=lambda x: x.distance)
            
            if len(matches) >= min_matches:
                pts_ref = np.float32([kp_ref[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                pts_tgt = np.float32([kp_tgt[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                
                H, mask = cv2.findHomography(pts_tgt, pts_ref, cv2.RANSAC, 5.0)
                if H is not None:
                    print(f"ORB successful! Found homography using {np.sum(mask)} inliers.")
                    return H
            else:
                print("Too few matching keypoints detected.")
        else:
            print("Feature extraction failed.")
            
        print("--> ORB failed. Falling back to MANUAL mode.")
        mode = "manual"

    if mode == "manual":
        pts_canvas, pts_raw = get_manual_matches_direct(img_front_bev, img_side_raw)
        if len(pts_canvas) >= 4:
            H, mask = cv2.findHomography(pts_raw, pts_canvas, cv2.RANSAC, 5.0)
            if H is not None:
                print("Successfully calculated direct homography from manual inputs!")
                return H
                
    raise RuntimeError("Failed to compute a valid homography matrix.")


def warp_and_mask(image, H, canvas_size):
    mask_src = np.ones(image.shape[:2], dtype=np.float32)
    warped = cv2.warpPerspective(image, H, canvas_size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(mask_src, H, canvas_size, flags=cv2.INTER_NEAREST)
    return warped, np.clip(mask, 0.0, 1.0)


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


def main():
    parser = argparse.ArgumentParser(
        description="Warp raw side images onto an existing Front BEV anchor directly, without physical extrinsics."
    )
    parser.add_argument("--front-bev", required=True, help="Your pre-aligned Front BEV image (anchor canvas)")
    parser.add_argument("--left", required=True, help="Raw Left Camera image")
    parser.add_argument("--right", required=True, help="Raw Right Camera image")
    parser.add_argument("--alignment-mode", choices=["orb", "manual"], default="manual")
    parser.add_argument("--output-dir", default="output/direct_bev")
    args = parser.parse_args()

    print("=============================================================")
    print("Starting Direct Image-to-BEV Extrinsic-Free Stitching Pipeline")
    print("=============================================================")

    # Load images
    img_front_bev = load_image(args.front_bev)
    img_left_raw = load_image(args.left)
    img_right_raw = load_image(args.right)

    h_canvas, w_canvas = img_front_bev.shape[:2]
    canvas_size = (w_canvas, h_canvas)

    # 1. Compute Direct Homographies directly into the Front BEV coordinates
    print("\n--- Processing LEFT raw image direct mapping ---")
    H_left_direct = compute_direct_homography(img_front_bev, img_left_raw, mode=args.alignment_mode)
    
    print("\n--- Processing RIGHT raw image direct mapping ---")
    H_right_direct = compute_direct_homography(img_front_bev, img_right_raw, mode=args.alignment_mode)

    # 2. Warp
    print("\nWarping side images onto BEV canvas...")
    left_bev, left_mask = warp_and_mask(img_left_raw, H_left_direct, canvas_size)
    right_bev, right_mask = warp_and_mask(img_right_raw, H_right_direct, canvas_size)
    
    # Generate validity mask for the front BEV (non-black pixels)
    gray_front = cv2.cvtColor(img_front_bev, cv2.COLOR_BGR2GRAY)
    front_mask = (gray_front > 5).astype(np.float32)

    # 3. Blending and Merging
    print("Blending all three cameras together...")
    merged_bev = merge_weighted(
        img_front_bev, left_bev, right_bev, front_mask, left_mask, right_mask
    )

    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(args.output_dir, "left_direct_bev.png"), left_bev)
    cv2.imwrite(os.path.join(args.output_dir, "right_direct_bev.png"), right_bev)
    cv2.imwrite(os.path.join(args.output_dir, "merged_direct_bev.png"), merged_bev)
    
    np.savetxt(os.path.join(args.output_dir, "left_direct_homography.txt"), H_left_direct)
    np.savetxt(os.path.join(args.output_dir, "right_direct_homography.txt"), H_right_direct)

    print("\nProcess finished successfully!")
    print(f"Stitched BEV saved to: {os.path.join(args.output_dir, 'merged_direct_bev.png')}")
    print(f"Direct matrices saved in: {args.output_dir}\n")

if __name__ == "__main__":
    main()
