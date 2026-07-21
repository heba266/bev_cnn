#!/usr/bin/env python3
"""
Warp segmented camera masks into BEV individually, without feather blending.

Use this as a debugging tool to verify that your saved homographies correctly map
front/left/right segmentation masks into the same BEV canvas.

It reads the calibration JSON produced by bev_manual_homography_calibration.py:
  - H_front_to_bev
  - H_left_to_bev
  - H_right_to_bev
  - image_sizes_wh.bev_canvas

Recommended for your case if masks are black lanes on white background:

  python warp_segmentations_to_bev.py \
    --calib homographies_bev_auto.json \
    --front-seg front_mask.png \
    --left-seg left_mask.png \
    --right-seg right_mask.png \
    --input-lane-black \
    --output-lane-black \
    --binary-input \
    --out-dir seg_bev_debug

Outputs:
  seg_bev_debug/front_seg_bev.png
  seg_bev_debug/left_seg_bev.png
  seg_bev_debug/right_seg_bev.png
  seg_bev_debug/front_footprint.png
  seg_bev_debug/left_footprint.png
  seg_bev_debug/right_footprint.png
  seg_bev_debug/contact_sheet.png
  seg_bev_debug/color_lane_overlay.png
  seg_bev_debug/max_union_no_feather.png

Notes:
  - Internally, this script represents lane as white/high confidence.
  - If --input-lane-black is used, it inverts your masks before warping.
  - If --output-lane-black is used, individual saved BEV masks are converted back
    to lane=black/background=white for viewing.
  - Outside each camera footprint is set to gray in lane-black view so you don't
    confuse "outside camera view" with a black lane.
"""

import argparse
import json
import os
from typing import Dict, Tuple

import cv2
import numpy as np


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def normalize_01(img: np.ndarray) -> np.ndarray:
    gray = to_gray(img).astype(np.float32)
    if gray.max() > 1.5:
        gray /= 255.0
    return np.clip(gray, 0.0, 1.0)


def load_calib(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    required = ["H_front_to_bev", "H_left_to_bev", "H_right_to_bev"]
    for k in required:
        if k not in data:
            raise KeyError(f"Calibration JSON missing key: {k}")
        data[k] = np.array(data[k], dtype=np.float64)

    if "image_sizes_wh" not in data or "bev_canvas" not in data["image_sizes_wh"]:
        raise KeyError("Calibration JSON missing image_sizes_wh.bev_canvas")

    data["bev_size_wh"] = tuple(int(x) for x in data["image_sizes_wh"]["bev_canvas"])
    return data



def maybe_resize_seg_to_calib(seg: np.ndarray, expected_wh: Tuple[int, int], name: str, binary_input: bool, do_resize: bool) -> np.ndarray:
    expected_w, expected_h = expected_wh
    h, w = seg.shape[:2]
    if (w, h) == (expected_w, expected_h):
        return seg
    print(f"[WARN] {name} segmentation size {(w, h)} != calibration raw size {(expected_w, expected_h)}.")
    print("       The homography is defined on calibration/raw pixel coordinates.")
    if not do_resize:
        print("       Not resizing. If your segmentation mask is just resized from raw, rerun with --resize-seg-to-calib-size")
        return seg
    interp = cv2.INTER_NEAREST if binary_input else cv2.INTER_LINEAR
    resized = cv2.resize(seg, (expected_w, expected_h), interpolation=interp)
    print(f"       Resized {name} segmentation to {(expected_w, expected_h)} before warping.")
    return resized

def warp_mask_to_bev(
    mask_img: np.ndarray,
    H: np.ndarray,
    bev_size_wh: Tuple[int, int],
    input_lane_black: bool = False,
    binary_input: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      warped_lane_white_float: HxW float32, lane=1, background=0
      footprint: HxW uint8, valid camera footprint = 255
    """
    m = normalize_01(mask_img)

    # Convert input to internal convention: lane = high/white.
    if input_lane_black:
        m = 1.0 - m

    interp = cv2.INTER_NEAREST if binary_input else cv2.INTER_LINEAR
    warped = cv2.warpPerspective(
        m,
        H,
        bev_size_wh,
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(np.float32)
    warped = np.clip(warped, 0.0, 1.0)

    # Valid footprint tells us which BEV pixels are actually covered by this camera.
    h, w = m.shape[:2]
    valid_src = np.ones((h, w), dtype=np.uint8) * 255
    footprint = cv2.warpPerspective(
        valid_src,
        H,
        bev_size_wh,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    footprint = ((footprint > 0).astype(np.uint8) * 255)
    return warped, footprint


def format_for_view(
    lane_white_float: np.ndarray,
    footprint: np.ndarray,
    output_lane_black: bool = False,
    threshold: float = 0.5,
    binary_output: bool = True,
    outside_gray: bool = True,
) -> np.ndarray:
    """Convert internal lane-white probability to a viewable uint8 mask."""
    if binary_output:
        lane_white = (lane_white_float >= threshold).astype(np.uint8) * 255
    else:
        lane_white = (np.clip(lane_white_float, 0, 1) * 255).astype(np.uint8)

    valid = footprint > 0

    if output_lane_black:
        # Inside valid footprint: lane black, background white.
        out = 255 - lane_white
        if outside_gray:
            out[~valid] = 127
        else:
            out[~valid] = 255
    else:
        # Lane white, background black. Outside footprint stays black unless gray requested.
        out = lane_white.copy()
        if outside_gray:
            out[~valid] = 40
        else:
            out[~valid] = 0
    return out


def add_label(img: np.ndarray, text: str) -> np.ndarray:
    if img.ndim == 2:
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        vis = img.copy()
    cv2.rectangle(vis, (0, 0), (min(vis.shape[1], 420), 36), (0, 0, 0), -1)
    cv2.putText(vis, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
    return vis


def resize_to_height(img: np.ndarray, height: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == height:
        return img
    scale = height / float(h)
    return cv2.resize(img, (int(round(w * scale)), height), interpolation=cv2.INTER_AREA)


def make_contact_sheet(front_view, left_view, right_view, front_fp, left_fp, right_fp) -> np.ndarray:
    panels = [
        add_label(front_view, "front seg BEV"),
        add_label(left_view, "left seg BEV"),
        add_label(right_view, "right seg BEV"),
        add_label(front_fp, "front footprint"),
        add_label(left_fp, "left footprint"),
        add_label(right_fp, "right footprint"),
    ]

    # To avoid enormous contact sheets, scale each panel to a common smaller height.
    target_h = min(420, panels[0].shape[0])
    panels = [resize_to_height(p, target_h) for p in panels]

    # Make all panels same width by padding.
    max_w = max(p.shape[1] for p in panels)
    padded = []
    for p in panels:
        if p.shape[1] < max_w:
            pad = np.zeros((p.shape[0], max_w - p.shape[1], 3), dtype=np.uint8)
            p = np.hstack([p, pad])
        padded.append(p)

    row1 = np.hstack(padded[:3])
    row2 = np.hstack(padded[3:])
    return np.vstack([row1, row2])


def make_color_lane_overlay(front_lane, left_lane, right_lane, threshold: float = 0.5) -> np.ndarray:
    """
    Color overlay for debugging alignment, no feather blending:
      front lane = red
      left lane  = green
      right lane = blue
    Overlaps appear as mixed colors.
    """
    f = (front_lane >= threshold).astype(np.uint8)
    l = (left_lane >= threshold).astype(np.uint8)
    r = (right_lane >= threshold).astype(np.uint8)
    h, w = f.shape[:2]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    # OpenCV BGR: right=blue, left=green, front=red
    overlay[..., 0] = r * 255
    overlay[..., 1] = l * 255
    overlay[..., 2] = f * 255
    return overlay


def main():
    ap = argparse.ArgumentParser(description="Warp front/left/right segmentation masks to BEV individually, without blending.")
    ap.add_argument("--calib", required=True, help="Calibration JSON from bev_manual_homography_calibration.py")
    ap.add_argument("--front-seg", required=True, help="Front segmentation mask/probability map")
    ap.add_argument("--left-seg", required=True, help="Left segmentation mask/probability map")
    ap.add_argument("--right-seg", required=True, help="Right segmentation mask/probability map")
    ap.add_argument("--out-dir", default="seg_bev_debug", help="Output directory")
    ap.add_argument("--binary-input", action="store_true", help="Use nearest-neighbor warp for binary masks")
    ap.add_argument("--resize-seg-to-calib-size", action="store_true", help="If a segmentation mask size differs from the raw calibration image size, resize it to the calibration size before warping. Use only if there was simple resize, no crop/pad.")
    ap.add_argument("--input-lane-black", action="store_true", help="Input masks are lane=black/0 and background=white/255")
    ap.add_argument("--output-lane-black", action="store_true", help="Save individual BEV masks as lane=black and background=white")
    ap.add_argument("--threshold", type=float, default=0.5, help="Threshold for binary/debug visualization")
    ap.add_argument("--save-prob", action="store_true", help="Also save lane-white probability BEV images")
    ap.add_argument("--no-outside-gray", action="store_true", help="Do not mark outside-camera-footprint pixels as gray in individual views")
    args = ap.parse_args()

    ensure_dir(args.out_dir)
    calib = load_calib(args.calib)
    bev_size_wh = calib["bev_size_wh"]

    print(f"BEV canvas size: {bev_size_wh}")
    print("Input polarity:", "lane=black" if args.input_lane_black else "lane=white")
    print("Output polarity:", "lane=black" if args.output_lane_black else "lane=white")

    front_seg = read_image(args.front_seg)
    left_seg = read_image(args.left_seg)
    right_seg = read_image(args.right_seg)

    sizes = calib.get("image_sizes_wh", {})
    if "front_raw" in sizes:
        front_seg = maybe_resize_seg_to_calib(front_seg, tuple(sizes["front_raw"]), "front", args.binary_input, args.resize_seg_to_calib_size)
    if "left_raw" in sizes:
        left_seg = maybe_resize_seg_to_calib(left_seg, tuple(sizes["left_raw"]), "left", args.binary_input, args.resize_seg_to_calib_size)
    if "right_raw" in sizes:
        right_seg = maybe_resize_seg_to_calib(right_seg, tuple(sizes["right_raw"]), "right", args.binary_input, args.resize_seg_to_calib_size)

    front_bev, front_fp = warp_mask_to_bev(
        front_seg, calib["H_front_to_bev"], bev_size_wh,
        input_lane_black=args.input_lane_black,
        binary_input=args.binary_input,
    )
    left_bev, left_fp = warp_mask_to_bev(
        left_seg, calib["H_left_to_bev"], bev_size_wh,
        input_lane_black=args.input_lane_black,
        binary_input=args.binary_input,
    )
    right_bev, right_fp = warp_mask_to_bev(
        right_seg, calib["H_right_to_bev"], bev_size_wh,
        input_lane_black=args.input_lane_black,
        binary_input=args.binary_input,
    )

    outside_gray = not args.no_outside_gray
    front_view = format_for_view(front_bev, front_fp, args.output_lane_black, args.threshold, True, outside_gray)
    left_view = format_for_view(left_bev, left_fp, args.output_lane_black, args.threshold, True, outside_gray)
    right_view = format_for_view(right_bev, right_fp, args.output_lane_black, args.threshold, True, outside_gray)

    cv2.imwrite(os.path.join(args.out_dir, "front_seg_bev.png"), front_view)
    cv2.imwrite(os.path.join(args.out_dir, "left_seg_bev.png"), left_view)
    cv2.imwrite(os.path.join(args.out_dir, "right_seg_bev.png"), right_view)

    cv2.imwrite(os.path.join(args.out_dir, "front_footprint.png"), front_fp)
    cv2.imwrite(os.path.join(args.out_dir, "left_footprint.png"), left_fp)
    cv2.imwrite(os.path.join(args.out_dir, "right_footprint.png"), right_fp)

    # Save optional internal lane-white probability maps.
    if args.save_prob:
        cv2.imwrite(os.path.join(args.out_dir, "front_seg_bev_probability_lane_white.png"), (front_bev * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(args.out_dir, "left_seg_bev_probability_lane_white.png"), (left_bev * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(args.out_dir, "right_seg_bev_probability_lane_white.png"), (right_bev * 255).astype(np.uint8))

    # No-feather union, for debugging only. Internally lane=white.
    max_union = np.maximum(np.maximum(front_bev, left_bev), right_bev)
    union_fp = np.maximum(np.maximum(front_fp, left_fp), right_fp)
    max_union_view = format_for_view(max_union, union_fp, args.output_lane_black, args.threshold, True, outside_gray)
    cv2.imwrite(os.path.join(args.out_dir, "max_union_no_feather.png"), max_union_view)

    # Color overlay: front=red, left=green, right=blue. Useful to see alignment/overlap.
    color_overlay = make_color_lane_overlay(front_bev, left_bev, right_bev, threshold=args.threshold)
    cv2.imwrite(os.path.join(args.out_dir, "color_lane_overlay.png"), color_overlay)

    contact = make_contact_sheet(front_view, left_view, right_view, front_fp, left_fp, right_fp)
    cv2.imwrite(os.path.join(args.out_dir, "contact_sheet.png"), contact)

    print(f"[SAVED] {os.path.join(args.out_dir, 'front_seg_bev.png')}")
    print(f"[SAVED] {os.path.join(args.out_dir, 'left_seg_bev.png')}")
    print(f"[SAVED] {os.path.join(args.out_dir, 'right_seg_bev.png')}")
    print(f"[SAVED] {os.path.join(args.out_dir, 'contact_sheet.png')}")
    print(f"[SAVED] {os.path.join(args.out_dir, 'color_lane_overlay.png')}")
    print(f"[SAVED] {os.path.join(args.out_dir, 'max_union_no_feather.png')}")


if __name__ == "__main__":
    main()
