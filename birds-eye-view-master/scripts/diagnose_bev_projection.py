#!/usr/bin/env python3
"""
Diagnose where segmented lane pixels project under saved BEV homographies.

This tells you whether lane pixels are actually inside the BEV canvas or are being
warped outside it. This is useful when the raw stitch looks good but the warped
segmentation BEV looks empty/white.

Example for black-lane masks:
  python diagnose_bev_projection.py \
    --calib homographies_bev2.json \
    --front-seg front_final_segmented.jpeg \
    --left-seg left_final_segmented.jpeg \
    --right-seg right_final_segmented.jpeg \
    --input-lane-black
"""

import argparse
import json
import cv2
import numpy as np


def read_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def load_calib(path):
    with open(path, "r", encoding="utf-8") as f:
        c = json.load(f)
    return c


def lane_mask_from_img(gray, input_lane_black=True, threshold=128):
    if input_lane_black:
        return gray < threshold
    return gray > threshold


def analyze_one(name, gray, H, bev_wh, input_lane_black=True, threshold=128):
    lane = lane_mask_from_img(gray, input_lane_black, threshold)
    ys, xs = np.where(lane)
    print("\n" + "=" * 70)
    print(f"{name.upper()}")
    print(f"image size: {(gray.shape[1], gray.shape[0])}")
    print(f"lane pixels in source: {len(xs)}")
    if len(xs) == 0:
        print("No lane pixels found with this polarity/threshold.")
        return

    print(f"source lane bbox: x=[{xs.min()}, {xs.max()}], y=[{ys.min()}, {ys.max()}]")

    pts = np.stack([xs, ys], axis=1).astype(np.float32).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    W, Hh = bev_wh
    inside = (
        (warped[:, 0] >= 0) & (warped[:, 0] < W) &
        (warped[:, 1] >= 0) & (warped[:, 1] < Hh)
    )

    print(
        f"warped lane bbox, all pixels: "
        f"x=[{warped[:,0].min():.2f}, {warped[:,0].max():.2f}], "
        f"y=[{warped[:,1].min():.2f}, {warped[:,1].max():.2f}]"
    )
    print(f"inside BEV canvas: {int(inside.sum())}/{len(inside)} pixels = {100.0*inside.mean():.2f}%")
    if inside.any():
        wi = warped[inside]
        print(
            f"inside warped bbox: "
            f"x=[{wi[:,0].min():.2f}, {wi[:,0].max():.2f}], "
            f"y=[{wi[:,1].min():.2f}, {wi[:,1].max():.2f}]"
        )
    else:
        print("RESULT: all detected lane pixels are outside the current BEV canvas.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--front-seg", required=True)
    ap.add_argument("--left-seg", required=True)
    ap.add_argument("--right-seg", required=True)
    ap.add_argument("--input-lane-black", action="store_true", help="Use if lanes are black/0 and background is white/255")
    ap.add_argument("--threshold", type=int, default=128)
    args = ap.parse_args()

    c = load_calib(args.calib)
    bev_wh = tuple(c["image_sizes_wh"]["bev_canvas"])
    print(f"BEV canvas size: {bev_wh}")
    print(f"Input lane polarity: {'black' if args.input_lane_black else 'white'}")

    cams = [
        ("front", args.front_seg, "H_front_to_bev"),
        ("left", args.left_seg, "H_left_to_bev"),
        ("right", args.right_seg, "H_right_to_bev"),
    ]
    for name, path, key in cams:
        gray = read_gray(path)
        H = np.array(c[key], dtype=np.float64)
        analyze_one(name, gray, H, bev_wh, args.input_lane_black, args.threshold)


if __name__ == "__main__":
    main()
