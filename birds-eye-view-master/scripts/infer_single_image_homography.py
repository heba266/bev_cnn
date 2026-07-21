from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import os
import sys
import types

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")


def _patch_legacy_tf_layers():
    try:
        import tf_keras
        try:
            from tf_keras.src.legacy_tf_layers import normalization
        except ImportError:
            from keras.src.legacy_tf_layers import normalization
        try:
            from tf_keras.src.legacy_tf_layers import base
            from tf_keras.src.legacy_tf_layers import convolutional
            from tf_keras.src.legacy_tf_layers import core
            from tf_keras.src.legacy_tf_layers import pooling
        except ImportError:
            base = convolutional = core = pooling = None

        legacy_pkg = sys.modules.get("tf_keras.legacy_tf_layers")
        if legacy_pkg is None:
            legacy_pkg = types.ModuleType("tf_keras.legacy_tf_layers")
            legacy_pkg.__path__ = []
        legacy_pkg.normalization = normalization
        legacy_pkg.BatchNormalization = normalization.BatchNormalization
        for name, module in (
            ("base", base),
            ("convolutional", convolutional),
            ("core", core),
            ("pooling", pooling),
        ):
            if module is not None:
                setattr(legacy_pkg, name, module)
                sys.modules["tf_keras.legacy_tf_layers." + name] = module

        sys.modules["tf_keras.legacy_tf_layers"] = legacy_pkg
        sys.modules["tf_keras.legacy_tf_layers.normalization"] = normalization
        tf_keras.legacy_tf_layers = legacy_pkg
    except ImportError:
        pass

_patch_legacy_tf_layers()


from math import atan
from math import degrees
from math import pi
from math import radians



import cv2
import numpy as np
import tensorflow.compat.v1 as tf
import tf_slim as slim

tf.disable_v2_behavior()
sys.modules["tensorflow"] = tf

if not hasattr(tf, "contrib"):
    tf.contrib = types.SimpleNamespace()
tf.contrib.slim = slim

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nets import inception_v4
from utils.transformations import rotation_matrix


NET_WIDTH = 299
NET_HEIGHT = 299
NUM_BINS = 500
NO_PARAMS_MODEL = 4
CONSIDER_TOP = 53
CNN_PARAMS_PATH = os.path.join(
    REPO_ROOT, "data", "cnn_parameters", "carlavp-299x299_label_to_horvpz_fov_pitch.npz"
)


def softmax_rows(values):
    max_val = np.max(values, axis=1, keepdims=True)
    exp_values = np.exp(values - max_val)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def get_vp_from_sphere_coordinate_xy(sphere_point, sphere_centre, sphere_radius):
    z_coords = sphere_radius - np.sqrt(
        sphere_radius ** 2 - np.sum(sphere_point ** 2, axis=1, keepdims=True)
    )
    sphere_point_3d = np.hstack((sphere_point, z_coords))
    y_coords = (
        (-sphere_radius / (sphere_point_3d[:, 2] - sphere_radius)) * sphere_point_3d[:, 1]
    ) + sphere_centre[1]
    x_coords = (
        (-sphere_radius / (sphere_point_3d[:, 2] - sphere_radius)) * sphere_point_3d[:, 0]
    ) + sphere_centre[0]
    return x_coords, y_coords


def get_vp_from_sphere_coordinate_xz(sphere_point, sphere_centre, sphere_radius):
    y_coords = np.sqrt(sphere_radius ** 2 - np.sum(sphere_point ** 2, axis=1, keepdims=True))
    sphere_point_3d = np.hstack(
        (sphere_point[:, 0], y_coords.squeeze(), sphere_point[:, 1])
    ).reshape(1, -1)
    y_coords = ((-sphere_radius / sphere_point_3d[:, 2]) * sphere_point_3d[:, 1]) + sphere_centre[1]
    x_coords = ((-sphere_radius / sphere_point_3d[:, 2]) * sphere_point_3d[:, 0]) + sphere_centre[0]
    return x_coords, y_coords


def get_line_given_sphere_point_on_sphere_normal_to_plane(sphere_centre, point):
    point = sphere_centre + point
    normal_to_plane = point - sphere_centre
    plane_eq = np.hstack((normal_to_plane, -np.dot(normal_to_plane, sphere_centre)))
    plane_eq /= plane_eq[2]
    pred_hor = np.hstack((plane_eq[:2], plane_eq[3]))
    pred_hor /= pred_hor[2]
    return pred_hor


def get_horvpz_from_projected_4indices(output_label, all_bins, all_sphere_centres, all_sphere_radii):
    req_coords = np.zeros(4)
    input_points = np.zeros((2, 2))

    for label_no in range(4):
        ind = output_label[label_no]
        half_of_bin_size = (all_bins[label_no, 1] - all_bins[label_no, 0]) / 2
        req_coords[label_no] = all_bins[label_no, ind] + half_of_bin_size

    y_coord = -np.sqrt(all_sphere_radii[0] ** 2 - (req_coords[0] ** 2 + req_coords[1] ** 2))
    input_points[0, :] = get_line_given_sphere_point_on_sphere_normal_to_plane(
        all_sphere_centres[0, :], [req_coords[0], y_coord, req_coords[1]]
    )[:2]

    vpzx_xy_coords = np.array([req_coords[2], 0]).reshape(1, -1)
    input_points[1, 0] = get_vp_from_sphere_coordinate_xy(
        vpzx_xy_coords,
        sphere_centre=all_sphere_centres[2, :],
        sphere_radius=all_sphere_radii[2],
    )[0][0]

    vpzy_xz_coords = np.array([0, req_coords[3]]).reshape(1, -1)
    input_points[1, 1] = get_vp_from_sphere_coordinate_xz(
        vpzy_xz_coords,
        sphere_centre=all_sphere_centres[3, :],
        sphere_radius=all_sphere_radii[3],
    )[1][0]

    return input_points


def get_intrinsic_extrinsic_params_from_horizon_vpz(img_dims, horizon_vpz, net_dims):
    re_width, re_height = img_dims
    net_width, net_height = net_dims
    image_centre = np.array([re_width / 2, re_height / 2, 0])

    scaled_vpz = np.zeros_like(horizon_vpz[1, :])
    scaled_vpz[0] = horizon_vpz[1, 0] * re_width / net_width
    scaled_vpz[1] = horizon_vpz[1, 1] * re_height / net_height

    horizon_vectorform = np.hstack((horizon_vpz[0, :2], 1))
    horizon_vectorform[0] = horizon_vectorform[0] / (re_width / net_width)
    horizon_vectorform[1] = horizon_vectorform[1] / (re_height / net_height)
    horizon_vectorform = horizon_vectorform / horizon_vectorform[2]

    horizon_translate_coordz = horizon_vectorform[2] + (
        horizon_vectorform[0] * (re_width / 2) + horizon_vectorform[1] * (re_height / 2)
    )
    horizon_vectorform_center = horizon_vectorform / horizon_translate_coordz

    roll_from_horizon = degrees(atan(-horizon_vectorform_center[0] / horizon_vectorform_center[1]))
    fx = np.sqrt(np.abs((scaled_vpz[0] - image_centre[0]) / horizon_vectorform_center[0]))
    fy = np.sqrt(np.abs((scaled_vpz[1] - image_centre[1]) / horizon_vectorform_center[1]))

    norm_vpz = np.sqrt(
        (scaled_vpz[0] - image_centre[0]) ** 2 + (scaled_vpz[1] - image_centre[1]) ** 2
    )
    tilt = radians(90 - degrees(atan(norm_vpz / fy)))
    return fx, fy, roll_from_horizon, tilt


def calculate_range_output_without_translation(height, width, homography):
    range_u = np.array([np.inf, -np.inf])
    range_v = np.array([np.inf, -np.inf])

    out_upperpixel = None
    out_lowerpixel = None
    for i, j in ((0, 0), (height - 1, 0), (0, width - 1), (height - 1, width - 1)):
        u, v, w = np.dot(homography, [j, i, 1])
        u = u / w
        v = v / w
        if i == 0 and j == 0:
            out_upperpixel = v
        elif i == height - 1 and j == 0:
            out_lowerpixel = v
        range_u[0] = min(u, range_u[0])
        range_v[0] = min(v, range_v[0])
        range_u[1] = max(u, range_u[1])
        range_v[1] = max(v, range_v[1])

    range_u = np.array(range_u, dtype=int)
    range_v = np.array(range_v, dtype=int)

    if out_upperpixel > out_lowerpixel:
        max_height = height * 3
        upper_range = out_lowerpixel
        best_lower = upper_range
        x_best_lower = np.inf
        x_best_upper = -np.inf

        for steps_h in range(2, height):
            temp = np.dot(
                homography,
                np.vstack(
                    (
                        np.arange(0, width),
                        np.ones((1, width)) * (height - steps_h),
                        np.ones((1, width)),
                    )
                ),
            )
            temp = temp / temp[2, :]
            lower_range = temp.min(axis=1)[1]
            x_lower_range = temp.min(axis=1)[0]
            x_upper_range = temp.max(axis=1)[0]
            if x_lower_range < x_best_lower:
                x_best_lower = x_lower_range
            if x_upper_range > x_best_upper:
                x_best_upper = x_upper_range

            if (upper_range - lower_range) > max_height:
                lower_range = upper_range - max_height
                break
            if lower_range > upper_range:
                lower_range = best_lower
                break
            if lower_range < best_lower:
                best_lower = lower_range

        range_v = np.array([lower_range, upper_range], dtype=int)
        range_u = np.array([x_best_lower, x_best_upper], dtype=int)

    return range_u, range_v


def get_overhead_hmatrix_from_4cameraparams(fx, fy, tilt, roll, img_dims):
    width, height = img_dims
    xaxis, zaxis = [1, 0, 0], [0, 0, 1]
    k3x3 = np.array([[fx, 0, width / 2], [0, fy, height / 2], [0, 0, 1]])

    inv_k3x3 = np.linalg.inv(k3x3)
    r_overhead = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    r_slant = rotation_matrix((pi / 2) + tilt, xaxis)[:3, :3]
    r_roll = rotation_matrix(roll, zaxis)[:3, :3]
    middle_rotation = np.dot(r_overhead, np.dot(np.linalg.inv(r_slant), r_roll))

    homography = np.dot(k3x3, np.dot(middle_rotation, inv_k3x3))
    est_range_u, est_range_v = calculate_range_output_without_translation(height, width, homography)
    moveup_camera = np.array([[1, 0, -est_range_u[0]], [0, 1, -est_range_v[0]], [0, 0, 1]])
    return np.dot(moveup_camera, homography)


def get_scaled_homography(homography, target_height, estimated_xrange, estimated_yrange):
    current_height = estimated_yrange[1] - estimated_yrange[0]
    target_height = min(target_height, current_height)
    target_height = int(round(target_height))
    target_width_unscaled = int(np.round(estimated_xrange[1] - estimated_xrange[0]))
    target_height_unscaled = int(np.round(estimated_yrange[1] - estimated_yrange[0]))
    scale = target_height / float(target_height_unscaled)
    target_dim = (int(target_width_unscaled * scale), target_height)
    scaling_matrix = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]])
    return np.dot(scaling_matrix, homography), target_dim


def get_output_size_for_homography(homography, img_dims):
    width, height = img_dims
    range_u, range_v = calculate_range_output_without_translation(height, width, homography)
    output_width = int(np.round(range_u[1] - range_u[0]))
    output_height = int(np.round(range_v[1] - range_v[0]))
    return max(output_width, 1), max(output_height, 1)


def resolve_checkpoint(checkpoint):
    candidates = []
    if checkpoint:
        candidates.append(checkpoint)
    candidates.extend(
        [
            os.path.join(REPO_ROOT, "incp4", "model.ckpt-17721"),
            os.path.join(REPO_ROOT, "incp4-20260629T152933Z-3-001", "incp4", "model.ckpt-17721"),
            os.path.join(REPO_ROOT, "data", "saved_models", "incp4", "model.ckpt-17721"),
        ]
    )

    for candidate in candidates:
        if not candidate:
            continue
        candidate = os.path.abspath(candidate)
        if os.path.isdir(candidate):
            latest = tf.train.latest_checkpoint(candidate)
            if latest:
                return latest
        if os.path.exists(candidate + ".index"):
            return candidate

    raise FileNotFoundError(
        "Could not find Inception-v4 checkpoint. Pass --checkpoint /path/to/model.ckpt-17721."
    )


def preprocess_image(image_path):
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError("Could not read image: {}".format(image_path))
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    orig_height, orig_width = image_rgb.shape[:2]

    resized = cv2.resize(image_rgb, dsize=(NET_WIDTH, NET_HEIGHT), interpolation=cv2.INTER_CUBIC)
    resized = np.asarray(resized, dtype=np.float32) * (1.0 / 255.0)
    resized = (resized - 0.5) * 2.0
    return resized, (orig_width, orig_height)


def predict_bin_indices(logits):
    pred_indices = np.zeros(NO_PARAMS_MODEL, dtype=int)
    logits_by_param = logits.reshape(NO_PARAMS_MODEL, -1)

    for param_idx in range(NO_PARAMS_MODEL):
        predsoft = softmax_rows(logits_by_param[param_idx, :][np.newaxis]).squeeze()
        topindices = predsoft.argsort()[::-1][:CONSIDER_TOP]
        probsindices = predsoft[topindices] / np.sum(predsoft[topindices])
        pred_indices[param_idx] = abs(int(np.round(np.sum(probsindices * topindices))))

    return pred_indices


def predict_homography(image_path, checkpoint=None, scale_to_target_height=1080 * 2, return_output_size=False):
    checkpoint_path = resolve_checkpoint(checkpoint)
    cnn_params = np.load(CNN_PARAMS_PATH)
    image, img_dims = preprocess_image(image_path)

    with tf.Graph().as_default():
        input_tensor = tf.constant(image.reshape(1, NET_HEIGHT, NET_WIDTH, 3), dtype=tf.float32)
        with slim.arg_scope(inception_v4.inception_v4_arg_scope()):
            logits, _ = inception_v4.inception_v4(
                input_tensor, num_classes=NUM_BINS * NO_PARAMS_MODEL, is_training=False
            )

        saver = tf.train.Saver(var_list=slim.get_variables_to_restore())
        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            sess.run(tf.local_variables_initializer())
            saver.restore(sess, checkpoint_path)
            raw_logits = sess.run(logits)[0]

    pred_indices = predict_bin_indices(raw_logits)
    horizon_vpz = get_horvpz_from_projected_4indices(
        pred_indices,
        cnn_params["all_bins"],
        cnn_params["all_sphere_centres"],
        cnn_params["all_sphere_radii"],
    )
    fx, fy, roll_from_horizon, tilt = get_intrinsic_extrinsic_params_from_horizon_vpz(
        img_dims=img_dims, horizon_vpz=horizon_vpz, net_dims=(NET_WIDTH, NET_HEIGHT)
    )
    homography = get_overhead_hmatrix_from_4cameraparams(
        fx=fx, fy=fy, tilt=tilt, roll=-radians(roll_from_horizon), img_dims=img_dims
    )
    output_size = get_output_size_for_homography(homography, img_dims)

    if scale_to_target_height is not None:
        height, width = img_dims[1], img_dims[0]
        est_range_u, est_range_v = calculate_range_output_without_translation(height, width, homography)
        homography, output_size = get_scaled_homography(
            homography, scale_to_target_height, est_range_u, est_range_v
        )

    if return_output_size:
        return homography, output_size
    return homography


def default_output_path(image_path):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join(REPO_ROOT, "output", stem + "_bev.png")


def default_matrix_output_path(image_path):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join(REPO_ROOT, "output", stem + "_homography.txt")


def warp_image(image_path, homography, output_size, output_path):
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError("Could not read image: {}".format(image_path))

    warped = cv2.warpPerspective(
        image_bgr,
        homography,
        dsize=output_size,
        flags=cv2.INTER_CUBIC,
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if not cv2.imwrite(output_path, warped):
        raise IOError("Could not write warped image: {}".format(output_path))
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Infer a bird's-eye-view 3x3 homography from one image using the Inception-v4 checkpoint."
    )
    parser.add_argument("image_path", help="Path to a single input image.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint prefix or checkpoint directory. Defaults to ./incp4/model.ckpt-17721 if present.",
    )
    parser.add_argument(
        "--scale-to-target-height",
        type=float,
        default=1080 * 2,
        help="Apply the legacy output-height scaling to the returned homography. Default: 2160.",
    )
    parser.add_argument(
        "--unscaled",
        action="store_true",
        help="Print the raw translated overhead homography instead of the legacy scaled matrix.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path for the warped bird's-eye-view image. Default: output/<image>_bev.png.",
    )
    parser.add_argument(
        "--matrix-output",
        default=None,
        help="Path for saving the 3x3 homography text file. Default: output/<image>_homography.txt.",
    )
    parser.add_argument(
        "--no-warp",
        action="store_true",
        help="Only print/save the homography matrix; do not write a warped image.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    homography, output_size = predict_homography(
        args.image_path,
        checkpoint=args.checkpoint,
        scale_to_target_height=None if args.unscaled else args.scale_to_target_height,
        return_output_size=True,
    )
    print(repr(homography))

    matrix_output = args.matrix_output or default_matrix_output_path(args.image_path)
    os.makedirs(os.path.dirname(os.path.abspath(matrix_output)), exist_ok=True)
    np.savetxt(matrix_output, homography)
    print("Homography matrix saved to:", matrix_output)

    if not args.no_warp:
        output_path = args.output or default_output_path(args.image_path)
        warp_image(args.image_path, homography, output_size, output_path)
        print("Warped image saved to:", output_path)


if __name__ == "__main__":
    main()
