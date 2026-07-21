# Multi-Camera Bird's-Eye-View via CNN Homography Estimation &amp; Segmentation Fusion

> **CNN-Based BEV Generation for the Front Camera → Feature Matching for Left/Right Extrinsic Refinement → Segmentation Warping → Pixel-Wise Max Fusion into a Unified Surround-View BEV Map**

---

## 📋 Project Summary

This repository implements a **deep learning + classical computer vision** pipeline for generating a unified Bird's-Eye-View (BEV) from a surround-view camera system (Front, Left, Right). Unlike traditional calibration-based approaches that require physical calibration targets at deployment time, this method:

1. Uses a **trained CNN** (Inception-V4) to predict the front-camera-to-ground homography from a single image.
2. Refines left/right camera extrinsics via **manual feature matching** on ChArUco patterns placed in the overlapping FOV regions between cameras.
3. Warps **segmentation masks** into BEV and fuses them using **pixel-wise maximum union** for robust lane detection.

### Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        BEV CNN PIPELINE                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐                                                   │
│  │ FRONT CAMERA  │──── Inception-V4 CNN ────▶ Front-to-BEV H       │
│  │   (Image)     │    (vanishing points)      matrix                │
│  └──────────────┘                            │                      │
│                                               ▼                      │
│  ┌──────────────┐                     ┌──────────────┐              │
│  │ LEFT CAMERA   │── Feature Match ──▶│ Left-to-Front│              │
│  │  + ChArUco    │  (manual, on       │ Homography   │              │
│  └──────────────┘  overlapping FOV)   └──────┬───────┘              │
│                                              │                      │
│  ┌──────────────┐                     ┌──────┴───────┐              │
│  │ RIGHT CAMERA  │── Feature Match ──▶│Right-to-Front│              │
│  │  + ChArUco    │  (manual, on       │ Homography   │              │
│  └──────────────┘  overlapping FOV)   └──────┬───────┘              │
│                                              │                      │
│            ┌─────────────────────────────────┘                      │
│            ▼                                                        │
│   Compose: Left-to-Front × Front-to-BEV  = Left-to-BEV             │
│   Compose: Right-to-Front × Front-to-BEV = Right-to-BEV            │
│            │                                                        │
│            ▼                                                        │
│   ┌─────────────────────────────────────────────────┐               │
│   │  SEGMENTATION WARPING &amp; FUSION                  │               │
│   │  • Warp segmented images (F/L/R) to BEV         │               │
│   │  • Pixel-wise MAX fusion (no feathering)         │               │
│   │  • → Unified BEV lane map                       │               │
│   └─────────────────────────────────────────────────┘               │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Pipeline Breakdown

### Step 1: BEV &amp; Homography via CNN Inference

**Script:** `infer_single_image_homography.py` (inside `birds-eye-view-master/`)

The front camera's homography to the ground plane is estimated using a **CNN model** (Inception-V4) trained on the CARLA-VP dataset. The model predicts **three orthogonal vanishing points** from a single image, from which the homography matrix *H_front→BEV* is derived geometrically.

This approach is based on:

> **Abbas, S.A. &amp; Zisserman, A. (2019). "A Geometric Approach to Obtain a Bird's Eye View From an Image."** IEEE/CVF ICCV Workshop.  
> Original repository: [SAmmarAbbas/birds-eye-view](https://github.com/SAmmarAbbas/birds-eye-view)

The CNN output directly provides:
- The **front-to-BEV homography matrix**
- Camera intrinsic and extrinsic parameters (tilt, roll)

**Input:**

<p align="center">
  <img src="images/front_board.png" alt="Front Camera View with ChArUco Board" width="600"/>
  <br>
  <em>Front camera perspective view with ChArUco calibration pattern</em>
</p>

**Output (Front BEV):**

<p align="center">
  <img src="images/front_board_bev.png" alt="Front Camera BEV" width="600"/>
  <br>
  <em>Front camera BEV generated via CNN-predicted homography</em>
</p>

---

### Step 2: Extrinsic Refinement via Feature Matching on Shared Vision Patterns

**Script:** `bev_manual_homography_calibration3.py`

ChArUco boards are placed in the **overlapping field-of-view regions** between the front-left and front-right cameras. Manual feature matching is performed on these ground-plane patterns to obtain accurate inter-camera homographies.

> **Why manual matching?** Standard automatic feature matchers (ORB, SIFT) are designed for richly textured 3D scenes. On a **flat ground plane** with repetitive ChArUco patterns, these matchers produce excessive false correspondences. Manual matching on known board corners provides **ground-truth-quality correspondences** for homography estimation.

The computation chain:

| From | To | Method |
|------|----|--------|
| Left → Front | H_left→front | Manual feature matching on shared ChArUco |
| Right → Front | H_right→front | Manual feature matching on shared ChArUco |
| Left → BEV | H_left→BEV = H_front→BEV × H_left→front | Matrix composition |
| Right → BEV | H_right→BEV = H_front→BEV × H_right→front | Matrix composition |

**Raw BEV Stitch (before segmentation):**

<p align="center">
  <img src="images/raw_bev_stitch_preview2.png" alt="Raw BEV Stitch" width="700"/>
  <br>
  <em>Raw BEV stitch: Front, Left, and Right cameras warped to the ground plane using computed homographies</em>
</p>

---

### Step 3: Segmentation Mapping &amp; BEV Fusion

**Script:** `warp_segmentations_to_bev.py`

Instead of warping raw RGB images, the pipeline warps **segmentation masks** (where lane markings are labeled) into BEV. Since all three cameras share **identical resolutions**, the same homography matrices apply directly to the segmentation outputs.

#### Fusion Strategy: Pixel-Wise Maximum Union

The three warped segmentation BEVs are merged using a **pixel-wise `max` operation** rather than feathering or probability-based blending.

**Why `max` fusion?**

- **Safety-first lane detection:** If *any single camera* detects a lane line at a given BEV pixel, that pixel is preserved in the final map. This guarantees no lane information is lost due to averaging or blending artifacts.
- **No ghost lanes:** Feathering/blending can create faint phantom lane markings at overlap boundaries. Max fusion eliminates this issue entirely.
- **Deterministic output:** The output is binary-preserving — a lane is either detected or not, with no ambiguous intermediate values.

**Individual Segmentation BEVs:**

<table>
  <tr>
    <td align="center">
      <img src="images/front_seg_bev.png" alt="Front Segmentation BEV" width="300"/>
      <br><em>Front camera segmentation → BEV</em>
    </td>
    <td align="center">
      <img src="images/left_seg_bev.png" alt="Left Segmentation BEV" width="300"/>
      <br><em>Left camera segmentation → BEV</em>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="images/right_seg_bev.png" alt="Right Segmentation BEV" width="300"/>
      <br><em>Right camera segmentation → BEV</em>
    </td>
  </tr>
</table>

**Final Merged BEV (Pixel-Wise Max Fusion):**

<p align="center">
  <img src="images/max_union_no_feather.png" alt="Final Merged BEV" width="700"/>
  <br>
  <em>Final unified BEV map — pixel-wise max fusion of Front + Left + Right segmentation BEVs (no feathering)</em>
</p>

---

## 🛠 Installation &amp; Dependencies

### Prerequisites

- Python 3.6+ (tested with 3.6.8)
- TensorFlow 1.8 – 1.13.1 (install separately based on your CUDA version)
- OpenCV (with ArUco contrib modules)
- NumPy, Matplotlib

### Setup

```bash
# Clone the repository
git clone https://github.com/heba266/bev_cnn.git
cd bev_cnn

# Install Python dependencies
pip install -r requirements.txt

# Note: Install TensorFlow separately based on your CUDA/GPU setup
```

The CNN model checkpoints (Inception-V4) are tracked via **Git LFS**. After cloning:

```bash
git lfs pull
```

---

## 🚀 Usage

### 1. Generate Front Camera BEV (CNN Inference)

```bash
cd birds-eye-view-master

python scripts/predict_7kcarla_horizon_vpz_homography.py \
  --img_path /path/to/front_camera_image.png \
  --model_name inception-v4
```

This outputs:
- The estimated homography matrix (H_front→BEV)
- The front camera BEV image

### 2. Compute Left/Right-to-BEV Homographies

```bash
python bev_manual_homography_calibration3.py \
  --front_bev_homography output/front_homography.json \
  --left_image /path/to/left_camera.png \
  --right_image /path/to/right_camera.png \
  --charuco_pattern config/charuco_config.yaml
```

This performs manual feature matching on ChArUco patterns in overlapping FOV regions and computes:
- H_left→BEV (composed from H_left→front × H_front→BEV)
- H_right→BEV (composed from H_right→front × H_front→BEV)

### 3. Warp Segmentations &amp; Fuse

```bash
python warp_segmentations_to_bev.py \
  --front_seg /path/to/front_segmentation.png \
  --left_seg /path/to/left_segmentation.png \
  --right_seg /path/to/right_segmentation.png \
  --homographies output/homographies.json \
  --fusion_method max \
  --output output/merged_bev.png
```

---

## 📊 Results Summary

| Stage | Description | Image |
|-------|-------------|-------|
| Front Camera Input | Raw perspective view with ChArUco | `images/front_board.png` |
| Front BEV (CNN) | CNN-predicted homography applied | `images/front_board_bev.png` |
| Raw BEV Stitch | All cameras warped to ground plane | `images/raw_bev_stitch_preview2.png` |
| Front Seg BEV | Front segmentation → BEV | `images/front_seg_bev.png` |
| Left Seg BEV | Left segmentation → BEV | `images/left_seg_bev.png` |
| Right Seg BEV | Right segmentation → BEV | `images/right_seg_bev.png` |
| **Merged BEV** | **Pixel-wise max fusion** | `images/max_union_no_feather.png` |

---

## 🔗 Related Repositories

| Repository | Description |
|------------|-------------|
| [bev_charuco](https://github.com/heba266/bev_charuco) | Calibration-based BEV approach (deprecated in favor of this CNN pipeline) |
| [SAmmarAbbas/birds-eye-view](https://github.com/SAmmarAbbas/birds-eye-view) | Original CNN model &amp; training code (cloned as `birds-eye-view-master/`) |
| [behavior_tree](https://github.com/heba266/behavior_tree) | BehaviorTree.CPP-based mission control for autonomous navigation |
| [costmap_custom_plugin](https://github.com/heba266/costmap_custom_plugin) | Custom ROS costmap plugins for obstacle layer integration |

---

## 📚 References

1. Abbas, S.A. &amp; Zisserman, A. (2019). *A Geometric Approach to Obtain a Bird's Eye View From an Image*. IEEE/CVF ICCV Workshop, pp. 4095-4104.
2. Su, Z., Zhu, X., &amp; Lu, Y. (2023). *Calibration Method for Fisheye Camera Based on Multi-checkerboard Detection*. Automation and Machine Learning, 4(1).
3. Kannala, J. &amp; Brandt, S.S. (2006). *A Generic Camera Model and Calibration Method*. IEEE TPAMI, 28(8).

---

## 👤 Author

**Heba El-Afifi** — Computer &amp; Communication Engineering, Alexandria University  
📧 iheba3930@gmail.com | 🐙 [github.com/heba266](https://github.com/heba266)

---

## 📄 License

This project builds upon [SAmmarAbbas/birds-eye-view](https://github.com/SAmmarAbbas/birds-eye-view) (Apache-2.0). Additional code is released under the same license.
