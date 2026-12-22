# Geometry-aware Gaussian completion

This module implements the coverage path in VAD-GS. The configuration selects one training path. Other configurations keep the existing Fisher or heuristic path. The coverage path supports one or more synchronized Waymo cameras, including different heights, for the static background and rigid tracks. Input frames, cameras, split and paths come from the YAML. The implementation does not remove objects or require target annotations.

## Inputs and build

Use the upstream Linux CUDA environment and install the dependencies in the repository README, including simple-knn and the upstream renderer used at evaluation. Use a compatible PyTorch with scatter_reduce_, OpenCV, Pillow, NumPy, PyYAML, the SAM 2.1 package and VGGT-Ω. The CUDA code retains the original licensing restrictions, including [the rasterizer license](cuda/riskdraw/LICENSE.md). Model weights and datasets are external.

Start in the repository root. Edit [waymo.yaml](waymo.yaml) to set source_path to an existing converted Waymo directory, a distinct exp_name, selected_frames (inclusive), cameras (one or more distinct indices), split_test and max_image_width. The example span is editable. Keep resolution_scales at [1]. The default split holds out local frame indices 5, 10, 15 and so on. Use a separate output directory and prediction filename when changing the scene, camera list or split. Choose a window that fits memory. Fisher selection compares all training views and the PM maps are resident for one round.

The upstream reader expects images/{frame:06d}_{camera}.png, intrinsics, extrinsics, ego_pose, timestamps.json, track/track_info.txt, track/track_camera_vis.json, sky_mask, normal_img and pointcloud.npz. Use the upstream converted data layout, including zero-based camera indices, vehicle-frame points and aligned camera_projection rows. Supply depth_v2 when using the hard monocular depth loss. The example uses LiDAR initialization with COLMAP disabled.

```bash
bash completion/build.sh
python -m completion.test_cpu
python -m completion.prepare --config completion/waymo.yaml --sam-checkpoint /path/to/sam2.1_hiera_large.pt
```

Rebuild after changing the PatchMatch binding. The build produces two local extensions. Keep them local. Training selects them before importing the renderer. Preprocessing reads trusted NumPy point dictionaries, takes the nearest positive camera Z per native pixel, and generates offline SAM 2.1 region labels and actor masks. Moving tracks use projected box prompts and track IDs 0–254. Mask value 255 is background. Use sam_id_map: [] for generated masks. The PM mask encoding supports up to 253 automatic regions. For existing assets, use --only lidar or --only masks as needed. Existing files are kept unless --overwrite is passed. For a fresh set use a clean input copy or explicitly replace all derived files together. No segmentation model runs during training.

Set vggt_root and checkpoint in [omega.yaml](omega.yaml) to the local VGGT-Ω checkout and weights. Generate one training-only cache per split.

```bash
python script/generate_vggt_visibility.py --config completion/omega.yaml --train-config completion/waymo.yaml
python train.py --config completion/waymo.yaml
python render.py --config completion/waymo.yaml mode evaluate
python metrics.py --config completion/waymo.yaml mode evaluate
```

The upstream evaluation path uses the original positive native LiDAR rays and the configured opacity threshold, with per-view aggregation. See [geometry_metrics.py](../lib/utils/geometry_metrics.py). No custom masked metric or result files are bundled.

## Camera selection

Set `data.cameras` in the training YAML to `[0]` for front, `[0, 1, 2]` for the three forward cameras or `[0, 1, 2, 3, 4]` to include both side cameras. Use a complete set of images and calibration for each selected timestamp. For each new camera set, run the preprocessing and prediction commands above. Keep all cameras from a given timestamp on the same side of the train/test split. A held-out image is never eligible as a support. Start a new run after changing the camera set.

* One native LiDAR return can have two camera projections. The initial cloud stores one point with both observations. Each camera has its own native depth map. Preprocessing generates SAM masks per image and uses shared actor IDs. Background segment IDs are local to an image.
* The Fisher candidate pool includes all training views. A different camera can help when its field of view overlaps and its observations have depth sensitivity. Support from another camera is optional. Rigid tracks use object-space geometry and their own support selector.
* A stack contains the number of training timestamps multiplied by the number of cameras. At a fixed step budget, each view receives fewer training updates as cameras are added. The Fisher pair search grows faster than the number of views. Start with a short time window to check GPU memory.
* The `training_views` record in `coverage.jsonl` maps view IDs in the `fisher` and `rigid` records to image names on multi-camera runs. Find the camera index after the underscore. A selected source is a candidate for per-pixel verification.

## From one training stack to the next

1. [train.py](../train.py) reads optim.completion_view_selection. With coverage, each scheduled pass consumes the preceding full stack of normalized render depth, opacity and normals. Reference colors come from the input camera when packing selected pixels. The upstream schedule uses progress fractions 0.05, 0.15, 0.30 and 0.45 with clearance around opacity resets. Validation views never enter the stack. No number of training images is hard-coded.
2. [pipeline.py](pipeline.py) routes training cameras. [score.py](score.py) scores escape and relative depth discrepancy. A measured laser return has priority, followed by remembered verified depth. Else the background uses scaled Ω with voxel fallback and rigid tracks use ray–box entry. A peak above one per 32×32 tile informs view selection.
3. [fisher.py](fisher.py) ranks paired support for the prior and cached-depth hypotheses. [support.py](support.py) uses projected depth sensitivity for tracked objects in [rigid.py](rigid.py). [match.py](match.py) initializes one full valid-region table per active reference. The [7×7 PM kernel](cuda/edge/Propagation_cuda.cu) respects reference labels. A tile peak does not limit the final write locations.
4. Two or more agreeing supports and at least half of comparable votes are required. The round trip must be below two pixels and 1% relative depth. [supply.py](supply.py) reconciles old and new evidence. [gate.py](gate.py) packs compatible queries per camera and measures missing support on the unedited scene. For target z, layer depths z_i and alpha-compositing weights w_i, G = 1 − Σw_i + Σw_i max(0, 1 − z/z_i). Only G > 0.01 is eligible. An opaque wrong foreground can hide a missing layer from this test.
5. [coverage.py](coverage.py) pools excess demand per 10 cm cell, retains the observation nearest the weighted centroid and covers adjacent same-label, same-depth requests. Isolated single-view background cells are filtered. [write.py](write.py) plans all updates before [initialize.py](initialize.py) appends normal-oriented Gaussians. [state.py](state.py) stores eligible and carried measurements by view, track and full-image pixel.
6. The original optimizer, pruning, opacity resets and configured training losses continue. The supplied YAML uses RGB L1, SSIM, native LiDAR and object accumulation regularization. G is a selection criterion with no extra training loss. The model directory contains coverage.jsonl and upstream point_cloud and trained_model outputs. For intermediate resume, set matching intermediate save_iterations and checkpoint_iterations. Intermediate checkpoints include completion history and the partial render cache and can be large. The last checkpoint is for evaluation.

## Validation scope

The CPU suite checks synthetic geometry, support selection, temporal memory, initialization, isolation and cache state. It does not compile CUDA, run SAM or VGGT, or establish reconstruction quality. This packaged layout requires a GPU integration run before claiming end-to-end reproducibility.
