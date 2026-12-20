"""Metric gauge calibration from one DGGT source image and training LiDAR."""
from pathlib import Path

import numpy as np

from lib.utils.geometry_metrics import load_lidar_depth


def source_lidar_alignment(depths, pred_c2w, sources, lidar_root, min_pairs=16):
    """Fit one positive depth scale, then anchor to that same source camera.

    Pair depths by source-image pixels, not by the model's estimated intrinsics.
    LiDAR is read only from the training data root; source manifest depth paths
    can refer to complete evaluation GT and must not be used for calibration.
    """
    depths = np.asarray(depths, dtype=np.float64)
    if depths.ndim == 4 and depths.shape[-1] == 1:
        depths = depths[..., 0]
    pred_c2w = np.asarray(pred_c2w, dtype=np.float64)
    if depths.ndim != 3 or len(depths) != len(sources):
        raise ValueError('Expected one HxW prediction per source')
    if pred_c2w.shape != (len(sources), 4, 4):
        raise ValueError('Expected one 4x4 c2w per source')
    if any(v['split'] != 'train' for v in sources):
        raise ValueError('LiDAR calibration accepts training sources only')
    height, width = depths.shape[1:]
    failures = []
    for index, source in enumerate(sources):
        path = Path(lidar_root) / (source['image_name'] + '.npy')
        if not path.is_file():
            failures.append(source['image_name'] + ': missing training LiDAR')
            continue
        gt = load_lidar_depth(path)
        native_width, native_height = source['native_size_wh']
        if gt.shape != (native_height, native_width):
            raise ValueError('Training LiDAR shape differs from source image: ' + str(path))
        ys, xs = np.nonzero(np.isfinite(gt) & (gt > 0))
        # PIL resize uses pixel centers. Current driving inputs do not require
        # the portrait center crop in the official preprocessing function.
        u = np.rint((xs + .5) * width / native_width - .5).astype(np.int64).clip(0, width - 1)
        v = np.rint((ys + .5) * height / native_height - .5).astype(np.int64).clip(0, height - 1)
        prediction, truth = depths[index, v, u], gt[ys, xs]
        valid = np.isfinite(prediction) & (prediction > 0)
        prediction, truth = prediction[valid], truth[valid]
        if len(prediction) < min_pairs:
            failures.append(source['image_name'] + ': insufficient valid depth pairs')
            continue
        denominator = np.dot(prediction, prediction)
        scale = np.dot(prediction, truth) / denominator
        if not np.isfinite(scale) or scale <= 0:
            raise RuntimeError('Training source LiDAR produced an invalid positive depth scale')
        gt_pose = np.asarray(source['c2w'], dtype=np.float64)
        pred_pose = pred_c2w[index]
        rotation = gt_pose[:3, :3] @ pred_pose[:3, :3].T
        translation = gt_pose[:3, 3] - scale * rotation @ pred_pose[:3, 3]
        gt_centers = np.asarray([v['c2w'] for v in sources], dtype=np.float64)[:, :3, 3]
        aligned_centers = scale * (pred_c2w[:, :3, 3] @ rotation.T) + translation
        residuals = np.linalg.norm(aligned_centers - gt_centers, axis=1).tolist()
        detail = dict(
            alignment='single_train_source_lidar_scale_and_camera_anchor',
            source=source['image_name'], source_index=index, source_split='train',
            training_lidar_path=str(path), valid_depth_pairs=len(prediction),
            metric_scale=float(scale), depth_shift_m=0.0,
            source_depth_fit_rmse_m=float(np.sqrt(np.mean((scale * prediction - truth) ** 2))),
            source_camera_residual_m=residuals, target_lidar_used_for_alignment=False,
        )
        return rotation, float(scale), translation, detail
    raise RuntimeError('No training source can calibrate metric scale: ' + '; '.join(failures))
