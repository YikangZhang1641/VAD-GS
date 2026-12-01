import numpy as np
from scipy.spatial import cKDTree


def load_lidar_depth(path):
    """Load native-resolution, nearest-return camera-Z without resizing GT."""
    data = np.load(path, allow_pickle=True).item()
    depth = np.zeros(data['mask'].shape, dtype=np.float64)
    depth[data['mask']] = data['value']
    return depth


def lidar_geometry_metrics(depth_sum, acc, render_K, gt_depth, gt_K,
                           thresholds=(0.1, 0.2, 0.5), min_acc=0.5):
    """Compare camera-space surfaces on all native GT LiDAR rays.

    CD is the sum of the two mean nearest-neighbor Euclidean distances (meters,
    not squared). Precision/recall/F1 and LiDAR coverage are fractions in [0, 1].
    Missing predictions remain in the GT set for the recall/CD direction.
    """
    depth_sum = np.asarray(depth_sum, dtype=np.float64)
    acc = np.asarray(acc, dtype=np.float64)
    if depth_sum.ndim == 3:
        depth_sum = depth_sum[..., 0]
    if acc.ndim == 3:
        acc = acc[..., 0]
    if depth_sum.ndim != 2 or depth_sum.shape != acc.shape:
        raise ValueError('Expected matching HxW (or HxWx1) rendered depth and acc')
    if not 0 < min_acc <= 1 or any(not np.isfinite(t) or t <= 0 for t in thresholds):
        raise ValueError('min_acc must be in (0, 1], and F1 thresholds must be positive')

    gt_y, gt_x = np.nonzero(np.isfinite(gt_depth) & (gt_depth > 0))
    result = {'CD(m)': None, 'Accuracy(m)': None, 'Completeness(m)': None,
              'LiDAR coverage': None, 'LiDAR GT points': int(len(gt_x)), 'LiDAR predicted points': 0}
    for threshold in thresholds:
        for name in ('Precision', 'Recall', 'F1'):
            result[f'{name}@{threshold:g}m'] = None
    if not len(gt_x):
        return result

    # Reuse every native GT hit, even when several hits map to one render pixel.
    # Resample prediction onto the native rays rather than downsampling sparse GT.
    gt_uv = np.column_stack((gt_x, gt_y, np.ones(len(gt_x))))
    rays = gt_uv @ np.linalg.inv(np.asarray(gt_K)).T
    projected = rays @ np.asarray(render_K).T
    uv = projected[:, :2] / projected[:, 2:3]
    height, width = depth_sum.shape
    # Intrinsic matrix products can map pixel 0 to a tiny negative roundoff.
    inside = (np.isfinite(uv).all(axis=1) & (uv[:, 0] >= -1e-6) & (uv[:, 0] < width)
              & (uv[:, 1] >= -1e-6) & (uv[:, 1] < height))
    u = np.rint(np.where(inside, uv[:, 0], 0)).astype(np.int64).clip(0, width - 1)
    v = np.rint(np.where(inside, uv[:, 1], 0)).astype(np.int64).clip(0, height - 1)
    sampled_depth, sampled_acc = depth_sum[v, u], acc[v, u]
    valid = (inside & np.isfinite(sampled_depth) & (sampled_depth > 0)
             & np.isfinite(sampled_acc) & (sampled_acc >= min_acc))
    result['LiDAR predicted points'] = int(valid.sum())
    result['LiDAR coverage'] = float(valid.mean())
    for threshold in thresholds:
        for name in ('Precision', 'Recall', 'F1'):
            result[f'{name}@{threshold:g}m'] = 0.0
    if not valid.any():
        # CD has no finite nearest neighbor; leave null instead of dropping GT
        # or fabricating a zero distance. Coverage and all F1 scores remain zero.
        return result

    gt_points = rays * gt_depth[gt_y, gt_x, None]
    pred_points = rays[valid] * (sampled_depth[valid] / sampled_acc[valid])[:, None]
    accuracy = cKDTree(gt_points).query(pred_points, k=1)[0]
    completeness = cKDTree(pred_points).query(gt_points, k=1)[0]
    result['Accuracy(m)'] = float(accuracy.mean())
    result['Completeness(m)'] = float(completeness.mean())
    result['CD(m)'] = result['Accuracy(m)'] + result['Completeness(m)']
    for threshold in thresholds:
        precision = float((accuracy < threshold).mean())
        recall = float((completeness < threshold).mean())
        result[f'Precision@{threshold:g}m'] = precision
        result[f'Recall@{threshold:g}m'] = recall
        result[f'F1@{threshold:g}m'] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return result
