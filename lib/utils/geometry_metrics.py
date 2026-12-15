import numpy as np
from scipy.spatial import cKDTree


DEPTH_EVALUATION_PROTOCOL = {
    'raw': 'D-RMSE(m): sqrt(mean((prediction-GT)^2)) on valid paired native LiDAR rays',
    'aligned': 'D-RMSE aligned(m): per-view least squares s*prediction+b fitted TO metric test GT; diagnostic only',
    'alignment_validity': 'at least two pairs, nonconstant prediction and positive fitted scale; otherwise aligned error is undefined',
    'prediction': 'normal-render sum(w*z)/acc, camera Z; same valid rays and min_acc as CD/F1',
    'coverage': 'LiDAR coverage records valid predicted rays / all finite positive native GT rays; missing predictions are not assigned zero error',
    'alignment_scope': 'depth only; does not change CD/F1, rendering, model parameters or input data',
    'aggregation': 'unweighted per-view RMSE mean, then unweighted scene mean; undefined scores and evaluated counts reported separately',
}


def depth_pair_metrics(prediction, gt):
    """Depth errors for already matched finite positive predictions and metric GT.

    Align prediction TO GT, preserving GT meters. Per-view affine alignment uses
    evaluation GT and measures relative depth shape, not recovered metric scale.
    """
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1)
    if prediction.shape != gt.shape:
        raise ValueError('Expected matching prediction and GT depth pairs')
    result = {'D-RMSE(m)': None, 'D-RMSE aligned(m)': None,
              'Depth alignment scale': None, 'Depth alignment shift(m)': None}
    if not len(prediction):
        return result
    if not (np.isfinite(prediction).all() and np.isfinite(gt).all()):
        raise ValueError('Depth pairs must be finite')
    result['D-RMSE(m)'] = float(np.sqrt(np.mean((prediction - gt) ** 2)))
    if len(prediction) < 2:
        return result
    centered = prediction - prediction.mean()
    denominator = np.dot(centered, centered)
    if denominator <= np.finfo(np.float64).eps * np.dot(prediction, prediction):
        return result
    scale = np.dot(centered, gt - gt.mean()) / denominator
    shift = gt.mean() - scale * prediction.mean()
    result['Depth alignment scale'] = float(scale)
    result['Depth alignment shift(m)'] = float(shift)
    if scale > 0:
        residual = scale * prediction + shift - gt
        result['D-RMSE aligned(m)'] = float(np.sqrt(np.mean(residual ** 2)))
    return result


def load_lidar_depth(path):
    """Load native-resolution, nearest-return camera-Z without resizing GT."""
    data = np.load(path, allow_pickle=True).item()
    depth = np.zeros(data['mask'].shape, dtype=np.float64)
    depth[data['mask']] = data['value']
    return depth


def lidar_geometry_metrics(depth_sum, acc, render_K, gt_depth, gt_K,
                           thresholds=(0.1, 0.2, 0.5), min_acc=0.5,
                           depth_only=False):
    """Compare camera-space surfaces on all native GT LiDAR rays.

    CD is the sum of the two mean nearest-neighbor Euclidean distances (meters,
    not squared). Precision/recall/F1 and LiDAR coverage are fractions in [0, 1].
    Missing predictions remain in the GT set for the recall/CD direction.
    D-RMSE uses paired rays, with raw and per-view affine-aligned errors in GT
    meters. depth_only skips nearest-neighbor queries for cached depth retests.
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
    result.update(depth_pair_metrics([], []))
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

    expected_depth = sampled_depth[valid] / sampled_acc[valid]
    result.update(depth_pair_metrics(expected_depth, gt_depth[gt_y[valid], gt_x[valid]]))
    if depth_only:
        return {key: value for key, value in result.items()
                if key.startswith(('D-RMSE', 'Depth alignment', 'LiDAR'))}
    gt_points = rays * gt_depth[gt_y, gt_x, None]
    pred_points = rays[valid] * expected_depth[:, None]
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
