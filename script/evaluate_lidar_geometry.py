"""Supplement a trained model with the same LiDAR metrics used by metrics.py."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from tqdm import tqdm

from lib.config import cfg
from lib.datasets.dataset import Dataset
from lib.models.scene import Scene
from lib.models.street_gaussian_model import StreetGaussianModel
from lib.models.street_gaussian_renderer import StreetGaussianRenderer
from lib.utils.general_utils import safe_state
from lib.utils.geometry_metrics import load_lidar_depth, lidar_geometry_metrics, DEPTH_EVALUATION_PROTOCOL


def evaluate_geometry():
    if cfg.mode != 'evaluate':
        raise ValueError('Use mode evaluate to load a checkpoint without training')
    safe_state(cfg.eval.quiet)
    thresholds = cfg.eval.get('geometry_thresholds', [0.1, 0.2, 0.5])
    min_acc = cfg.eval.get('geometry_min_acc', 0.5)
    dataset = Dataset()
    gaussians = StreetGaussianModel(dataset.scene_info.metadata)
    scene = Scene(gaussians=gaussians, dataset=dataset)
    renderer = StreetGaussianRenderer()
    method = f'ours_{scene.loaded_iter}'
    for split, enabled, cameras in (
            ('test', cfg.eval.eval_test, scene.getTestCameras()),
            ('train', cfg.eval.eval_train, scene.getTrainCameras())):
        if not enabled:
            continue
        per_view = {}
        with torch.no_grad():
            for camera in tqdm(cameras, desc=f'LiDAR geometry {split}'):
                gt_depth = load_lidar_depth(Path(dataset.source_path) / 'lidar_depth' / f'{camera.image_name}.npy')
                result = renderer.render(camera, gaussians)
                per_view[camera.image_name] = lidar_geometry_metrics(
                    result['depth'][0].detach().cpu().numpy(),
                    result['acc'][0].detach().cpu().numpy(), camera.K.detach().cpu().numpy(),
                    gt_depth, dataset.scene_info.metadata['ixts'][camera.id],
                    thresholds=thresholds, min_acc=min_acc)
        summary = {}
        if per_view:
            for key in next(iter(per_view.values())):
                if key in ('LiDAR GT points', 'LiDAR predicted points'):
                    continue
                values = [row[key] for row in per_view.values() if row[key] is not None]
                summary[key] = float(np.mean(values)) if values else None
                if key.startswith('D-RMSE') and len(values) != len(per_view):
                    summary[key] = None
        protocol = {
            'gt': 'all finite positive native-resolution lidar_depth pixels of each evaluated view',
            'lidar_point_partition': 'none', 'includes_actors': True,
            'prediction': 'normal-render sum(w*z)/acc; nearest sampling onto native GT rays',
            'frame': 'reference camera; no temporal cloud fusion or 3D alignment; depth-only alignment is a separate diagnostic',
            'min_acc': min_acc, 'f1_thresholds_m': list(thresholds), 'f1_scale': '[0, 1]',
            'cd': 'mean(pred->GT L2) + mean(GT->pred L2), meters, unsquared',
            'depth_errors': DEPTH_EVALUATION_PROTOCOL,
            'aggregation': 'per-view mean; undefined CD excluded, empty-prediction F1=0',
            'evaluated_views': len(per_view),
            'views_with_gt': sum(row['LiDAR GT points'] > 0 for row in per_view.values()),
            'views_with_cd': sum(row['CD(m)'] is not None for row in per_view.values()),
            'views_with_depth_rmse': sum(row['D-RMSE(m)'] is not None for row in per_view.values()),
            'views_with_aligned_depth_rmse': sum(row['D-RMSE aligned(m)'] is not None for row in per_view.values()),
            'gt_points': sum(row['LiDAR GT points'] for row in per_view.values()),
            'predicted_points': sum(row['LiDAR predicted points'] for row in per_view.values()),
        }
        outputs = {
            f'results_geometry_{split}.json': {method: summary},
            f'per_view_geometry_{split}.json': {method: per_view},
            f'geometry_protocol_{split}.json': {method: protocol},
        }
        for filename, value in outputs.items():
            with (Path(cfg.model_path) / filename).open('w') as handle:
                json.dump(value, handle, indent=2, allow_nan=False)
        print(json.dumps({method: summary}, indent=2), flush=True)


if __name__ == '__main__':
    evaluate_geometry()
