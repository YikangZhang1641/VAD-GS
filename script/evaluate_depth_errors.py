"""CPU-only depth-error supplement from cached weighted-Z/opacity exports.

Uses the existing test-view manifest format. No model, training or photometric
evaluation is loaded; all output is kept separately from the original metrics.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.utils.geometry_metrics import DEPTH_EVALUATION_PROTOCOL, lidar_geometry_metrics, load_lidar_depth


def evaluate(manifest_path, renders, output, method, gt_version='manifest native GT'):
    manifest_path, renders, output = map(Path, (manifest_path, renders, output))
    manifest = json.loads(manifest_path.read_text())
    tests = [v for v in manifest['views'] if v['split'] == 'test']
    if not tests or len({v['image_name'] for v in tests}) != len(tests):
        raise ValueError('Expected a nonempty test split with unique names')
    rows, missing = {}, []
    for view in tests:
        name = view['image_name']
        depth_path, acc_path = renders / (name + '_depth.npy'), renders / (name + '_acc.npy')
        if not depth_path.is_file() or not acc_path.is_file():
            missing.append(name)
            continue
        depth, acc = np.squeeze(np.load(depth_path)), np.squeeze(np.load(acc_path))
        if depth.shape != tuple(view['eval_size_wh'][::-1]):
            raise ValueError(('Render size differs from manifest', name, depth.shape, view['eval_size_wh']))
        gt = load_lidar_depth(view['lidar_depth_path'])
        rows[name] = lidar_geometry_metrics(depth, acc, view['K_eval'], gt, view['K_native'],
            min_acc=manifest['geometry'].get('min_acc', .5), depth_only=True)
    keys = ['D-RMSE(m)', 'D-RMSE aligned(m)', 'LiDAR coverage']
    means = {key: float(np.mean([v[key] for v in rows.values() if v.get(key) is not None]))
             if any(v.get(key) is not None for v in rows.values()) else None for key in keys}
    counts = dict(expected_views=len(tests), exported_views=len(rows),
        raw_valid_views=sum(v['D-RMSE(m)'] is not None for v in rows.values()),
        aligned_valid_views=sum(v['D-RMSE aligned(m)'] is not None for v in rows.values()),
        nonpositive_alignment_views=sum(v['Depth alignment scale'] is not None and v['Depth alignment scale'] <= 0 for v in rows.values()),
        unidentifiable_alignment_views=sum(v['D-RMSE(m)'] is not None and v['Depth alignment scale'] is None for v in rows.values()),
        gt_points=sum(v['LiDAR GT points'] for v in rows.values()),
        predicted_points=sum(v['LiDAR predicted points'] for v in rows.values()),
        complete_exports=not missing, missing_views=missing)
    protocol = dict(method=method, dataset=manifest['dataset'], scene=manifest['scene'],
        manifest=str(manifest_path), manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        renders=str(renders), GT_version=gt_version,
        min_acc=manifest['geometry'].get('min_acc', .5),
        evaluation_only=True, no_model_or_training_changes=True,
        depth_errors=DEPTH_EVALUATION_PROTOCOL, **counts)
    output.mkdir(parents=True, exist_ok=True)
    for name, value in [('results_depth_test.json', means), ('per_view_depth_test.json', rows),
                        ('depth_protocol_test.json', protocol)]:
        path = output / name
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        temp.replace(path)
    return dict(method=method, dataset=manifest['dataset'], scene=manifest['scene'],
                **means, **counts, GT_version=gt_version, output=str(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['manifest', 'renders', 'output', 'method']:
        parser.add_argument('--' + arg, required=True)
    parser.add_argument('--gt-version', default='manifest native GT')
    args = parser.parse_args()
    print(json.dumps(evaluate(args.manifest, args.renders, args.output, args.method, args.gt_version), indent=2))
