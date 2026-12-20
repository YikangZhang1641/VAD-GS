"""DGGT native estimated-camera interpolation, camera by camera.

The native 5-camera interpolation branch is absent. We explicitly use the
released single-camera path for each target camera, not claim 5-camera fusion.
Targets outside the train-time interpolation range are recorded as unsupported;
no boundary view or target RGB is silently inserted into the context.
RGB uses the interpolated predicted camera. Metric geometry uses training
source LiDAR for scale and one source camera for the coordinate anchor.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F
import yaml

VAD = Path(__file__).resolve().parents[1]
SUPPORT = Path(os.environ.get('DGGT_SUPPORT_ROOT', str(VAD.parent / 'support')))
sys.path[:0] = [str(SUPPORT / 'DGGT'), str(SUPPORT / 'feedforward_eval')]
from smoke_model import load_dggt, image_batch
from dggt.utils.pose_enc import pose_encoding_to_extri_intri
from dggt.utils.geometry import unproject_depth_map_to_point_map
from dggt.utils.gs import get_split_gs
from utils.interplation import interp_all
import utils.interplation as interpolation_module
from third_party.TAPIP3D.utils.inference_utils import load_model
from third_party.TAPIP3D import models as tracking_models
from gsplat.rendering import rasterization
torch.set_num_threads(4)
sys.path.insert(0, str(VAD))
from lib.utils.geometry_metrics import lidar_geometry_metrics, load_lidar_depth
from lib.utils.dggt_alignment import source_lidar_alignment


def filter_dense_points_count(points, radius=0.2, min_neighbors=10, min_total=50):
    """Same native density predicate without quadratic Python neighbor lists."""
    from scipy.spatial import cKDTree
    if len(points) < min_total:
        return np.empty((0, 3))
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < min_total:
        return np.empty((0, 3))
    counts = cKDTree(points).query_ball_point(points, r=radius, return_length=True)
    filtered = points[counts > min_neighbors]
    return filtered if len(filtered) >= min_total else np.empty((0, 3))


interpolation_module.filter_dense_points = filter_dense_points_count


def sources_for(target, views):
    train = {v['frame']: v for v in views if v['split'] == 'train' and v['camera'] == target['camera']}
    # Uniform two-frame spacing, all four odd offsets remain train under split4.
    starts = [f for f in train if all(f + 2 * i in train for i in range(4))
              and f <= target['frame'] <= f + 6]
    if not starts:
        return None
    start = min(starts, key=lambda f: abs(f + 3 - target['frame']))
    return [train[start + 2 * i] for i in range(4)]


def alignment(pred_c2w, gt_c2w):
    """One source-only Sim(3), with camera rotations resolving collinear motion."""
    pred, gt = pred_c2w.detach().cpu().numpy().astype(np.float64), np.asarray(gt_c2w)
    R = Rotation.from_matrix(gt[:, :3, :3] @ pred[:, :3, :3].transpose(0, 2, 1)).mean().as_matrix()
    a = pred[:, :3, 3] @ R.T
    b = gt[:, :3, 3]
    ac, bc = a - a.mean(0), b - b.mean(0)
    denominator = (ac ** 2).sum()
    if denominator < 1e-8:
        raise RuntimeError('Source camera trajectory is stationary: metric scale cannot be recovered without GT depth')
    scale = (ac * bc).sum() / denominator
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError('Source-only metric Sim3 has invalid scale')
    t = b.mean(0) - scale * a.mean(0)
    residual = np.linalg.norm(scale * a + t - b, axis=-1)
    return R, scale, t, residual.tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--precision', choices=['fp32', 'bf16'], default='fp32')
    p.add_argument('--target', action='append', help='Named held-out view; may be repeated')
    p.add_argument('--metric-diagnostic', action='store_true')
    p.add_argument('--metric-alignment', choices=['source-lidar', 'source-camera'], default='source-lidar')
    p.add_argument('--gpu-memory-fraction', type=float, default=.94)
    args = p.parse_args()
    np.random.seed(0)
    torch.manual_seed(0)
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.config.read_text())
    manifest = json.loads(Path(cfg['manifest']).read_text())
    targets = [v for v in manifest['views'] if v['split'] == 'test']
    queries = targets[:args.limit] if args.limit else targets
    if args.target:
        requested = set(args.target)
        unknown = requested - {v['image_name'] for v in targets}
        if unknown:
            raise ValueError('Unknown held-out targets: ' + ', '.join(sorted(unknown)))
        queries = [v for v in targets if v['image_name'] in requested]
    unsupported = [v['image_name'] for v in targets if sources_for(v, manifest['views']) is None]
    state = dict(method='DGGT', dataset=cfg['dataset'], scene=cfg['scene'], stage='loading',
        target_rgb_used_as_input=False, target_lidar_used_as_input=False,
        training_source_lidar_used_for_alignment=args.metric_diagnostic and args.metric_alignment == 'source-lidar', seed=0,
        context_policy='Four evenly spaced train timestamps, single camera per query, native interval2 interpolation',
        sky_policy='Source RGB + original source predicted cameras only; do not reuse native target_images return for sky',
        unsupported_targets=unsupported, complete_scene=False, expected_test_views=len(targets), rendered_views=0,
        protocol_limit='Official temporal interpolation does not define future extrapolation; 5-camera fusion branch absent')
    state.update(camera_policy='Native predicted target pose and K from interp_all; no GT target camera for RGB',
                 precision=args.precision, diffusion=False,
                 geometry_policy='Separate ' + args.metric_alignment + ' alignment + exact GT target camera diagnostic',
                 metric_alignment=args.metric_alignment,
                 window_gaussians_are_not_persistent_scene_count=True)
    # Independent depth retest; preserve prior RGB/geometry experiments.
    metric_dir = args.output / 'metric_depth'
    metric_dir.mkdir(exist_ok=True)
    receipts = {}
    geometry = {}
    def save():
        (args.output / 'render_status.json').write_text(json.dumps(state, indent=2) + '\n')
    started = time.monotonic()
    save()
    try:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
        model, _ = load_dggt(SUPPORT, cfg)
        model.eval().cuda()
        # Full TAPIP checkpoint already contains the CNN backbone. Avoid the
        # redundant TorchHub bootstrap, whose predictor API changed upstream.
        tracker_checkpoint = torch.load(SUPPORT / 'DGGT/pretrained/tracking_model.pth', map_location='cpu', weights_only=False)
        tracker_cfg = tracker_checkpoint['cfg']
        tracker_cfg['model']['encoder']['pretrained'] = False
        tracker = tracking_models.from_config(tracker_cfg['model'], image_size=tracker_cfg['train_dataset']['resolution'])
        tracker.load_state_dict(tracker_checkpoint['weight'], strict=True)
        tracker.set_eval_mode('raw')
        tracker = tracker.eval().cuda()
        del tracker_checkpoint
        state['tracker_checkpoint_strict'] = True
        tracker.seq_len = 2
        with torch.inference_mode():
            for target in queries:
                sources = sources_for(target, manifest['views'])
                if sources is None:
                    continue
                state.update(stage='reconstructing', target=target['image_name'])
                save()
                width = 518
                ow, oh = sources[0]['native_size_wh']
                height = round(oh * width / ow / 14) * 14
                images = image_batch(sources, width, height).cuda()
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.precision == 'bf16'):
                    pred = model(images)
                extr, intr = pose_encoding_to_extri_intri(pred['pose_enc'].float(), (height, width))
                extr4 = torch.eye(4, device='cuda').expand(4, -1, -1).clone()
                extr4[:, :3] = extr[0]
                c2w = torch.linalg.inv(extr4)
                state['last_predicted_source_K'] = intr[0].detach().cpu().tolist()
                network_depth = pred['depth'].float()
                # Calibrate only from the actual training data, not manifest
                # lidar_depth_path (which can point to complete held-out GT).
                metric_alignment = None
                metric_alignment_error = None
                if args.metric_diagnostic:
                    try:
                        R, scale, t, residuals = alignment(c2w, [v['c2w'] for v in sources])
                        previous_alignment = dict(status='complete', metric_scale=float(scale))
                    except RuntimeError as error:
                        previous_alignment = dict(status='unavailable', reason=str(error))
                    try:
                        if args.metric_alignment == 'source-lidar':
                            lidar_root = Path(cfg.get('calibration_lidar_root', str(Path(manifest['source_root']) / 'lidar_depth')))
                            R, scale, t, calibration = source_lidar_alignment(
                                network_depth[0].cpu().numpy(), c2w.cpu().numpy(), sources, lidar_root)
                            calibration['previous_source_camera_alignment'] = previous_alignment
                        else:
                            R, scale, t, residuals = alignment(c2w, [v['c2w'] for v in sources])
                            calibration = dict(alignment='source_camera_sim3', metric_scale=float(scale), source_camera_residual_m=residuals)
                        metric_alignment = (R, scale, t, calibration)
                    except RuntimeError as error:
                        metric_alignment_error = str(error)
                pointmap = unproject_depth_map_to_point_map(network_depth[0], extr[0], intr[0])
                pointmap = torch.as_tensor(pointmap, device='cuda', dtype=torch.float32)[None]
                bg_masks = []
                for v in sources:
                    if not v['sky_mask_path']:
                        raise FileNotFoundError('Native DGGT requires source sky masks: ' + v['image_name'])
                    with Image.open(v['sky_mask_path']) as im:
                        sky = np.array(im.convert('L').resize((width, height), Image.Resampling.NEAREST), copy=True) > 0
                    bg_masks.append(torch.from_numpy(~sky))
                bg = torch.stack(bg_masks)[None].cuda()
                gs, conf, dy = pred['gs_map'].float(), pred['gs_conf'].float(), pred['dynamic_conf'].float().squeeze(-1)
                original_mask = bg & (dy < .5)
                static_xyz = pointmap[original_mask]
                static_rgb, static_alpha, static_scale, static_quat = get_split_gs(gs, original_mask)
                static_alpha *= 1 - dy[original_mask].sigmoid()
                frame_idx = torch.nonzero(original_mask, as_tuple=False)[:, 1]
                static_conf = conf[original_mask]
                source_ts = torch.linspace(0, 1, 4, device='cuda')
                del pred
                # target_images is only returned by interp_all, not used to infer
                # tracking. Pass source RGB so no held-out image is ever opened.
                result = interp_all(extr4, intr[0], pointmap, gs, dy, conf, bg,
                    images, images, network_depth,
                    tracker, interval=2, views=1)
                native_extr, native_intr, points_interp, gs_interp, dy_interp, _, bg_interp, _, _, _, _ = result
                index = target['frame'] - sources[0]['frame']
                visible = bg_interp[:, index]
                dyn_xyz = points_interp[:, index][visible]
                dyn_rgb, dyn_alpha, dyn_scale, dyn_quat = get_split_gs(gs_interp[:, index], visible)
                dyn_alpha *= dy_interp[:, index][visible].sigmoid()
                confidence = static_conf.reshape(-1)
                t0 = source_ts[index // 2]
                temporal = torch.exp(np.log(.1) * (source_ts[frame_idx] - t0).square() / (confidence.square() + 1e-6))
                xyz = torch.cat((static_xyz, dyn_xyz)).float()
                rgb = torch.cat((static_rgb, dyn_rgb)).float()
                alpha = torch.cat((static_alpha * temporal, dyn_alpha)).float()
                scales = torch.cat((static_scale, dyn_scale)).float()
                quats = torch.cat((static_quat, dyn_quat)).float()
                target_extr = native_extr[index:index + 1].float()
                w, h = target['eval_size_wh']
                K = native_intr[index:index + 1].float()
                render_w, render_h = width, height
                state.update(stage='rendering', last_window_gaussians=len(xyz))
                save()
                rendered, acc, _ = rasterization(means=xyz, quats=quats, scales=scales,
                    opacities=alpha, colors=rgb, viewmats=target_extr, Ks=K,
                    width=render_w, height=render_h, render_mode='RGB+ED')
                skyK = K.clone(); skyK[:, 0] *= width / render_w; skyK[:, 1] *= height / render_h
                sky = model.sky_model.forward_with_new_pose(images, extr4, intr[0], target_extr, skyK)
                sky = F.interpolate(sky.permute(0, 3, 1, 2), size=(render_h, render_w), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
                # Preserve official raw-DGGT mode3 RGB alpha composite.
                image = acc * rendered[..., :3] + (1 - acc) * sky
                native_coverage = float((acc > .5).float().mean())
                image = F.interpolate(image.permute(0, 3, 1, 2), size=(h, w), mode='bilinear', align_corners=False)[0].permute(1, 2, 0)
                assert torch.isfinite(image).all()
                name = target['image_name']
                Image.fromarray((image.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)).save(args.output / (name + '_rgb.png'))
                alpha_image = F.interpolate(acc.permute(0, 3, 1, 2), size=(h, w), mode='bilinear', align_corners=False)[0, 0]
                Image.fromarray((alpha_image.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)).save(args.output / (name + '_acc.png'))
                receipts[name] = dict(sources=[v['image_name'] for v in sources],
                    input_shape=list(images.shape), interpolation_index=index,
                    source_predicted_K=intr[0].cpu().tolist(),
                    predicted_target_K=K[0].cpu().tolist(), predicted_target_w2c=target_extr[0].cpu().tolist(),
                    eval_size_wh=[w, h], native_size_wh=[width, height],
                    native_alpha_coverage=native_coverage, window_gaussians=len(xyz))
                if args.metric_diagnostic:
                    if metric_alignment is None:
                        geometry[name] = dict(status='metric_alignment_unavailable', reason=metric_alignment_error)
                    else:
                        R, scale, t, calibration = metric_alignment
                        # Render the same predicted scene using the actual calibrated
                        # target camera after source-only gauge alignment. This does
                        # not repair incorrect predicted focal length or geometry.
                        target_pred = np.array(target['c2w'])
                        target_pred[:3, :3] = R.T @ target_pred[:3, :3]
                        target_pred[:3, 3] = R.T @ (target_pred[:3, 3] - t) / scale
                        metric_extr = torch.tensor(np.linalg.inv(target_pred), dtype=torch.float32, device='cuda')[None]
                        metric_K = torch.tensor(target['K_eval'], dtype=torch.float32, device='cuda')[None]
                        metric_K[:, 0] *= width / w
                        metric_K[:, 1] *= height / h
                        metric_render, metric_acc, _ = rasterization(means=xyz, quats=quats,
                            scales=scales, opacities=alpha, colors=rgb, viewmats=metric_extr,
                            Ks=metric_K, width=width, height=height, render_mode='RGB+ED')
                        depth_sum = metric_render[0, ..., 3:4] * metric_acc[0] * scale
                        packed = torch.cat((depth_sum, metric_acc[0]), -1)
                        packed = F.interpolate(packed.permute(2, 0, 1)[None], size=(h, w), mode='bilinear', align_corners=False)[0].cpu().numpy()
                        np.save(metric_dir / (name + '_depth.npy'), packed[0])
                        np.save(metric_dir / (name + '_acc.npy'), packed[1])
                        values = lidar_geometry_metrics(packed[0], packed[1], target['K_eval'],
                            load_lidar_depth(target['lidar_depth_path']), target['K_native'],
                            thresholds=manifest['geometry']['thresholds_m'], min_acc=manifest['geometry']['min_acc'])
                        geometry[name] = dict(status='complete_GT_camera_diagnostic',
                            **calibration, **values)
                        del metric_render, metric_acc, depth_sum, packed
                    (args.output / 'geometry_GT_camera_per_view.json').write_text(json.dumps(geometry, indent=2) + '\n')
                (args.output / 'camera_receipts.json').write_text(json.dumps(receipts, indent=2) + '\n')
                state['rendered_views'] += 1
                print(name, state['rendered_views'], '/', len(queries), 'coverage', native_coverage, flush=True)
                del result, points_interp, gs_interp, dy_interp, bg_interp, images, pointmap, gs, conf, dy
                gc.collect(); torch.cuda.empty_cache()
        state.update(stage='complete' if not unsupported else 'partial_protocol_unsupported',
            complete_scene=state['rendered_views'] == len(targets))
    except BaseException as exc:
        state.update(stage='failed', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        state.update(elapsed_seconds=time.monotonic() - started, peak_gpu_bytes=torch.cuda.max_memory_allocated())
        save()


if __name__ == '__main__':
    main()
