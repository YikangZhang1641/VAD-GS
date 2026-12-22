#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import numpy as np
import torch
import torchvision.transforms.functional as tf
import json
from PIL import Image
from pathlib import Path

from tqdm import tqdm
from lib.config import cfg
from lib.utils.loss_utils import ssim, psnr
from lib.utils.lpipsPyTorch import lpips
from lib.datasets.dataset import Dataset
from lib.utils.geometry_metrics import load_lidar_depth, lidar_geometry_metrics, DEPTH_EVALUATION_PROTOCOL


def evaluate(split='test'):
    scene_dir = cfg.model_path
    dataset = Dataset()
    if split == 'test':
        test_dir = Path(scene_dir) / "test"
        cam_infos = dataset.test_cameras[1]
    else:
        test_dir = Path(scene_dir) / "train"
        cam_infos = dataset.train_cameras[1]
        
    cam_infos = list(sorted(cam_infos, key=lambda x: x.id))
    waymo_masks = Path(dataset.source_path) / "dynamic_mask_15"
    if cfg.data.type == "Waymo" and cfg.optim.get("completion_view_selection") == "coverage":
        # Use the same mask family on every view. SAM preparation writes dynamic_mask.
        if not all((waymo_masks / f"{v.image_name}.png").is_file() for v in cam_infos):
            waymo_masks = Path(dataset.source_path) / "dynamic_mask"
    
    full_dict = {}
    per_view_dict = {}
    full_dict_polytopeonly = {}
    per_view_dict_polytopeonly = {}
    
    print(f"Scene: {scene_dir }")
    full_dict[scene_dir] = {}
    per_view_dict[scene_dir] = {}
    full_dict_polytopeonly[scene_dir] = {}
    per_view_dict_polytopeonly[scene_dir] = {}
    geometry_protocol = {}
    
    for method in os.listdir(test_dir):
        print("Method:", method)
        full_dict[scene_dir][method] = {}
        per_view_dict[scene_dir][method] = {}
        full_dict_polytopeonly[scene_dir][method] = {}
        per_view_dict_polytopeonly[scene_dir][method] = {}    


        renders = []
        gts = []
        obj_bounds = []
        image_names = []

        for cam_info in tqdm(cam_infos, desc="Reading image progress"):
            image_name = cam_info.image_name
            render_path = test_dir / method / f'{image_name}_rgb.png'
            gt_path = test_dir / method / f'{image_name}_gt.png'
            if cfg.data.type == 'Waymo':
                obj_bound_path = waymo_masks / f'{image_name}.png'
            else:
                obj_bound_path = os.path.join(dataset.source_path, "dynamic_masks/all", f'{image_name}.png')
            
            render = Image.open(render_path)
            gt = Image.open(gt_path)
            obj_bound = Image.open(obj_bound_path).resize(gt.size)
            
            renders.append(tf.to_tensor(render)[:3, :, :])
            gts.append(tf.to_tensor(gt)[:3, :, :])
            obj_bounds.append(tf.to_tensor(obj_bound)[:1, :, :].bool())
            image_names.append(image_name)

        psnrs = []
        psnrs_obj = []
        object_names = []
        ssims = []
        lpipss = []
        geometry_by_view = {}

        if cfg.eval.eval_geometry:
            # Evaluation mode deliberately does not load lidar_depth guidance;
            # read the original GT files directly, with no train/test point split.
            for camera in cam_infos:
                for path in (test_dir / method / f'{camera.image_name}_depth.npy',
                             test_dir / method / f'{camera.image_name}_acc.npy',
                             Path(dataset.source_path) / 'lidar_depth' / f'{camera.image_name}.npy'):
                    if not path.is_file():
                        raise FileNotFoundError(
                            f'Geometry evaluation needs {path}. Re-run render.py to export depth/acc; '
                            'use eval.eval_geometry False for RGB-only evaluation.')

        for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
            render = renders[idx].cuda()
            gt = gts[idx].cuda()
            obj_mask = obj_bounds[idx].cuda()

            ssims.append(ssim(render, gt))
            psnrs.append(psnr(render, gt))
            if obj_mask.sum() != 0:
                psnrs_obj.append(psnr(render, gt, obj_mask))
                object_names.append(image_names[idx])
            lpipss.append(lpips(render, gt, net_type='alex'))
            if cfg.eval.eval_geometry:
                camera = cam_infos[idx]
                gt_depth = load_lidar_depth(Path(dataset.source_path) / 'lidar_depth' / f'{camera.image_name}.npy')
                geometry_by_view[camera.image_name] = lidar_geometry_metrics(
                    np.load(test_dir / method / f'{camera.image_name}_depth.npy'),
                    np.load(test_dir / method / f'{camera.image_name}_acc.npy'),
                    camera.K.detach().cpu().numpy(), gt_depth,
                    dataset.scene_info.metadata['ixts'][camera.id],
                    thresholds=cfg.eval.geometry_thresholds, min_acc=cfg.eval.geometry_min_acc)
        
        print("  SSIM : {:>12.7f}".format(torch.tensor(ssims).mean(), ".5"))
        print("  PSNR : {:>12.7f}".format(torch.tensor(psnrs).mean(), ".5"))
        print("  PSNR(OBJ) : {:>12.7f}".format(torch.tensor(psnrs_obj).mean(), ".5"))
        print("  LPIPS: {:>12.7f}".format(torch.tensor(lpipss).mean(), ".5"))
        print("")
        
        full_dict[scene_dir][method].update({"SSIM": torch.tensor(ssims).mean().item(),
                                        "PSNR": torch.tensor(psnrs).mean().item(),
                                        "PSNR(OBJ)": torch.tensor(psnrs_obj).mean().item() if psnrs_obj else None,
                                        "LPIPS": torch.tensor(lpipss).mean().item()})
        per_view_dict[scene_dir][method].update({"SSIM": {name: ssim for ssim, name in zip(torch.tensor(ssims).tolist(), image_names)},
                                                    "PSNR": {name: psnr for psnr, name in zip(torch.tensor(psnrs).tolist(), image_names)},
                                                    "PSNR(OBJ)": {name: psnr for psnr, name in zip(torch.tensor(psnrs_obj).tolist(), object_names)},
                                                    "LPIPS": {name: lp for lp, name in zip(torch.tensor(lpipss).tolist(), image_names)}})
        if geometry_by_view:
            # Match RGB aggregation: average per-view scores, rather than pooling
            # temporally overlapping point clouds (which would mix moving actors).
            for key in next(iter(geometry_by_view.values())):
                values = {name: metrics[key] for name, metrics in geometry_by_view.items()}
                per_view_dict[scene_dir][method][key] = values
                if key in ('LiDAR GT points', 'LiDAR predicted points'):
                    continue
                finite = [value for value in values.values() if value is not None]
                mean = float(np.mean(finite)) if finite else None
                if key.startswith('D-RMSE') and len(finite) != len(values):
                    mean = None
                full_dict[scene_dir][method][key] = mean
                print(f'  {key}: {mean}')
            geometry_protocol[method] = {
                'gt': 'all finite positive native-resolution lidar_depth pixels of each evaluated view',
                'lidar_point_partition': 'none', 'includes_actors': True,
                'prediction': 'normal-render sum(w*z)/acc; nearest sampling onto native GT rays',
                'frame': 'reference camera; no temporal cloud fusion or 3D alignment; depth-only alignment is a separate diagnostic',
                'min_acc': cfg.eval.geometry_min_acc,
                'f1_thresholds_m': list(cfg.eval.geometry_thresholds), 'f1_scale': '[0, 1]',
                'cd': 'mean(pred->GT L2) + mean(GT->pred L2), meters, unsquared',
                'depth_errors': DEPTH_EVALUATION_PROTOCOL,
                'aggregation': 'per-view mean; undefined CD excluded, empty-prediction F1=0',
                'evaluated_views': len(geometry_by_view),
                'views_with_gt': sum(m['LiDAR GT points'] > 0 for m in geometry_by_view.values()),
                'views_with_cd': sum(m['CD(m)'] is not None for m in geometry_by_view.values()),
                'views_with_depth_rmse': sum(m['D-RMSE(m)'] is not None for m in geometry_by_view.values()),
                'views_with_aligned_depth_rmse': sum(m['D-RMSE aligned(m)'] is not None for m in geometry_by_view.values()),
                'gt_points': sum(m['LiDAR GT points'] for m in geometry_by_view.values()),
                'predicted_points': sum(m['LiDAR predicted points'] for m in geometry_by_view.values()),
            }

    with open(scene_dir + f"/results_{split}.json", 'w') as fp:
        json.dump(full_dict[scene_dir], fp, indent=True)
    with open(scene_dir + f"/per_view_{split}.json", 'w') as fp:
        json.dump(per_view_dict[scene_dir], fp, indent=True)
    if geometry_protocol:
        with open(scene_dir + f'/geometry_protocol_{split}.json', 'w') as fp:
            json.dump(geometry_protocol, fp, indent=2)

if __name__ == "__main__":
    if cfg.eval.eval_train:
        evaluate(split='train')
    if cfg.eval.eval_test:
        evaluate(split='test')
