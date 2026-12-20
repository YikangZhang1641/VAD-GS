from lib.utils.drivestudio_utils import generate_dataparser_outputs
from lib.utils.graphics_utils import focal2fov, BasicPointCloud
from lib.utils.data_utils import get_val_frames
from lib.datasets.base_readers import CameraInfo, SceneInfo, getNerfppNorm, fetchPly, get_PCA_Norm, get_Sphere_Norm
from lib.datasets.vggt_prediction_io import load_vggt_predictions, add_vggt_camera_guidance
from lib.config import cfg
from tqdm import tqdm
from PIL import Image
import os
import numpy as np
import cv2
import sys
import copy
import shutil
sys.path.append(os.getcwd())

def readDriveStudioInfo(path, images='images', split_train=-1, split_test=-1, **kwargs):

    selected_frames = cfg.data.get('selected_frames', None)
    if cfg.debug:
        selected_frames = [0, 0]

    if cfg.data.get('load_pcd_from', False) and (cfg.mode == 'train'):
        load_dir = os.path.join(cfg.workspace, cfg.data.load_pcd_from, 'input_ply')
        save_dir = os.path.join(cfg.model_path, 'input_ply')
        os.system(f'rm -rf {save_dir}')
        shutil.copytree(load_dir, save_dir)
        
        colmap_dir = os.path.join(cfg.workspace, cfg.data.load_pcd_from, 'colmap')
        save_dir = os.path.join(cfg.model_path, 'colmap')
        os.system(f'rm -rf {save_dir}')
        shutil.copytree(colmap_dir, save_dir)
        
    bkgd_ply_path = os.path.join(cfg.model_path, 'input_ply/points3D_bkgd.ply')
    build_pointcloud = (cfg.mode == 'train') and (not os.path.exists(bkgd_ply_path) or cfg.data.get('regenerate_pcd', False))
    
    # dynamic mask
    dynamic_mask_dir = os.path.join(path, 'sam_masks')
    # dynamic_mask_dir = os.path.join(path, 'fine_dynamic_masks/all')
    bkgd_mask_dir = os.path.join(path, 'sam_bkgd_masks')
    load_dynamic_mask = True

    # sky mask
    sky_mask_dir = os.path.join(path, 'sky_masks')
    load_sky_mask = (cfg.mode == 'train') and os.path.exists(sky_mask_dir)
    
    # lidar depth
    lidar_depth_dir = os.path.join(path, cfg.data.get('train_lidar_depth_dir', 'lidar_depth'))
    if cfg.mode == 'train' and cfg.data.get('train_lidar_depth_dir') and not os.path.isdir(lidar_depth_dir):
        raise FileNotFoundError(f'Missing training depth directory: {lidar_depth_dir}')
    load_lidar_depth = (cfg.mode == 'train') and os.path.exists(lidar_depth_dir)

    # zyk
    mono_depth_dir = os.path.join(path, 'depth_v2')
    load_mono_depth = True # (cfg.mode == 'train') and os.path.exists(mono_depth_dir)

    normal_dir = os.path.join(path, "normal_img")
    load_normal = True

    if cfg.data.get('dataset', 'nuscenes') == 'kitti':
        first, last = selected_frames
        missing = []
        for directory in ('sam_masks', 'sam_bkgd_masks', 'sky_masks', 'depth_v2', 'normal_img'):
            absent = [f'{frame:03d}_{cam}.png' for frame in range(first, last + 1)
                      for cam in cfg.data.cameras
                      if not os.path.isfile(os.path.join(path, directory, f'{frame:03d}_{cam}.png'))]
            if absent:
                missing.append(f'{directory}: {len(absent)} missing (e.g. {absent[0]})')
        if missing:
            raise FileNotFoundError('KITTI-MOT guidance must be generated before training/evaluation:\n'
                                    + '\n'.join(missing))


    output = generate_dataparser_outputs(
        datadir=path, 
        selected_frames=selected_frames,
        build_pointcloud=build_pointcloud,
        cameras=cfg.data.get('cameras', [0, 1, 2]),
    )

    exts = output['exts']
    ixts = output['ixts']
    poses = output['poses']
    c2ws = output['c2ws']
    image_filenames = output['image_filenames']
    vggt_predictions, vggt_voxel_info = load_vggt_predictions(
        path, image_filenames, cfg.data.vggt_predictions,
    )
    obj_tracklets = output['obj_tracklets']
    obj_info = output['obj_info']
    frames, cams = output['frames'], output['cams']
    frames_idx = output['frames_idx']
    num_frames = output['num_frames']
    cams_timestamps = output['cams_timestamps']
    tracklet_timestamps = output['tracklet_timestamps']
    obj_bounds = output['obj_bounds']

    ego_frame_poses = output['ego_frame_poses']
    obj_view_dict = output['obj_view_dict']

    train_frames, test_frames = get_val_frames(
        num_frames, 
        test_every=split_test if split_test > 0 else None,
        train_every=split_train if split_train > 0 else None,
        split_setting=cfg.data.get('split_setting', ''),
    )

    scene_metadata = dict()
    scene_metadata['obj_tracklets'] = obj_tracklets
    scene_metadata['tracklet_timestamps'] = tracklet_timestamps
    scene_metadata['obj_meta'] = obj_info
    scene_metadata['num_images'] = len(exts)
    scene_metadata['num_cams'] = len(cfg.data.cameras)
    scene_metadata['num_frames'] = num_frames

    scene_metadata['ego_frame_poses'] = ego_frame_poses
    scene_metadata['obj_view_dict'] = obj_view_dict
    scene_metadata['c2ws'] = c2ws
    scene_metadata['ixts'] = ixts
    scene_metadata['vggt_voxel_info'] = vggt_voxel_info
    

    camera_timestamps = dict()
    for cam in cfg.data.get('cameras', [0, 1, 2]):
        camera_timestamps[cam] = dict()
        camera_timestamps[cam]['train_timestamps'] = []
        camera_timestamps[cam]['test_timestamps'] = []      

    ########################################################################################################################
    cam_infos = []
    for i in tqdm(range(len(exts))):
        # generate pose and image
        ext = exts[i]
        ixt = ixts[i]
        c2w = c2ws[i]
        pose = poses[i]
        image_path = image_filenames[i]
        image_name = os.path.basename(image_path).split('.')[0]
        image = Image.open(image_path)

        width, height = image.size
        fx, fy = ixt[0, 0], ixt[1, 1]
        FovY = focal2fov(fx, height)
        FovX = focal2fov(fy, width)    
        if cfg.data.get('dataset', 'nuscenes') == 'kitti':
            FovY = focal2fov(fy, height)
            FovX = focal2fov(fx, width)
        
        RT = np.linalg.inv(c2w)
        R = RT[:3, :3].T
        T = RT[:3, 3]
        K = ixt.copy()
        
        metadata = dict()
        metadata['frame'] = frames[i]
        metadata['cam'] = cams[i]
        metadata['frame_idx'] = frames_idx[i]
        metadata['ego_pose'] = pose
        metadata['extrinsic'] = ext
        metadata['timestamp'] = cams_timestamps[i]
        metadata['is_test'] = frames_idx[i] in test_frames

        if frames_idx[i] in train_frames:
            metadata['is_val'] = False
            camera_timestamps[cams[i]]['train_timestamps'].append(cams_timestamps[i])
        else:
            metadata['is_val'] = True
            camera_timestamps[cams[i]]['test_timestamps'].append(cams_timestamps[i])
        
        guidance = dict()
        add_vggt_camera_guidance(
            guidance, image_name, width, height, vggt_predictions, vggt_voxel_info,
        )

        # load dynamic mask
        if load_dynamic_mask:
            dynamic_mask_path = os.path.join(dynamic_mask_dir, f'{image_name}.png')
            dynamic_mask = cv2.imread(dynamic_mask_path)
            guidance['dynamic_mask'] = dynamic_mask

            seg_bkgd_mask_path = os.path.join(bkgd_mask_dir, f'{image_name}.png')
            seg_bkgd_mask = cv2.imread(seg_bkgd_mask_path)
            guidance["seg_bkgd"] = seg_bkgd_mask

            guidance['obj_bound'] = Image.fromarray(obj_bounds[i])

        # load lidar depth
        if load_lidar_depth:
            depth_path = os.path.join(lidar_depth_dir, f'{image_name}.npy')
            depth = np.load(depth_path, allow_pickle=True)
            depth = dict(depth.item())
            mask = depth['mask']
            value = depth['value']
            depth = np.zeros_like(mask).astype(np.float32)
            depth[mask] = value
            guidance['lidar_depth'] = depth
            
        # load sky mask
        if load_sky_mask:
            sky_mask_path = os.path.join(sky_mask_dir, f'{image_name}.png')
            sky_mask = (cv2.imread(sky_mask_path)[..., 0]) > 0.
            guidance['sky_mask'] = Image.fromarray(sky_mask)

        # # zyk
        if load_mono_depth:
            depth_v2_path = os.path.join(mono_depth_dir, f'{image_name}.png')
            mono_depth = 255 - cv2.imread(depth_v2_path)[:,:,0]
            guidance['mono_depth'] = Image.fromarray(mono_depth)

        # # # zyk: load normal map. Taking too much time if using npy. Use png instead.
        if load_normal:
            normal_img_path = os.path.join(normal_dir, f'{image_name}.png')
            tmp = cv2.imread(normal_img_path) / 255 * 2 - 1
            ref_norm = np.zeros(tmp.shape)
            # normal = cv2.cvtColor(tmp, cv2.COLOR_BGR2RGB) / 255 * 2 - 1
            ref_norm[:,:,0] = -tmp[:,:,2]
            ref_norm[:,:,1] = -tmp[:,:,1]
            ref_norm[:,:,2] = -tmp[:,:,0]
            guidance['mono_normal'] = ref_norm


        mask = None        
        cam_info = CameraInfo(
            uid=i, R=R, T=T, FovY=FovY, FovX=FovX, K=K,
            image=image, image_path=image_path, image_name=image_name,
            width=width, height=height,
            metadata=metadata,
            guidance=guidance,
        )
        cam_infos.append(cam_info)
        
        # sys.stdout.write('\n')
    train_cam_infos = [cam_info for cam_info in cam_infos if not cam_info.metadata['is_val']]
    # Training retains unused views to keep voxel/prior view IDs contiguous.
    test_cam_infos = [cam_info for cam_info in cam_infos if cam_info.metadata['is_val']
                      and (cfg.mode == 'train' or cam_info.metadata['is_test'])]
    
    for cam in cfg.data.get('cameras', [0, 1, 2]):
        camera_timestamps[cam]['train_timestamps'] = sorted(camera_timestamps[cam]['train_timestamps'])
        camera_timestamps[cam]['test_timestamps'] = sorted(camera_timestamps[cam]['test_timestamps'])
    scene_metadata['camera_timestamps'] = camera_timestamps
        
    novel_view_cam_infos = []
    
    #######################################################################################################################3
    # Get scene extent
    # 1. Default nerf++ setting
    if cfg.mode == 'novel_view':
        nerf_normalization = getNerfppNorm(novel_view_cam_infos)
    else:
        nerf_normalization = getNerfppNorm(train_cam_infos)

    # 2. The radius we obtain should not be too small (larger than 10 here)
    nerf_normalization['radius'] = max(nerf_normalization['radius'], 10)
    
    # 3. If we have extent set in config, we ignore previous setting
    if cfg.data.get('extent', False):
        nerf_normalization['radius'] = cfg.data.extent
    
    # 4. We write scene radius back to config
    cfg.data.extent = float(nerf_normalization['radius'])

    # 5. We write scene center and radius to scene metadata    
    scene_metadata['scene_center'] = nerf_normalization['center']
    scene_metadata['scene_radius'] = nerf_normalization['radius']
    print(f'Scene extent: {nerf_normalization["radius"]}')

    # Get sphere center
    lidar_ply_path = os.path.join(cfg.model_path, 'input_ply/points3D_lidar.ply')
    if os.path.exists(lidar_ply_path):
        sphere_pcd: BasicPointCloud = fetchPly(lidar_ply_path)
    else:
        sphere_pcd: BasicPointCloud = fetchPly(bkgd_ply_path)
    
    sphere_normalization = get_Sphere_Norm(sphere_pcd.points)
    scene_metadata['sphere_center'] = sphere_normalization['center']
    scene_metadata['sphere_radius'] = sphere_normalization['radius']
    print(f'Sphere extent: {sphere_normalization["radius"]}')

    pcd: BasicPointCloud = fetchPly(bkgd_ply_path)
    if cfg.mode == 'train':
        point_cloud = pcd
    else:
        point_cloud = None
        bkgd_ply_path = None

    scene_info = SceneInfo(
        point_cloud=point_cloud,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=bkgd_ply_path,
        metadata=scene_metadata,
        novel_view_cameras=novel_view_cam_infos,
    )
    
    return scene_info
    
    
    
