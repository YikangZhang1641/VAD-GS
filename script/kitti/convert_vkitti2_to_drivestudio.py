"""Convert VKITTI2 to the existing KITTI/DriveStudio reader layout.

Official depth is camera-Z in centimeters; instance pixels store trackID + 1.
https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def kitti_ray_mask(points, camera_from_velo, real_k, real_size, virtual_k, valid):
    """Transfer KITTI scan directions to the virtual camera, retaining virtual depth only."""
    xyz = points @ camera_from_velo[:3, :3].T + camera_from_velo[:3, 3]
    xyz = xyz[np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > .1)]
    rays = xyz[:, :2] / xyz[:, 2:]
    uv = rays @ real_k[:2, :2].T + real_k[:2, 2]
    rays = rays[((uv >= 0) & (uv < real_size)).all(axis=1)]
    uv = np.floor(rays @ virtual_k[:2, :2].T + virtual_k[:2, 2]).astype(np.int64)
    u, v = uv[((uv >= 0) & (uv < valid.shape[::-1])).all(axis=1)].T
    mask = np.zeros_like(valid)
    mask[v, u] = valid[v, u]
    return mask


def convert(args):
    source, output = args.source.resolve(), args.output.resolve()
    intrinsic_rows = np.loadtxt(source / 'intrinsic.txt', skiprows=1)
    extrinsic_rows = np.loadtxt(source / 'extrinsic.txt', skiprows=1)
    poses = np.loadtxt(source / 'pose.txt', skiprows=1)
    classes = {int(row.split()[0]): row.split()[1]
               for row in (source / 'info.txt').read_text().splitlines()[1:]}
    cameras = (0, 1)
    frame_count = int(extrinsic_rows[:, 0].max()) + 1
    c2w = np.empty((frame_count, 2, 4, 4), dtype=np.float64)
    for row in extrinsic_rows:
        c2w[int(row[0]), int(row[1])] = np.linalg.inv(row[2:].reshape(4, 4))
    # Canonical ego: forward/left/up. Camera: right/down/forward.
    ego_to_camera = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=float)
    basis = np.eye(4)
    basis[:3, :3] = ego_to_camera
    world_to_start = np.linalg.inv(c2w[0, 0] @ basis)
    ego = world_to_start @ c2w[:, 0] @ basis
    extrinsics = np.linalg.inv(ego[0]) @ world_to_start @ c2w[0]
    # Text exports round world translations; the stereo residual is <0.2 mm.
    np.testing.assert_allclose(ego @ extrinsics[1], world_to_start @ c2w[:, 1], atol=2e-4)
    intrinsics = []
    for cam in cameras:
        values = intrinsic_rows[intrinsic_rows[:, 1] == cam, 2:]
        np.testing.assert_allclose(values, np.broadcast_to(values[0], values.shape), atol=1e-5)
        fx, fy, cx, cy = values[0]
        intrinsics.append(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]))
    for name in ('images', 'ego_pose', 'intrinsics', 'extrinsics', 'instances', 'lidar_depth',
                 'sky_masks', 'sam_masks', 'dynamic_masks/all', 'dynamic_masks/vehicle', 'dynamic_masks/human'):
        (output / name).mkdir(parents=True, exist_ok=True)
    for frame in range(frame_count):
        np.savetxt(output / 'ego_pose' / f'{frame:03d}.txt', ego[frame])
    for cam in cameras:
        k = intrinsics[cam]
        np.savetxt(output / 'intrinsics' / f'{cam}.txt', np.r_[k[0, 0], k[1, 1], k[0, 2], k[1, 2], np.zeros(5)])
        np.savetxt(output / 'extrinsics' / f'{cam}.txt', extrinsics[cam])
    instances = {}
    frame_instances = {str(frame): [] for frame in range(frame_count)}
    # Both cameras annotate the same world-space object, so consume camera 0 once.
    for row in poses[poses[:, 1] == 0]:
        frame, track = int(row[0]), int(row[2])
        width, height, length = row[4:7]
        yaw, pitch, roll = row[10:13]
        cy, sy = np.cos(yaw), np.sin(yaw)
        cx, sx = np.cos(pitch), np.sin(pitch)
        cz, sz = np.cos(roll), np.sin(roll)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        rotation = ry @ rx @ rz
        pose = np.eye(4)
        pose[:3, :3] = rotation @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        pose[:3, 3] = row[7:10] + rotation @ np.array([0, -height / 2, 0])
        pose = world_to_start @ pose
        key = str(track)
        if key not in instances:
            instances[key] = dict(id=track, class_name=classes[track],
                                  frame_annotations=dict(frame_idx=[], obj_to_world=[], box_size=[]))
        item = instances[key]['frame_annotations']
        item['frame_idx'].append(frame)
        item['obj_to_world'].append(pose.tolist())
        item['box_size'].append([length, width, height])
        frame_instances[str(frame)].append(track)
    moving = []
    for key, obj in instances.items():
        item = obj['frame_annotations']
        xyz = np.array([np.array(p)[:3, 3] for f, p in zip(item['frame_idx'], item['obj_to_world'])
                        if args.first_frame <= f <= args.last_frame])
        if len(xyz) and (np.any(xyz.std(axis=0) > .5) or np.linalg.norm(xyz[-1] - xyz[0]) > 2):
            moving.append(int(key))
    for name, values in [('instances_info', instances), ('frame_instances', frame_instances)]:
        (output / 'instances' / (name + '.json')).write_text(json.dumps(values, indent=2))
    timestamps = {f'{frame:03d}': frame / 10. for frame in range(frame_count)}
    (output / 'timestamps.json').write_text(json.dumps({'FRAME': timestamps, '0': timestamps, '1': timestamps}))
    if args.kitti_rays:
        (output / 'lidar_depth_sparse').mkdir(exist_ok=True)
        ray_cameras = []
        for cam in cameras:
            fx, fy, cx, cy = np.loadtxt(args.kitti_rays / 'intrinsics' / f'{cam}.txt')[:4]
            real_k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
            real_ext = np.loadtxt(args.kitti_rays / 'extrinsics' / f'{cam}.txt')
            with Image.open(args.kitti_rays / 'images' / f'{args.first_frame:03d}_{cam}.png') as image:
                ray_cameras.append((np.linalg.inv(real_ext), real_k, image.size))
    pointcloud, projections = {}, {}
    for frame in range(args.first_frame, args.last_frame + 1):
        if args.kitti_rays:
            scan = np.fromfile(args.kitti_rays / 'lidar' / f'{frame:03d}.bin', dtype=np.float32).reshape(-1, 4)
        xyz_ego = []
        depths, valid_maps = [], []
        for cam in cameras:
            stem = f'{frame:03d}_{cam}'
            rgb = source / f'frames/rgb/Camera_{cam}/rgb_{frame:05d}.jpg'
            with Image.open(rgb) as image:
                image.convert('RGB').save(output / 'images' / (stem + '.png'))
            semantic = np.asarray(Image.open(source / f'frames/classSegmentation/Camera_{cam}/classgt_{frame:05d}.png').convert('RGB'))
            sky = np.all(semantic == [90, 200, 255], axis=-1)
            cv2.imwrite(str(output / 'sky_masks' / (stem + '.png')), sky.astype(np.uint8) * 255)
            raw_depth = cv2.imread(str(source / f'frames/depth/Camera_{cam}/depth_{frame:05d}.png'), cv2.IMREAD_UNCHANGED)
            depth = raw_depth.astype(np.float32) * .01
            valid = (raw_depth > 0) & (raw_depth < 65535) & ~sky
            np.save(output / 'lidar_depth' / (stem + '.npy'), dict(mask=valid, value=depth[valid]))
            depths.append(depth)
            valid_maps.append(valid)
            instance = np.asarray(Image.open(source / f'frames/instanceSegmentation/Camera_{cam}/instancegt_{frame:05d}.png'))
            if instance.ndim != 2:
                raise ValueError('Expected official indexed instance PNG')
            actors = np.full((*instance.shape, 3), 255, dtype=np.uint8)
            for track in moving:
                if track >= 255:
                    raise ValueError('Actor IDs must fit the existing uint8 mask format')
                actors[instance == track + 1, 0] = track
            dynamic = np.any(actors != 255, axis=-1)
            cv2.imwrite(str(output / 'sam_masks' / (stem + '.png')), actors)
            for name in ['all', 'vehicle', 'human']:
                mask = np.zeros_like(dynamic) if name == 'human' else dynamic
                cv2.imwrite(str(output / 'dynamic_masks' / name / (stem + '.png')), mask.astype(np.uint8) * 255)
            if args.kitti_rays:
                sample = kitti_ray_mask(scan[:, :3], *ray_cameras[cam], intrinsics[cam], valid)
                np.save(output / 'lidar_depth_sparse' / (stem + '.npy'), dict(mask=sample, value=depth[sample]))
                v, u = np.nonzero(sample)
            else:
                v, u = np.nonzero(valid[::args.pixel_stride, ::args.pixel_stride])
                v, u = v * args.pixel_stride, u * args.pixel_stride
            z = depth[v, u]
            camera_xyz = np.column_stack((u, v, np.ones_like(u))) @ np.linalg.inv(intrinsics[cam]).T * z[:, None]
            points = camera_xyz @ extrinsics[cam][:3, :3].T + extrinsics[cam][:3, 3]
            xyz_ego.append(points.astype(np.float32))
        points = np.concatenate(xyz_ego)
        projection = np.full((len(points), 6), -1, dtype=np.int16)
        for cam in cameras:
            camera = (points - extrinsics[cam][:3, 3]) @ extrinsics[cam][:3, :3]
            projected = camera @ intrinsics[cam].T
            uv = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-8)
            xy = np.rint(uv).astype(np.int64)
            h, w = depths[cam].shape
            good = (camera[:, 2] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
            ids = np.flatnonzero(good)
            u, v = xy[ids].T
            difference = np.abs(camera[ids, 2] - depths[cam][v, u])
            visible = valid_maps[cam][v, u] & (difference < np.maximum(.05, .02 * depths[cam][v, u]))
            ids = ids[visible]
            projection[ids, 3 * cam:3 * cam + 3] = np.column_stack((np.full(len(ids), cam), xy[ids])).astype(np.int16)
        pointcloud[frame], projections[frame] = points, projection
        if frame % 20 == 0:
            print(f'Converted {frame}: {len(points)} depth samples; moving actors={moving}', flush=True)
    np.savez_compressed(output / 'pointcloud.npz', pointcloud=pointcloud, camera_projection=projections)
    report = dict(dataset='VKITTI2', source=str(source), frames=[args.first_frame, args.last_frame],
                  cameras=[0, 1], depth='official camera-Z, uint16 centimeters -> float32 meters',
                  pointcloud_sampling_pixel_stride=None if args.kitti_rays else args.pixel_stride,
                  kitti_rays=str(args.kitti_rays) if args.kitti_rays else None, moving_actors=moving,
                  coordinate_frame='first left camera, ego forward/left/up',
                  masks='official sky and moving instance masks; SAM background generated separately',
                  reference='https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/')
    (output / 'conversion.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--first-frame', type=int, default=0)
    parser.add_argument('--last-frame', type=int, default=237)
    parser.add_argument('--pixel-stride', type=int, default=4)
    parser.add_argument('--kitti-rays', type=Path, help='Processed KITTI-MOT sequence for sparse initialization and supervision')
    arguments = parser.parse_args()
    if arguments.pixel_stride < 1:
        parser.error('--pixel-stride must be positive')
    convert(arguments)
