"""Convert a trusted, pre-sliced SG Waymo sequence for the DriveStudio one-camera loader."""

import argparse
import json
import math
from pathlib import Path
import cv2
import joblib
import numpy as np


def camera_extrinsic(opencv):
    # Undo SG's conversion. DriveStudio applies this basis once while loading.
    axis = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
    return opencv @ axis.T


def annotation(pose, values):
    h, w, l, x, y, z, yaw = values
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]])
    return pose @ local, [l, w, h]


def lidar_records(pts):
    # The input contains only ego-frame endpoints. The loader uses endpoint xyz
    # for OmniRe training. Origins default to ego, unused auxiliary fields to 0.
    if not np.isfinite(pts).all() or (np.linalg.norm(pts, axis=1) == 0).any():
        raise ValueError("Invalid LiDAR sample")
    scan = np.zeros((len(pts), 14), np.float32)
    scan[:, 3:6] = pts
    return scan


def prepare(src, dst, frames=60):
    src = src.resolve()
    dst.mkdir(parents=True, exist_ok=False)
    for folder in (
        'images',
        'sky_masks',
        'ego_pose',
        'extrinsics',
        'intrinsics',
        'lidar',
        'instances',
        'humanpose',
        'dynamic_masks/all',
        'dynamic_masks/human',
        'dynamic_masks/vehicle',
    ):
        (dst / folder).mkdir(parents=True, exist_ok=True)
    for c in range(5):
        name = f'{c}.txt'
        (dst / 'intrinsics' / name).symlink_to(src / 'intrinsics' / name)
        e = np.loadtxt(src / 'extrinsics' / name)
        np.savetxt(dst / 'extrinsics' / name, camera_extrinsic(e))
    poses = []
    with np.load(src / 'pointcloud.npz', allow_pickle=True) as f:
        points = f['pointcloud'].item()
    tracks = {}
    ids = {str(t): [] for t in range(frames)}
    for t in range(frames):
        pose_path = src / 'ego_pose' / f'{t:06d}.txt'
        pose = np.loadtxt(pose_path)
        poses.append(pose)
        (dst / 'ego_pose' / f'{t:03d}.txt').symlink_to(pose_path)
        if not np.allclose(pose, np.loadtxt(src / 'ego_pose' / f'{t:06d}_0.txt'), rtol=0, atol=1e-5):
            raise ValueError("Different camera and scan timestamps need a separate pose mapping")
        # PIL reads the file header. The .jpg link keeps the original PNG bytes.
        img = f'{t:06d}_0.png'
        (dst / 'images' / f'{t:03d}_0.jpg').symlink_to(src / 'images' / img)
        name = f'{t:03d}_0.png'
        (dst / 'sky_masks' / name).symlink_to(src / 'sky_mask' / img)
        mask = cv2.imread(str(src / 'sam_masks' / img))
        vehicle = np.any(mask != 255, axis=2).astype(np.uint8) * 255
        for label, m in [('all', vehicle), ('vehicle', vehicle), ('human', np.zeros_like(vehicle))]:
            if not cv2.imwrite(str(dst / 'dynamic_masks' / label / name), m):
                raise IOError(name)
        lidar_records(points[t]).tofile(dst / 'lidar' / f'{t:03d}.bin')
    for line in (src / 'track/track_info_castrack.txt').read_text().splitlines()[1:]:
        row = line.split()
        if not row or int(row[0]) >= frames:
            continue
        t, k = int(row[0]), int(row[1])
        if row[2] != 'vehicle':
            raise ValueError('This converter expects the vehicle-only CasTrack sequence')
        mat, size = annotation(poses[t], map(float, row[4:11]))
        entry = tracks.setdefault(
            k,
            dict(
                id=k, class_name='Vehicle', frame_annotations=dict(frame_idx=[], obj_to_world=[], box_size=[])
            ),
        )['frame_annotations']
        entry['frame_idx'].append(t)
        entry['obj_to_world'].append(mat.tolist())
        entry['box_size'].append(size)
        ids[str(t)].append(k)
    if sorted(tracks) != list(range(len(tracks))):
        raise ValueError("DriveStudio needs contiguous instance IDs")
    for name, d in [('instances_info', tracks), ('frame_instances', ids)]:
        (dst / 'instances' / f'{name}.json').write_text(json.dumps(d))
    # CasTrack has no human tracks in this sequence. OmniRe drops empty node types.
    joblib.dump({}, dst / 'humanpose/smpl.pkl')
    print("Converted", frames, "frames and", len(tracks), "vehicle tracks")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ['source', 'destination']:
        ap.add_argument(key, type=Path)
    ap.add_argument('--frames', type=int, default=60, help='Number of frames, starting from frame zero')
    args = ap.parse_args()
    if args.frames < 1:
        ap.error('--frames must be positive')
    prepare(args.source, args.destination, args.frames)
