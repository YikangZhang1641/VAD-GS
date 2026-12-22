"""Bridge already decoded Waymo measurements to HUGSIM's official loader."""
import argparse
import json
import os
from pathlib import Path
from textwrap import dedent

import numpy as np
from scipy.spatial.transform import Rotation as SCR

from ..build import checked
from . import REVISION


def split(n, *args, **kwargs):
    return [i for i in range(n) if i % 5 != 4], list(range(4, n, 5))


def loader(host):
    return checked(host/'data/waymo/load.py',
                   'b046c990f06439ad1881a885b9ff189a0d066b07532b447dfa44e08ad00dccc8',
                   REVISION)


def metadata(host, src, out, n):
    code = loader(host)
    ns = dict(np=np, os=os, json=json, SCR=SCR, save_dir=str(out), cams=[1, 2, 3],
              c2ws={}, dynamics={}, vehicles={}, extr={}, ego_poses={}, intr={}, imsize={})
    exec(code[code.index('opengl2waymo ='):code.index('def get_opts')], ns)
    exec(code[code.index('def roty_matrix'):code.index('camera_names_dict')], ns)
    ts = json.loads((src/'timestamps.json').read_text())['FRAME']
    ns['timestamps'] = [ts[f'{i:06d}'] - ts['000000'] for i in range(n)]
    for c in range(3):
        ext = np.loadtxt(src/f'extrinsics/{c}.txt') @ np.linalg.inv(ns['opengl2waymo'])
        ns['extr'][c+1] = [ext] * n
        ns['ego_poses'][c+1] = [np.loadtxt(src/f'ego_pose/{i:06d}_{c}.txt') for i in range(n)]
        K = np.eye(4)
        K[0, 0], K[1, 1], K[0, 2], K[1, 2] = np.loadtxt(src/f'intrinsics/{c}.txt').ravel()[:4]/2
        ns['intr'][c+1] = [K] * n
        ns['imsize'][c+1] = [(640, 960)] * n
    poses = [np.loadtxt(src/f'ego_pose/{i:06d}.txt') for i in range(n)]
    for row in (src/'track/track_info.txt').read_text().splitlines()[1:]:
        fid, tid, cls, _, *box = row.split()
        i = int(fid)
        if i >= n or cls.lower() not in ('vehicle', 'pedestrian', 'cyclist'):
            continue
        h, w, length, x, y, z, yaw = map(float, box[:7])
        p = poses[i] @ [x, y, z-h/2, 1]
        v = ns['vehicles'].setdefault(int(tid), dict(rt=[], frame=[], timestamp=[]))
        v['rt'].append(np.array([*p[:3], length, h, w, -yaw-np.pi/2]))
        v['frame'].append(i)
        v['timestamp'].append(ns['timestamps'][i])
    exec(dedent(code[code.index('    # normalize poses'):]), ns)
    ids = {id(v): k for k, v in ns['vehicles'].items()}
    mapping = {j: ids[id(ns['dynamics'][j])] for j in ns['verts']}
    (out/'track_map.json').write_text(json.dumps(mapping, indent=2))
    return ns['meta_data'], mapping


def first_scan(src):
    if (src/'height.npy').is_file():
        return np.load(src/'height.npy')[:, :3]
    with np.load(src/'pointcloud.npz', allow_pickle=True) as cloud:
        return cloud['pointcloud'].item()[0][:, :3]


def prepare(host, src, out, n):
    import cv2
    import open3d as o3d
    from types import SimpleNamespace
    out.mkdir(exist_ok=True, parents=True)
    data, mapping = metadata(host, src, out, n)
    print(len(data['frames']), 'views, tracks', mapping)
    code = loader(host)
    o3d.utility.random.seed(0)
    ns = dict(np=np, os=os, json=json, o3d=o3d, args=SimpleNamespace(outpath=str(out)),
              lidar_points=first_scan(src),
              all_campose={1: np.loadtxt(src/'extrinsics/0.txt')})
    a = code.index('        ground_mask =')
    b = code.index('        # camera calib', a)
    c = code.index('        front_cam_t =', b)
    exec(dedent(code[a:b]+code[c:code.index('        break', c)]), ns)
    print(ns['front_cam_info'])
    for cam in range(3):
        d = out/f'images/cam_{cam+1}'
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img = cv2.imread(str(src/f'images/{i:06d}_{cam}.png'))
            if img is None or img.shape[:2] != (1280, 1920):
                raise ValueError((i, cam))
            if not cv2.imwrite(str(d/f'{i:06d}.png'), cv2.resize(img, (960, 640))):
                raise IOError(d)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('host', 'src', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--n', type=int, default=60)
    prepare(**vars(parser.parse_args()))
