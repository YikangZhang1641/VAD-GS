"""Keep HUGSIM test timestamps out of the completion cameras and COLMAP."""
import argparse
import re
from pathlib import Path

from .prepare import split


def verify_names(names, n):
    if sorted(names) != sorted(f'cam_{c}/{i:06d}.png' for i in split(n)[0] for c in range(3)):
        raise ValueError('COLMAP view names do not match HUGSIM training views')


def configure(src, path, n, steps=30000):
    from ..bezier.views import configure as common
    cfg = common(src, path, n, steps)
    cfg.data.update(dict(cameras=[0, 1, 2], split_test=5, vggt_predictions='predictions_train.npz'))
    return cfg


def check(path, n):
    d = path/'colmap'
    verify_names([line.split()[1] for line in (d/'id_names.txt').read_text().splitlines()], n)
    pts = d/'triangulated/sparse/model/points3D.bin'
    if not pts.is_file() or pts.stat().st_size <= 8:
        raise FileNotFoundError(pts)


def read_info(cfg, n):
    from _vadgs.lib.datasets.waymo_full_readers import readWaymoFullInfo
    from _vadgs.lib.utils.waymo_utils import generate_dataparser_outputs
    from ..bezier.views import bind
    check(Path(cfg.model_path), n)
    parse = bind(generate_dataparser_outputs, get_val_frames=split)
    read = bind(readWaymoFullInfo, get_val_frames=split, generate_dataparser_outputs=parse)
    info = read(cfg.source_path, **cfg.data)
    for cams, frames in zip([info.train_cameras, info.test_cameras], split(n)):
        if sorted(v.uid for v in cams) != [3*i+c for i in frames for c in range(3)]:
            raise ValueError('Unexpected camera order')
    return info


def triangulate(src, folder, n):
    from _vadgs.colmap_waymo_full import run_colmap_waymo
    from _vadgs.lib.utils.waymo_utils import load_camera_info
    from ..bezier.views import bind
    folder = folder.resolve()
    if not re.fullmatch('[a-zA-Z0-9_./-]+', str(folder)) or folder == Path('/'):
        raise ValueError(folder)
    folder.mkdir(parents=True, exist_ok=True)
    configure(src, folder, n)
    if not (folder/'colmap').exists():
        k, ext, _, poses = load_camera_info(src)
        pairs = [(i,c) for i in range(n) for c in range(3)]
        inputs = dict(cams=[c for i,c in pairs], frames_idx=[i for i,c in pairs],
                      ixts=[k[c] for i,c in pairs], c2ws=[poses[c,i] @ ext[c] for i,c in pairs],
                      image_filenames=[str(src/f'images/{i:06d}_{c}.png') for i,c in pairs])
        bind(run_colmap_waymo, get_val_frames=split)(inputs)
    check(folder, n)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('src', type=Path)
    p.add_argument('folder', type=Path)
    p.add_argument('--n', type=int, default=60)
    triangulate(**vars(p.parse_args()))
