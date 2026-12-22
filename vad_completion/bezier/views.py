"""Bind VAD-GS to the exact Waymo NVS split and metric camera coordinate frame."""

import argparse
import os
from pathlib import Path
import re
from types import FunctionType

import torch
import torch.nn.functional as F


def split(n, **_):
    from _vadgs.lib.utils.data_utils import get_val_frames

    return get_val_frames(n, None, None, split_setting="nvs-75")


def validate_ids(ids, n):
    if sorted(ids) != split(n)[0]:
        raise ValueError("Training IDs differ from the host Waymo holdout")


def bind(func, **bindings):
    return FunctionType(func.__code__, dict(func.__globals__, **bindings), func.__name__, func.__defaults__)


def configure(src, folder, n, iterations=30000):
    import yaml
    from addict import Dict
    import _vadgs
    from _vadgs.lib.config import cfg

    options = Dict(
        yaml.safe_load((Path(_vadgs.__file__).parent / "completion.yaml").read_text(encoding="utf8"))
    )
    cfg.source_path, cfg.model_path = str(src), str(folder)
    cfg.mode, cfg.debug = "train", False
    cfg.data, cfg.model, cfg.render, cfg.train, cfg.optim = (
        options.data,
        options.model,
        options.render,
        options.train,
        options.optim,
    )
    cfg.data.update(
        dict(
            selected_frames=[0, n - 1],
            cameras=[0],
            use_tracker=False,
            box_scale=1.0,
            filter_colmap=False,
            use_colmap_pose=False,
            max_image_width=960,
            sam_id_map=[],  # prepare.py has already converted SAM IDs to Waymo tracks.
            vggt_predictions=os.environ.get("BEZIER_VGGT", options.data.vggt_predictions),
        )
    )
    cfg.train.iterations = iterations
    return cfg


def check_colmap(folder, n):
    ids = [
        int(Path(line.split()[1]).stem)
        for line in (folder / "colmap/id_names.txt").read_text().splitlines()
    ]
    validate_ids(ids, n)
    p = folder / "colmap/triangulated/sparse/model/points3D.bin"
    if not p.is_file() or p.stat().st_size <= 8:
        raise FileNotFoundError(p)


def read_info(cfg, n):
    from _vadgs.lib.datasets.waymo_full_readers import readWaymoFullInfo
    from _vadgs.lib.utils.waymo_utils import generate_dataparser_outputs

    check_colmap(Path(cfg.model_path), n)
    parse = bind(generate_dataparser_outputs, get_val_frames=split)
    read = bind(readWaymoFullInfo, get_val_frames=split, generate_dataparser_outputs=parse)
    info = read(cfg.source_path, **cfg.data)
    validate_ids([v.uid for v in info.train_cameras], n)
    return info


def prepare_visibility(src, folder, n):
    from _vadgs.colmap_waymo_full import run_colmap_waymo
    from _vadgs.lib.utils.waymo_utils import load_camera_info

    if not re.fullmatch(r"[a-zA-Z0-9_./-]+", str(folder)) or folder == Path("/"):
        raise ValueError("Use a dedicated, shell-safe working directory for COLMAP")
    folder.mkdir(parents=True, exist_ok=True)
    cfg = configure(src, folder, n)
    if not (folder / "colmap").exists():
        # The official COLMAP script removes only its temporary images in this new folder.
        k, ext, _, poses = load_camera_info(src)
        inputs = dict(
            cams=[0] * n,
            frames_idx=list(range(n)),
            ixts=[k[0]] * n,
            c2ws=poses[0] @ ext[0],
            image_filenames=[str(src / f"images/{i:06d}_0.png") for i in range(n)],
        )
        bind(run_colmap_waymo, get_val_frames=split)(inputs)
    info = read_info(cfg, n)
    print(
        "Visibility ready", len(info.train_cameras), len(info.test_cameras), list(info.metadata["obj_meta"])
    )


class Basis:
    """h = s R w + t, with the VAD w frame in metres and the PCA h frame in host units."""

    def __init__(self, cameras, host_cameras, scale):
        self.scale = float(scale)
        if self.scale <= 0:
            raise ValueError("Invalid PCA scale")
        self.R = host_cameras[0, :3, :3] @ cameras[0, :3, :3].T
        self.t = host_cameras[0, :3, 3] - self.scale * (self.R @ cameras[0, :3, 3])
        if not torch.allclose(
            self.R @ cameras[:, :3, :3], host_cameras[:, :3, :3], atol=2e-5, rtol=0
        ) or not torch.allclose(self.host(cameras[:, :3, 3]), host_cameras[:, :3, 3], atol=2e-5, rtol=0):
            raise ValueError("Camera transforms do not share one PCA similarity")

    def host(self, x):
        return (x @ self.R.T) * self.scale + self.t

    def world(self, x):
        return (x - self.t) @ self.R / self.scale


def convert(render, scale):
    # VAD's active.cache performs its own single division by alpha on a CPU copy.
    return dict(
        rgb=render["render"],
        acc=render["alpha"],
        depth=render["depth"] / scale,
        normals=F.normalize(render["feature"], dim=0),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--frames", type=int, default=60)
    a = p.parse_args()
    prepare_visibility(a.source.resolve(), a.folder.resolve(), a.frames)
