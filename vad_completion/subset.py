"""Prepare a contiguous clip of a trusted Waymo scene with selected camera priors."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np


def subset(source: Path, target: Path, frames=60, start=0, guidance_cameras=(0,)):
    if frames < 1 or start < 0:
        raise ValueError("frames must be positive and start must be nonnegative")
    window = range(start, start + frames)
    suffixes = tuple(f"_{i}" for i in guidance_cameras)
    for i in window:
        for cam in range(5):
            f = source / "images" / f"{i:06d}_{cam}.png"
            if not f.is_file():
                raise FileNotFoundError(f)
    target.mkdir(parents=True, exist_ok=False)
    for name in ("extrinsics", "intrinsics"):
        shutil.copytree(source / name, target / name)
    for name in ("images", "ego_pose", "lidar_depth", "sky_mask", "normal_img", "dynamic_mask",
                 "dynamic_mask_15", "depth_v2", "sam_masks", "sam_bkgd_masks"):
        if not (source / name).is_dir():
            continue
        (target / name).mkdir()
        for f in (source / name).iterdir():
            if not f.is_file() or not f.name[:6].isdigit() or int(f.name[:6]) not in window:
                continue
            if name in ("images", "ego_pose") or f.stem.endswith(suffixes):
                local_name = f"{int(f.name[:6])-start:06d}{f.name[6:]}"
                shutil.copyfile(f, target / name / local_name)

    def crop_json(path):
        data = json.loads(path.read_bytes())
        # Timestamps use six digits, visibility uses unpadded decimal keys.
        def local(i):
            return str(int(i) - start).zfill(len(i) if i.startswith("0") else 1)

        cropped = {k: {local(i): v for i, v in group.items() if int(i) in window} for k, group in data.items()}
        (target / path.relative_to(source)).write_text(json.dumps(cropped), encoding="utf8")

    crop_json(source / "timestamps.json")
    (target / "track").mkdir()
    for f in (source / "track").iterdir():
        out = target / "track" / f.name
        if f.suffix == ".txt":
            lines = f.read_text(encoding="utf8").splitlines(keepends=True)
            rows = []
            for row in lines[1:]:
                if row.strip() and int(row.split()[0]) in window:
                    key = row.split()[0]
                    rows.append(row.replace(key, str(int(key) - start), 1) if start else row)
            out.write_bytes((lines[0] + "".join(rows)).encode())
        elif f.suffix == ".json" and "camera_vis" in f.name:
            crop_json(f)
        elif f.suffix == ".json":
            shutil.copyfile(f, out)
    # The native Waymo format stores a pickled dict for each array. Only use trusted inputs.
    arrays = {}
    with np.load(source / "pointcloud.npz", allow_pickle=True) as points:
        for name in points.files:
            mapping = points[name].item()
            arrays[name] = {i - start: mapping[i] for i in window}
    np.savez(target / "pointcloud.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--guidance-cameras", nargs="+", type=int, choices=range(5), default=[0])
    args = parser.parse_args()
    subset(args.source, args.target, args.frames, args.start, args.guidance_cameras)
