"""Export appended points as separate colored PLYs in their original coordinate systems."""
import argparse
import json
from pathlib import Path
import re

import numpy as np


def export(source: Path, target: Path):
    index = {}
    for path in sorted(source.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            name = str(data["model"].item())
            if not re.fullmatch(r"background|obj_[0-9]+", name):
                raise ValueError(f"Unsupported layer in {path}")
            xyz, rgb = data["xyz"], data["rgb"]
            if (not xyz.size or xyz.shape != (len(xyz), 3) or rgb.shape != xyz.shape
                    or not np.isfinite(xyz).all() or not np.isfinite(rgb).all()):
                raise ValueError(f"Invalid point or color in {path}")
            frame = "world" if name == "background" else "local"
            info = index.setdefault(name, dict(coordinates=frame, count=0, batches=[]))
            info["batches"].append(dict(file=path.name, offset=info["count"], count=len(xyz)))
            info["count"] += len(xyz)
    if not index:
        raise ValueError(f"No point batches in {source}")
    target.mkdir(parents=True, exist_ok=False)
    for name, info in index.items():
        with (target / f"{name}.ply").open("xb") as out:
            out.write(("ply\nformat binary_little_endian 1.0\n"
                       f"element vertex {info['count']}\n"
                       "property float x\nproperty float y\nproperty float z\n"
                       "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
            for batch in info["batches"]:
                points = np.empty(batch["count"], dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
                with np.load(source / batch["file"], allow_pickle=False) as data:
                    points["xyz"] = data["xyz"]
                    points["rgb"] = np.rint(np.clip(data["rgb"], 0, 1) * 255)
                points.tofile(out)
    (target / "index.json").write_text(json.dumps(index, indent=2), encoding="utf8")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("added_points", type=Path)
    parser.add_argument("new_directory", type=Path)
    args = parser.parse_args()
    for name, info in export(args.added_points, args.new_directory).items():
        print(name, info["count"], info["coordinates"])
