"""Make a new paired input directory from a trusted, pre-sliced Waymo sequence."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def centers(path):
    result = {}
    for line in path.read_text().splitlines()[1:]:
        r = line.split()
        if r and r[2] == "vehicle":
            result.setdefault(int(r[1]), {})[int(r[0])] = np.asarray(r[7:10], float)
    return result


def match_tracks(source, target, ids):
    """SAM's CasTrack IDs must be translated to Waymo annotation IDs."""
    mapping = {}
    for key in sorted(ids):
        scores = []
        for tgt, positions in target.items():
            common = source[key].keys() & positions.keys()
            if common:
                distances = [np.linalg.norm(np.subtract(source[key][t], positions[t])) for t in common]
                scores.append((float(np.median(distances)), tgt))
        scores.sort()
        if (
            not scores
            or scores[0][0] > 1.5
            or scores[0][1] in mapping.values()
            or scores[0][1] >= 255
            or (len(scores) > 1 and scores[1][0] - scores[0][0] < 0.5)
        ):
            raise ValueError(f"Ambiguous CasTrack instance {key}: {scores[:3]}")
        mapping[key] = scores[0][1]
    return mapping


def masks(bgr, mapping):
    # VAD stores potentially overlapping IDs in BGR channels. BézierGS
    # expects a disjoint instance map with zero reserved for the background.
    seg = np.zeros(bgr.shape[:2], np.uint8)
    vad = np.full_like(bgr, 255)
    for i, key in enumerate(sorted(mapping), 1):
        match = bgr == key
        vad[match] = mapping[key]
        seg[match.any(axis=2) & (seg == 0)] = i
    if not np.array_equal(vad == 255, bgr == 255):
        raise ValueError("Unmapped SAM track")
    return seg, vad


def waymo_ids(tracks, ids):
    unknown = {i for i in ids if i not in tracks or not 0 <= i < 255}
    if unknown:
        raise ValueError(f"Unknown Waymo vehicle IDs: {sorted(unknown)}")
    return {i: i for i in sorted(ids)}


def prepare(src, dst, count, sam_ids="castrack"):
    src = src.resolve()
    if len(list((src / "images").glob("*.png"))) != count * 5:
        raise ValueError("Slice the sequence first, including all five camera paths")

    def read(i):
        p = src / f"sam_masks/{i:06d}_0.png"
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(p)
        return img

    ids = set()
    for i in range(count):
        ids.update(np.unique(read(i)).tolist())
    target = centers(src / "track/track_info.txt")
    if sam_ids == "waymo":
        mapping = waymo_ids(target, ids - {255})
    elif sam_ids == "castrack":
        mapping = match_tracks(centers(src / "track/track_info_castrack.txt"), target, ids - {255})
    else:
        raise ValueError(f"Unsupported SAM ID type: {sam_ids}")
    dst.mkdir(parents=True, exist_ok=False)
    for name in (
        "images",
        "intrinsics",
        "extrinsics",
        "ego_pose",
        "track",
        "pointcloud.npz",
        "timestamps.json",
        "dynamic_mask",
        "lidar_depth",
        "sam_bkgd_masks",
        "normal_img",
        "depth_v2",
        "predictions_train.npz",
    ):
        if (src / name).exists():
            (dst / name).symlink_to(src / name)
    for name in ("sky_mask", "seg_npy", "sam_masks"):
        (dst / name).mkdir()
    for i in range(count):
        name = f"{i:06d}_0"
        for part in ("images", "sky_mask", "normal_img", "depth_v2", "sam_bkgd_masks"):
            if not (src / part / (name + ".png")).is_file():
                raise FileNotFoundError(f"{part}/{name}.png")
        for stem in (name, f"{i:03d}_0"):
            (dst / f"sky_mask/{stem}.png").symlink_to(src / f"sky_mask/{name}.png")
        seg, labels = masks(read(i), mapping)
        np.save(dst / f"seg_npy/{name}.npy", seg)
        if not cv2.imwrite(str(dst / f"sam_masks/{name}.png"), labels):
            raise IOError(name)
    meta = dict(source=str(src), frames=count, sam_ids=sam_ids)
    meta[sam_ids + "_to_waymo"] = mapping
    (dst / "mapping.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--sam-ids", choices=("castrack", "waymo"), default="castrack")
    args = ap.parse_args()
    prepare(args.source, args.target, args.frames, args.sam_ids)
