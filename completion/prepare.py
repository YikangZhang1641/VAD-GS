"""Offline native LiDAR and SAM 2.1 preprocessing for a converted Waymo sequence."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from .native import sparse_depth


def tracks(root, cameras, frames):
    visible = json.loads((root / "track/track_camera_vis.json").read_text())
    boxes = defaultdict(dict)
    for line in (root / "track/track_info.txt").read_text().splitlines()[1:]:
        row = line.split()
        if not row or row[2] in ("sign", "misc"):
            continue
        f, j = int(row[0]), int(row[1])
        if f in frames and set(cameras).intersection(visible[str(j)][str(f)]):
            boxes[j][f] = np.array(row[4:11], float)
    poses = {f: np.loadtxt(root / f"ego_pose/{f:06d}.txt") for f in frames}
    result = defaultdict(dict)
    for j, seq in boxes.items():
        xyz = np.array([(poses[f] @ np.r_[seq[f][3:6], 1.0])[:3] for f in sorted(seq)])
        # Match the native Waymo reader's moving-track test.
        if (xyz.std(axis=0) > 0.5).any() or np.linalg.norm(xyz[0] - xyz[-1]) > 2:
            if not 0 <= j < 255:
                raise ValueError("SAM masks require track IDs in 0..254")
            for f, r in seq.items():
                # Test motion on the union of visible timestamps, just like the reader.
                for camera in cameras:
                    if camera in visible[str(j)][str(f)]:
                        result[f, camera][j] = r
    return result


def project_box(r, C, K, size):
    c, s = np.cos(r[6]), np.sin(r[6])
    p = np.array(list(itertools.product([-0.5, 0.5], repeat=3))) * r[:3][::-1]
    xyz = p @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + r[3:6]
    proj = (xyz - C[:3, 3]) @ C[:3, :3] @ K.T
    if proj[:, 2].max() <= 0:
        return None
    uv = proj[:, :2] / proj[:, 2:].clip(0.01)
    l, t = uv.min(0).clip([0, 0], np.array(size) - 1)
    u, b = uv.max(0).clip([0, 0], np.array(size) - 1)
    if u <= l or b <= t:
        return None
    return proj[:, 2].mean(), np.array([l, t, u, b])


def segment(image, boxes, C, K, auto, predictor):
    bg = np.zeros(image.shape[:2], np.uint8)
    masks = auto.generate(image)
    if len(masks) >= 254:
        raise ValueError("Too many SAM regions for the 8-bit PM labels")
    for k, m in enumerate(sorted(masks, key=lambda r: -r["area"]), 1):
        bg[m["segmentation"]] = k
    ids = np.full((*bg.shape, 3), 255, np.uint8)
    projected = [(j, project_box(r, C, K, image.shape[1::-1])) for j, r in boxes.items()]
    visible = [(j, v) for j, v in projected if v is not None]
    if visible:
        predictor.set_image(image)
    for j, (_, box) in sorted(visible, key=lambda e: -e[1][0]):
        seg, _, _ = predictor.predict(box=box, multimask_output=False)
        l, t, r, b = box.astype(int)
        inside = seg[0, t : b + 1, l : r + 1] > 0
        ids[t : b + 1, l : r + 1, 2][inside] = j
    return bg, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="completion/waymo.yaml")
    parser.add_argument("--sam-checkpoint", type=Path)
    parser.add_argument("--sam-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--only", choices=["lidar", "masks", "both"], default="both")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(cfg.get("workspace", ".")) / cfg["source_path"]
    data = cfg["data"]
    cameras = data["cameras"]
    if not cameras or len(set(cameras)) != len(cameras):
        parser.error("data.cameras must contain distinct Waymo camera IDs")
    start, end = data["selected_frames"]
    frames = range(start, end + 1)
    extrinsics = {c: np.loadtxt(root / f"extrinsics/{c}.txt") for c in cameras}
    if args.only != "lidar":
        if not args.sam_checkpoint:
            parser.error("--sam-checkpoint is required for masks")
        if data.get("sam_id_map"):
            parser.error("Generated IDs are track IDs. Set data.sam_id_map to [].")
        import torch
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        net = build_sam2(
            args.sam_config, str(args.sam_checkpoint), device="cuda", apply_postprocessing=False
        )
        auto = SAM2AutomaticMaskGenerator(
            net, points_per_side=32, points_per_batch=32, crop_n_layers=0
        )
        predictor = SAM2ImagePredictor(net)
        boxes = tracks(root, cameras, frames)
        intrinsics = {}
        for cam in cameras:
            fx, fy, cx, cy = np.loadtxt(root / f"intrinsics/{cam}.txt")[:4]
            intrinsics[cam] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    if args.only != "masks":
        with np.load(root / "pointcloud.npz", allow_pickle=True) as f:
            cloud = f["pointcloud"].item()
            projection = f["camera_projection"].item()

    def save(folder, name, values):
        path = root / folder / name
        path.parent.mkdir(exist_ok=True)
        if path.exists() and not args.overwrite:
            print("Kept existing", path)
            return
        if path.suffix == ".npy":
            np.save(path, values)
        else:
            Image.fromarray(values).save(path)

    for f, cam in itertools.product(frames, cameras):
        C = extrinsics[cam]
        name = f"{f:06d}_{cam}"
        with Image.open(root / "images" / (name + ".png")) as image:
            if args.only != "masks":
                depth = sparse_depth(cloud[f], projection[f], C, cam, image.size)
                save("lidar_depth", name + ".npy", depth)
            if args.only != "lidar":
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    bg, ids = segment(
                        np.array(image.convert("RGB")), boxes[f, cam], C, intrinsics[cam], auto, predictor
                    )
                save("sam_masks", name + ".png", ids)
                save("sam_bkgd_masks", name + ".png", bg)
                save("dynamic_mask", name + ".png", ((ids[:, :, 2] != 255) * 255).astype("uint8"))


if __name__ == "__main__":
    main()
