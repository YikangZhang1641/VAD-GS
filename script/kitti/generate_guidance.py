"""Generate SAM, DSINE, DA-v2 and MoGe guidance for converted KITTI-MOT.

Run from the VAD-GS root with the street-gaussian Python environment:
python script/kitti/generate_guidance.py --config configs/example/kitti_mot_0006.yaml
Each stage runs in a separate process; MoGe uses its configured Python environment.
Existing outputs are kept unless --overwrite is given. --output-dir and --limit
allow a small preview without writing into the converted dataset.

The example's isolated MoGe dependency can be installed with its Python:
python -m pip install --no-deps --target output/kitti_preprocess_dependencies \
    git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from script.generate_vggt_visibility import _load_config, _resolve_path


DIRECTORIES = {"sky": ("sky_masks",), "depth": ("depth_v2",),
               "normal": ("normal_img",), "sam": ("sam_masks", "sam_bkgd_masks")}


def select_inputs(source, data):
    first, last = map(int, data["selected_frames"])
    records = []
    for frame in range(first, last + 1):
        for camera in data["cameras"]:
            name = f"{frame:03d}_{camera}"
            image = source / "images" / f"{name}.png"
            if not image.is_file():
                raise FileNotFoundError(image)
            values = np.loadtxt(source / "intrinsics" / f"{camera}.txt").reshape(-1)
            intrinsic = np.array([[values[0], 0, values[2]],
                                  [0, values[1], values[3]], [0, 0, 1]], np.float32)
            records.append({"image": image, "name": name, "frame": frame,
                            "camera": int(camera), "intrinsic": intrinsic})
    return records


def actor_boxes(source, records, selected_frames):
    """Use the same selected-frame motion test as the training reader."""
    instances = json.loads((source / "instances/instances_info.json").read_text())
    first, last = selected_frames
    by_frame = {}
    for key, instance in instances.items():
        annotations = instance["frame_annotations"]
        selected = [(int(frame), np.asarray(pose).reshape(4, 4), np.asarray(size))
                    for frame, pose, size in zip(annotations["frame_idx"],
                                                annotations["obj_to_world"], annotations["box_size"])
                    if first <= int(frame) <= last]
        if not selected:
            continue
        positions = np.array([pose[:3, 3] for _, pose, _ in selected])
        if not (np.any(positions.std(axis=0) > 0.5)
                or np.linalg.norm(positions[-1] - positions[0]) > 2):
            continue
        track_id = int(key)
        if not 0 <= track_id < 255:
            raise ValueError(f"Actor ID {track_id} cannot be stored in sam_masks")
        for frame, pose, size in selected:
            by_frame.setdefault(frame, []).append((track_id, pose, size))

    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    for record in records:
        frame, camera = record["frame"], record["camera"]
        ego = np.loadtxt(source / "ego_pose" / f"{frame:03d}.txt")
        extrinsic = np.loadtxt(source / "extrinsics" / f"{camera}.txt")
        w2c = np.linalg.inv(ego @ extrinsic)
        with Image.open(record["image"]) as image:
            width, height = image.size
        boxes = []
        for track_id, pose, size in by_frame.get(frame, []):
            world = (signs * size / 2) @ pose[:3, :3].T + pose[:3, 3]
            corners = world @ w2c[:3, :3].T + w2c[:3, 3]
            near = 0.01
            vertices = list(corners[corners[:, 2] >= near])
            for i in range(8):
                for bit in (1, 2, 4):
                    j = i ^ bit
                    if i >= j:
                        continue
                    a, b = corners[i], corners[j]
                    if (a[2] >= near) != (b[2] >= near):
                        vertices.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
            if not vertices:
                continue
            projected = np.asarray(vertices) @ record["intrinsic"].T
            uv = projected[:, :2] / projected[:, 2:3]
            x0, y0 = np.maximum(uv.min(axis=0), 0)
            x1, y1 = np.minimum(uv.max(axis=0), [width - 1, height - 1])
            if x1 > x0 and y1 > y0:
                boxes.append((track_id, np.array([x0, y0, x1, y1], np.float32)))
        record["actor_boxes"] = boxes


def write_png(path, array):
    if not cv2.imwrite(str(path), array):
        raise OSError(f"Unable to write {path}")


def generate_sam(records, output, settings, device, overwrite):
    import torch
    from segment_anything import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry

    model = sam_model_registry[settings.get("model_type", "vit_h")](
        checkpoint=settings["checkpoint"]).to(device).eval()
    predictor = SamPredictor(model)
    generator = SamAutomaticMaskGenerator(model)
    threshold = float(settings.get("actor_score_threshold", 0.9))
    for index, record in enumerate(records, 1):
        image = cv2.cvtColor(cv2.imread(str(record["image"])), cv2.COLOR_BGR2RGB)
        actor_path = output / "sam_masks" / f"{record['name']}.png"
        background_path = output / "sam_bkgd_masks" / f"{record['name']}.png"
        with torch.inference_mode():
            if overwrite or not actor_path.is_file():
                actors = np.full(image.shape, 255, np.uint8)
                if record["actor_boxes"]:
                    predictor.set_image(image)
                for track_id, box in record["actor_boxes"]:
                    masks, scores, _ = predictor.predict(box=box[None], multimask_output=True)
                    best = int(np.argmax(scores))
                    if float(scores[best]) < threshold:
                        continue
                    mask = masks[best]
                    channel = next((c for c in range(3)
                                    if np.count_nonzero(actors[mask, c] != 255) < 10), None)
                    if channel is not None:
                        actors[mask, channel] = track_id
                write_png(actor_path, actors)
            if overwrite or not background_path.is_file():
                actors = cv2.imread(str(actor_path))
                dynamic = np.any(actors != 255, axis=-1)
                regions = np.zeros(image.shape[:2], np.int32)
                for label, annotation in enumerate(sorted(generator.generate(image),
                                                         key=lambda item: item["area"]), 1):
                    regions[annotation["segmentation"] & ~dynamic] = label
                labels = np.unique(regions)
                labels = labels[labels != 0]
                if len(labels) > 254:
                    raise ValueError(f"{record['name']}: more than 254 SAM background regions")
                result = np.zeros(regions.shape, np.uint8)
                for label, source_label in enumerate(labels, 1):
                    result[regions == source_label] = label
                write_png(background_path, result)
        print(f"[sam {index}/{len(records)}] {record['name']}", flush=True)


def generate_normal(records, output, settings, device):
    import torch
    import torch.nn.functional as F
    from torchvision import transforms
    from models.dsine import DSINE
    import utils.utils as dsine_utils

    model = DSINE().to(device)
    model.pixel_coords = model.pixel_coords.to(device)
    model = dsine_utils.load_checkpoint(settings["checkpoint"], model).eval()
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    for index, record in enumerate(records, 1):
        image = np.asarray(Image.open(record["image"]).convert("RGB"), np.float32) / 255.
        height, width = image.shape[:2]
        tensor = torch.from_numpy(image).permute(2, 0, 1)[None].to(device)
        left, right, top, bottom = dsine_utils.pad_input(height, width)
        tensor = normalize(F.pad(tensor, (left, right, top, bottom)))
        intrinsic = torch.from_numpy(record["intrinsic"].copy())[None].to(device)
        intrinsic[:, 0, 2] += left
        intrinsic[:, 1, 2] += top
        with torch.inference_mode():
            normal = model(tensor, intrins=intrinsic)[-1][0, :, top:top + height, left:left + width]
        normal = normal.permute(1, 2, 0).cpu().numpy()
        if not np.isfinite(normal).all():
            raise RuntimeError(f"Non-finite DSINE normal: {record['name']}")
        # Keep DSINE RGB camera normals; the reader owns its sign/channel conversion.
        Image.fromarray(np.clip((normal + 1.) * 127.5, 0, 255).astype(np.uint8)).save(
            output / "normal_img" / f"{record['name']}.png")
        print(f"[normal {index}/{len(records)}] {record['name']}", flush=True)


def generate_depth(records, output, settings, device):
    import torch
    from depth_anything_v2.dpt import DepthAnythingV2

    configs = {"vitl": dict(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024]),
               "vitb": dict(encoder="vitb", features=128, out_channels=[96, 192, 384, 768])}
    model = DepthAnythingV2(**configs[settings.get("encoder", "vitl")])
    model.load_state_dict(torch.load(settings["checkpoint"], map_location="cpu"))
    model = model.to(device).eval()
    for index, record in enumerate(records, 1):
        with torch.inference_mode():
            depth = model.infer_image(cv2.imread(str(record["image"])),
                                      int(settings.get("input_size", 518)))
        if not np.isfinite(depth).all():
            raise RuntimeError(f"Non-finite DA-v2 depth: {record['name']}")
        # DA-v2 predicts relative inverse depth. The reader applies 255 - PNG.
        depth = (depth - depth.min()) / max(float(np.ptp(depth)), 1e-8)
        write_png(output / "depth_v2" / f"{record['name']}.png", (depth * 255).astype(np.uint8))
        print(f"[depth {index}/{len(records)}] {record['name']}", flush=True)


def generate_sky(records, output, settings, device):
    import torch
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(settings["checkpoint"]).to(device).eval()
    for index, record in enumerate(records, 1):
        image = cv2.cvtColor(cv2.imread(str(record["image"])), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(image.astype(np.float32) / 255).permute(2, 0, 1).to(device)
        with torch.inference_mode():
            prediction = model.infer(tensor, apply_mask=True,
                                     resolution_level=int(settings.get("resolution_level", 9)))
        depth = prediction["depth"]
        if torch.isnan(depth).any():
            raise RuntimeError(f"NaN MoGe depth: {record['name']}")
        sky = torch.isinf(depth).cpu().numpy()
        write_png(output / "sky_masks" / f"{record['name']}.png", sky.astype(np.uint8) * 255)
        print(f"[sky {index}/{len(records)}] {record['name']}: {sky.mean():.2%} inf", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=("all", *DIRECTORIES), default="all")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, help="Only process the first N selected images")
    parser.add_argument("--output-dir", type=Path, help="Write guidance to a separate preview directory")
    args = parser.parse_args()
    config = _load_config(args.config)
    if config["data"].get("dataset") != "kitti":
        parser.error("This entry point requires data.dataset: kitti")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    workspace = Path(config.get("workspace", Path.cwd())).expanduser().resolve()
    source = _resolve_path(config["source_path"], workspace)
    output = args.output_dir.resolve() if args.output_dir else source
    generation = config["data"]["kitti_preprocessing"]
    if args.stage == "all":
        for stage in DIRECTORIES:
            python = generation[stage].get("python", sys.executable)
            command = [str(python), str(Path(__file__).resolve()), "--config", args.config, "--stage", stage]
            if args.overwrite:
                command.append("--overwrite")
            if args.limit is not None:
                command += ["--limit", str(args.limit)]
            if args.output_dir:
                command += ["--output-dir", str(output)]
            environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            subprocess.run(command, check=True, env=environment)
        return
    stage = args.stage
    settings = dict(generation[stage])
    for key in ("repo", "checkpoint"):
        settings[key] = str(_resolve_path(settings[key], workspace))
        if not Path(settings[key]).exists():
            raise FileNotFoundError(settings[key])
    sys.path.insert(0, settings["repo"])
    if settings.get("dependencies"):
        dependencies = _resolve_path(settings["dependencies"], workspace)
        if not dependencies.is_dir():
            raise FileNotFoundError(f"Missing isolated model dependencies: {dependencies}")
        sys.path.insert(0, str(dependencies))
    records = select_inputs(source, config["data"])
    if args.limit:
        records = records[:args.limit]
    records = [r for r in records if args.overwrite or any(
        not (output / directory / f"{r['name']}.png").is_file()
        for directory in DIRECTORIES[stage])]
    if not records:
        print(f"{stage}: all selected outputs already exist", flush=True)
        return
    for directory in DIRECTORIES[stage]:
        (output / directory).mkdir(parents=True, exist_ok=True)
    device = generation.get("device", "cuda")
    if stage == "sam":
        actor_boxes(source, records, config["data"]["selected_frames"])
        generate_sam(records, output, settings, device, args.overwrite)
    else:
        {"sky": generate_sky, "depth": generate_depth, "normal": generate_normal}[stage](
            records, output, settings, device)


if __name__ == "__main__":
    main()
