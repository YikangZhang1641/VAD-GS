"""Convert KITTI Tracking/MOT to the DriveStudio layout used by VAD-GS.

Camera IDs 0/1 correspond to KITTI image_02/image_03. Images retain their PNG
pixels; poses use Velodyne as ego and objects use centered length/width/up axes.
SAM, mono depth/normals and VGGT predictions must be generated separately.
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np


def read_calibration(path):
    fields = {}
    for line in path.read_text().splitlines():
        key, *values = line.split()
        fields[key.rstrip(":")] = np.asarray(values, dtype=np.float64)
    rect = np.eye(4)
    rect[:3, :3] = fields["R_rect"].reshape(3, 3)
    camera_from_velo = np.eye(4)
    camera_from_velo[:3] = fields["Tr_velo_cam"].reshape(3, 4)
    velo_from_imu = np.eye(4)
    velo_from_imu[:3] = fields["Tr_imu_velo"].reshape(3, 4)
    rect_from_velo = rect @ camera_from_velo
    intrinsics, extrinsics = [], []
    for camera in (2, 3):
        projection = fields[f"P{camera}"].reshape(3, 4)
        intrinsic = projection[:, :3]
        rect_from_camera = np.eye(4)
        rect_from_camera[:3, 3] = -np.linalg.solve(intrinsic, projection[:, 3])
        intrinsics.append(intrinsic)
        extrinsics.append(np.linalg.inv(rect_from_velo) @ rect_from_camera)
    return intrinsics, extrinsics, rect_from_velo, velo_from_imu


def read_ego_poses(path, velo_from_imu):
    oxts = np.loadtxt(path)
    scale = np.cos(np.deg2rad(oxts[0, 0]))
    translation = np.column_stack((
        scale * np.deg2rad(oxts[:, 1]) * 6378137.,
        scale * 6378137. * np.log(np.tan(np.deg2rad(90. + oxts[:, 0]) / 2)),
        oxts[:, 2],
    ))
    translation -= translation[0]
    poses = []
    for xyz, (roll, pitch, yaw) in zip(translation, oxts[:, 3:6]):
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        imu_to_world = np.eye(4)
        imu_to_world[:3, :3] = rz @ ry @ rx
        imu_to_world[:3, 3] = xyz
        poses.append(imu_to_world @ np.linalg.inv(velo_from_imu))
    return np.asarray(poses)


def read_instances(path, ego_poses, rect_from_velo):
    instances = {}
    frame_instances = {str(i): [] for i in range(len(ego_poses))}
    # KITTI camera box: x=length, y=down, z=width. Canonical object: x=length,
    # y=width, z=up. This basis is a proper rotation (determinant +1).
    object_to_kitti = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    classes = {"Car", "Van", "Truck", "Tram", "Pedestrian", "Person_sitting", "Cyclist"}
    for line in path.read_text().splitlines():
        fields = line.split()
        frame, track_id = map(int, fields[:2])
        if track_id < 0 or fields[2] not in classes or frame >= len(ego_poses):
            continue
        height, width, length = map(float, fields[10:13])
        xyz = np.asarray(fields[13:16], dtype=np.float64)
        yaw = float(fields[16])
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        object_to_rect = np.eye(4)
        object_to_rect[:3, :3] = rotation @ object_to_kitti
        object_to_rect[:3, 3] = xyz + [0, -height / 2, 0]
        object_to_world = ego_poses[frame] @ np.linalg.inv(rect_from_velo) @ object_to_rect
        key = str(track_id)
        if key not in instances:
            instances[key] = {"id": track_id, "class_name": fields[2],
                              "frame_annotations": {"frame_idx": [], "obj_to_world": [], "box_size": []}}
        annotation = instances[key]["frame_annotations"]
        annotation["frame_idx"].append(frame)
        annotation["obj_to_world"].append(object_to_world.tolist())
        annotation["box_size"].append([length, width, height])
        frame_instances[str(frame)].append(track_id)
    return instances, frame_instances


def project_box(mask, camera_corners, intrinsic):
    # Clip box edges against the near plane, including boxes partially behind
    # the camera. No actor-ID/SAM mask is fabricated from these box bounds.
    near = 0.01
    vertices = list(camera_corners[camera_corners[:, 2] >= near])
    for i in range(8):
        for bit in (1, 2, 4):
            k = i ^ bit
            if i >= k:
                continue
            a, b = camera_corners[i], camera_corners[k]
            if (a[2] >= near) != (b[2] >= near):
                vertices.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
    if len(vertices) < 3:
        return
    projected = np.asarray(vertices) @ intrinsic.T
    pixels = np.clip(projected[:, :2] / projected[:, 2:3], -100000, 100000).astype(np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(pixels), 255)


def convert(args):
    root, output = args.data_root.resolve(), args.output_dir.resolve()
    sequence = args.sequence
    intrinsics, extrinsics, rect_from_velo, velo_from_imu = read_calibration(root / "calib" / f"{sequence}.txt")
    ego_poses = read_ego_poses(root / "oxts" / f"{sequence}.txt", velo_from_imu)
    instances, frame_instances = read_instances(root / "label_02" / f"{sequence}.txt", ego_poses, rect_from_velo)
    for directory in ("images", "lidar", "ego_pose", "intrinsics", "extrinsics", "instances",
                      "lidar_depth", "dynamic_masks/all", "dynamic_masks/vehicle", "dynamic_masks/human"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    for cam, (intrinsic, extrinsic) in enumerate(zip(intrinsics, extrinsics)):
        np.savetxt(output / "intrinsics" / f"{cam}.txt", np.r_[intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2], np.zeros(5)])
        np.savetxt(output / "extrinsics" / f"{cam}.txt", extrinsic)
    for name, data in [("instances_info", instances), ("frame_instances", frame_instances)]:
        (output / "instances" / f"{name}.json").write_text(json.dumps(data, indent=2))
    timestamps = {"FRAME": {f"{i:03d}": i / args.fps for i in range(len(ego_poses))}}
    for cam in (0, 1):
        timestamps[str(cam)] = timestamps["FRAME"]
    (output / "timestamps.json").write_text(json.dumps(timestamps, indent=2))
    lidar_dir = root / "velodyne" / sequence
    archive_path = args.velodyne_zip or root.parents[1] / "data_tracking_velodyne.zip"
    archive = None if lidar_dir.is_dir() else zipfile.ZipFile(archive_path)
    panoptic = args.panoptic_dir or root.parent / "panoptic_maps/val" / sequence
    pointcloud, camera_projection = {}, {}
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    object_by_frame = {i: [] for i in range(len(ego_poses))}
    for instance in instances.values():
        annotation = instance["frame_annotations"]
        for f, pose, size in zip(annotation["frame_idx"], annotation["obj_to_world"], annotation["box_size"]):
            object_by_frame[f].append((instance["class_name"], np.asarray(pose), np.asarray(size)))
    try:
        for frame, ego_pose in enumerate(ego_poses):
            name = f"{frame:03d}"
            np.savetxt(output / "ego_pose" / f"{name}.txt", ego_pose)
            if archive is None:
                data = (lidar_dir / f"{frame:06d}.bin").read_bytes()
            else:
                data = archive.read(f"training/velodyne/{sequence}/{frame:06d}.bin")
            (output / "lidar" / f"{name}.bin").write_bytes(data)
            points = np.frombuffer(data, dtype=np.float32).reshape(-1, 4)[:, :3]
            pointcloud[frame] = points.copy()
            projection = np.full((len(points), 6), -1, dtype=np.int16)
            for cam, intrinsic in enumerate(intrinsics):
                image_source = root / f"image_0{cam + 2}" / sequence / f"{frame:06d}.png"
                target = output / "images" / f"{name}_{cam}.png"
                if not target.exists():
                    if args.copy_images:
                        shutil.copyfile(image_source, target)
                    else:
                        target.symlink_to(image_source)
                image = cv2.imread(str(image_source))
                if image is None:
                    raise FileNotFoundError(image_source)
                height, width = image.shape[:2]
                velo_to_camera = np.linalg.inv(extrinsics[cam])
                camera_points = points @ velo_to_camera[:3, :3].T + velo_to_camera[:3, 3]
                projected = camera_points @ intrinsic.T
                uv = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-8)
                valid = ((camera_points[:, 2] > 0) & np.isfinite(uv).all(axis=1)
                         & (uv[:, 0] >= 0) & (uv[:, 0] < width)
                         & (uv[:, 1] >= 0) & (uv[:, 1] < height))
                pixels = np.floor(uv[valid]).astype(np.int16)
                projection[valid, 3 * cam:3 * cam + 3] = np.column_stack((np.full(len(pixels), cam), pixels))
                depth = np.full((height, width), np.inf, np.float32)
                np.minimum.at(depth, (pixels[:, 1], pixels[:, 0]), camera_points[valid, 2])
                mask = np.isfinite(depth)
                np.save(output / "lidar_depth" / f"{name}_{cam}.npy", {"mask": mask, "value": depth[mask]})
                dynamic = {kind: np.zeros((height, width), np.uint8) for kind in ("all", "vehicle", "human")}
                w2c = np.linalg.inv(ego_pose @ extrinsics[cam])
                for cls, pose, size in object_by_frame[frame]:
                    world_corners = (signs * size / 2) @ pose[:3, :3].T + pose[:3, 3]
                    corners = world_corners @ w2c[:3, :3].T + w2c[:3, 3]
                    kind = "vehicle" if cls in {"Car", "Van", "Truck", "Tram"} else "human"
                    project_box(dynamic[kind], corners, intrinsic)
                dynamic["all"] = dynamic["vehicle"] | dynamic["human"]
                for kind, mask in dynamic.items():
                    cv2.imwrite(str(output / f"dynamic_masks/{kind}/{name}_{cam}.png"), mask)
                if cam == 0 and (panoptic / f"{frame:06d}.png").is_file():
                    semantic = cv2.imread(str(panoptic / f"{frame:06d}.png"))[:, :, 2]
                    (output / "sky_masks").mkdir(exist_ok=True)
                    cv2.imwrite(str(output / "sky_masks" / f"{name}_0.png"), (semantic == 10).astype(np.uint8) * 255)
            camera_projection[frame] = projection
            if frame % 25 == 0:
                print(f"Converted {frame + 1}/{len(ego_poses)} frames", flush=True)
    finally:
        if archive is not None:
            archive.close()
    np.savez_compressed(output / "pointcloud.npz", pointcloud=pointcloud, camera_projection=camera_projection)
    report = {"dataset": "KITTI-MOT", "sequence": sequence, "source": str(root),
              "frames": len(ego_poses), "camera_ids": {"0": "image_02", "1": "image_03"},
              "objects": len(instances), "ego_frame": "Velodyne", "object_axes": "length,width,up",
              "nominal_fps": args.fps, "images_are_symlinks": not args.copy_images,
              "sky_masks": "KITTI-STEP left camera only; right camera still needs preprocessing",
              "remaining_inputs": ["sky_masks (right camera)", "sam_masks", "sam_bkgd_masks",
                                   "depth_v2", "normal_img", "predictions.npz (for prior)"]}
    (output / "conversion.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="KITTI-MOT/training")
    parser.add_argument("--sequence", default="0006")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--velodyne-zip", type=Path)
    parser.add_argument("--panoptic-dir", type=Path)
    parser.add_argument("--fps", type=float, default=10.)
    parser.add_argument("--copy-images", action="store_true", help="Copy PNGs instead of local symlinks")
    arguments = parser.parse_args()
    if arguments.fps <= 0:
        parser.error("--fps must be positive")
    convert(arguments)
