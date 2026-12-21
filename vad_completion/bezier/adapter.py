"""Waymo front-camera binding to BézierGS's live, normalized Gaussian model."""

import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np
import torch

from _vadgs import visibility, REVISION
from _vadgs.rays import native_rays
from _vadgs.lib.models.gaussian_model import GaussianModel as VADModel
from _vadgs.lib.models.mvs import get_actor_pose_world
from _vadgs.lib.utils.general_utils import matrix_to_quaternion
from _vadgs.lib.utils.camera_utils import loadCam

from ..core import Completion, Layer, PointBatch
from .geometry import Live, match_groups, time_at
from .journal import log, rng, restore
from .views import Basis, configure, convert, read_info, validate_ids


@contextmanager
def private_rng(state):
    original = rng()
    try:
        restore(state)
        yield
    finally:
        restore(original)


def ordered(scene):
    train = scene.train_cameras[1]
    cams = sorted(train + scene.test_cameras[1], key=lambda c: c.colmap_id)
    if any(c.colmap_id != 10 * i or c.image_name != f"{i:03d}_0" for i, c in enumerate(cams)):
        raise ValueError("Expected the front camera and contiguous frames starting at 0")
    ids = sorted(c.colmap_id // 10 for c in train)
    validate_ids(ids, len(cams))
    return cams, ids


def guides(src, host, distortion, scale):
    # The host first resizes to 960x640, then undistorts. Categorical priors
    # must use nearest-neighbour lookup, never interpolated object identifiers.
    size = host.image_width, host.image_height
    k_host = np.array([[host.fx, 0, host.cx], [0, host.fy, host.cy], [0, 0, 1]], dtype=np.float64)
    if distortion is not None:
        def rectify(uv):
            return cv2.undistortPoints(
                np.ascontiguousarray(uv).reshape(-1, 1, 2), k_host, distortion, P=k_host
            ).reshape(-1, 2)

        rays = native_rays(src, k_host, size, host.image_width / src.width, rectify)
    cam = loadCam(src, 1)
    src.image.close()
    cam.ego_pose = torch.eye(4, device=cam.K.device)
    k = cam.K.cpu().numpy()
    if not np.allclose(k, k_host, atol=1e-4, rtol=0):
        raise ValueError(f"Intrinsics mismatch: {src.image_name}")
    if size != (cam.image_width, cam.image_height):
        raise ValueError("The host's full resolution must match the VAD-GS reference resolution")
    if distortion is not None:
        cam.guidance.update(rays)
        maps = cv2.initUndistortRectifyMap(k, distortion, None, k, size, cv2.CV_32FC1)
        for key in ("dynamic_mask", "seg_bkgd", "mono_depth", "mono_normal", "vggt_voxel_id"):
            if key not in cam.guidance:
                continue
            old = cam.guidance[key]
            a = old.numpy()
            border = 255 if key == "dynamic_mask" else -1 if key == "vggt_voxel_id" else 0
            # Remap channel-wise, preserving integer IDs (including VGGT int64).
            indices = np.arange(size[0] * size[1], dtype=np.float32).reshape(size[::-1])
            lookup = cv2.remap(indices, *maps, cv2.INTER_NEAREST, borderValue=-1).astype(np.int64)
            data = a.reshape(-1, indices.size)[:, lookup]
            data[:, lookup < 0] = border
            cam.guidance[key] = torch.from_numpy(data.reshape(a.shape))
    cam.original_image = host.original_image.detach().cpu()
    cam.guidance["sky_mask"] = host.sky_mask.detach().cpu().bool()
    cam.guidance["lidar_depth"] = host.pts_depth.detach().cpu().float() / scale
    return cam


class Graph:
    def __init__(self, host):
        self.host, self.actor_pose = host, self
        self.obj_list = [name for name in host.layers if name != "background"]
        for name, layer in host.layers.items():
            setattr(self, name, layer)
        self.set_visibility(list(host.layers))
        self.parse_camera(host.views[host.train_ids[0]])

    def set_visibility(self, items):
        self.include_list = list(items)

    def parse_camera(self, cam):
        self.viewpoint_camera = cam
        self.graph_obj_list = [
            name
            for name in self.obj_list
            if name in self.include_list
            and cam.id in self.host.tracks[self.host.layers[name].track_id].slots
        ]

    def get_tracking_rotation(self, key, cam):
        return matrix_to_quaternion(self.host.tracks[key].rotation(cam.id))

    def get_tracking_translation(self, key, cam):
        # Fit and optimization are owned by the host. Query the current trajectory,
        # including the optimized time warp, each time VAD needs an actor pose.
        h = self.host
        group = h.tracks[key].group
        t = time_at(h.model, group, h.cameras[cam.id].timestamp)
        position = h.model.BezierCoeff(t) @ h.model.trajectory_cp_tensor[group - 1]
        return h.basis.world(position[0])


class Auxiliary:
    """Render detached observations with the host rasterizer, plus VAD minimum-axis normals."""

    def render_kernel(self, cam, graph):
        from gaussian_renderer import render

        h = graph.host
        m = h.model
        native = h.cameras[cam.id]
        xyz = m.get_xyz_with_offset(native.timestamp)[0]
        normals = VADModel.get_normals(m, native)
        sign = ((xyz - native.camera_center) * normals).sum(-1, keepdim=True) < 0
        normals = torch.where(sign, normals, -normals) @ native.world_view_transform[:3, :3]
        full = "background" in graph.include_list
        mask = None
        if not full:
            if len(graph.graph_obj_list) != 1:
                raise ValueError("Expected exactly one visible actor")
            mask = m.get_group == h.layers[graph.graph_obj_list[0]].group
        result = render(
            native,
            m,
            h.args,
            h.background,
            env_map=h.light if full else None,
            color_correction=h.color if full else None,
            other=[normals],
            mask=mask,
            is_training=False,
        )
        return convert(result, h.basis.scale)


class BezierCompletion:
    @torch.no_grad()
    def __init__(self, args, scene, background, light, color):
        self.args, self.model, self.background, self.light, self.color = (
            args,
            scene.gaussians,
            background,
            light,
            color,
        )
        self.path = Path(args.model_path)
        self.output = self.path / "added_points"
        self.output.mkdir(exist_ok=True)
        self.cameras, self.train_ids = ordered(scene)
        if (
            args.scene_type != "DriveXWaymo"
            or args.order != 3
            or args.start_time != 0
            or args.testhold != 4
            or args.cam_num != 1
            or list(args.camera_list) != [0]
            or not args.eval
        ):
            raise ValueError("Expected the front-camera cubic Waymo NVS configuration")
        src = Path(args.source_path).resolve()
        folder = Path(os.environ["BEZIER_VISIBILITY"]).resolve()
        cfg = configure(src, folder, len(self.cameras), args.iterations)
        self.vggt = cfg.data.vggt_predictions
        cfg.data.white_background = bool(args.white_background)
        for key in ("densify_from_iter", "densify_until_iter", "opacity_reset_interval"):
            cfg.optim[key] = getattr(args, key)
        info = read_info(cfg, len(self.cameras))
        meta = self.meta = info.metadata
        self.dataset = SimpleNamespace(source_path=str(src), scene_info=SimpleNamespace(metadata=meta))
        host_poses = torch.stack([c.c2w for c in self.cameras])
        poses = host_poses.new_tensor(np.asarray(meta["c2ws"]))
        self.basis = Basis(poses, host_poses, scene.scale_factor)
        self.tracks = match_groups(self.model, self.cameras, meta, self.basis)
        d = np.loadtxt(src / "intrinsics/0.txt")[4:9] if args.undistort else None
        sources = sorted(info.train_cameras + info.test_cameras, key=lambda c: c.uid)
        self.views = [guides(v, self.cameras[v.uid], d, self.basis.scale) for v in sources]
        self.layers = {}
        for key in [None, *self.tracks]:
            layer = Layer(Live(self, key), self.publish)
            if key is None:
                visibility.background(layer, self.train_ids)
            else:
                visibility.actor(layer, self.train_ids)
                meta["obj_view_dict"].setdefault(key, {})
            if layer.grape_trellis is not None:
                layer.grape_trellis.set_param(
                    meta["c2ws"], meta["ixts"], cfg.data.selected_frames, cams_per_frame=1
                )
            self.layers[layer.model_name] = layer
        cfg.model_path = str(self.path)
        self.graph = Graph(self)
        self.renderer = Auxiliary()
        self.loop = Completion(self, cfg)
        self.random = rng()
        self.last_update = 0
        log(
            self.path / "alignment.jsonl",
            revision=REVISION,
            scale=self.basis.scale,
            train=self.train_ids,
            tracks=self.groups(),
            stacks=self.loop.stacks,
            camera_error_m=float(
                (self.basis.world(host_poses[:, :3, 3]) - poses[:, :3, 3]).norm(dim=1).max()
            ),
        )
        print("BézierGS + VAD-GS", self.groups(), self.basis.scale, self.loop.stacks)

    def groups(self):
        return {key: track.group for key, track in self.tracks.items()}

    def publish(self, batch):
        layer = self.layers[batch.model]
        before = len(self.model.get_group)
        pose = None if not layer.group else get_actor_pose_world(self.graph, layer.track_id, self.reference)
        controls = layer.append(batch)
        if len(self.model.get_group) != before + len(batch.xyz):
            raise RuntimeError("Unexpected point count after host append")
        self.serial += 1
        stem = f"{self.iteration:06d}_{self.reference.image_name}_{batch.model}_{self.serial:02d}"
        path = self.output / (stem + ".npz")
        tmp = self.output / (stem + ".tmp.npz")
        PointBatch(batch.model, dict(batch.tensors, host_controls=controls)).save(
            tmp, world_from_local=pose
        )
        tmp.replace(path)
        log(
            self.path / "insertions.jsonl",
            step=self.iteration,
            model=batch.model,
            group=layer.group,
            frame=self.reference.id,
            before=before,
            added=len(batch.xyz),
            file=path.name,
        )

    def capture(self, cam, render):
        self.graph.set_visibility(self.layers)
        self.graph.parse_camera(cam)
        return self.renderer.render_kernel(cam, self.graph)

    @torch.no_grad()
    def before(self, step, native):
        i = native.colmap_id // 10
        cam = self.views[i]
        self.serial = 0
        loop = self.loop
        epoch = (step - 1) // loop.length + 1
        heavy = epoch in loop.stacks or epoch + 1 in loop.stacks or loop._verifying(i)
        if not heavy and "bkgd_voxel" in cam.guidance:
            loop.before_render(step, cam)
            loop.after_render(step, cam, None)
            return
        self.last_update = step
        started = time.monotonic()
        self.graph.parse_camera(cam)
        with private_rng(self.random):
            loop.before_render(step, cam)
            loop.after_render(step, cam, None)
            self.random = rng()
        log(
            self.path / "passes.jsonl",
            step=step,
            frame=i,
            stack=loop.stack,
            cache=i in loop.history.current,
            detect=epoch in loop.stacks,
            batches=self.serial,
            seconds=time.monotonic() - started,
        )

    def snapshot(self):
        loop = self.loop
        maps = {
            cam.id: (
                cam.meta.get("complete_depth"),
                {
                    k: v
                    for k, v in cam.guidance.items()
                    if k.startswith("complete_") or k in ("bkgd_voxel", "mono_normal")
                },
            )
            for cam in self.views
            if cam.id in self.train_ids
        }
        return dict(
            revision=REVISION,
            vggt=self.vggt,
            train=self.train_ids,
            groups=self.groups(),
            stacks=loop.stacks,
            maps=maps,
            random=self.random,
            pending=loop.pending,
            history=loop.history,
            remaining=loop.remaining,
            stack=loop.stack,
            fisher=loop.fisher_features,
            occupancy={k: v._completion_occupancy for k, v in self.layers.items()},
        )

    def resume(self, state):
        if state.get("revision") != REVISION or state.get("vggt") != self.vggt:
            raise ValueError("Completion revision or VGGT setting differs from the checkpoint")
        loop = self.loop
        if (state["train"], state["groups"], state["stacks"]) != (
            self.train_ids,
            self.groups(),
            loop.stacks,
        ):
            raise ValueError("Incompatible completion state")
        self.random = state["random"]
        loop.history, loop.pending = state["history"], state["pending"]
        loop.remaining, loop.stack = state["remaining"], state["stack"]
        loop.fisher_features = state["fisher"]
        for name, cache in state["occupancy"].items():
            self.layers[name]._completion_occupancy = cache
        for i, (meta, items) in state["maps"].items():
            if meta is not None:
                self.views[i].meta["complete_depth"] = meta
            self.views[i].guidance.update(items)
