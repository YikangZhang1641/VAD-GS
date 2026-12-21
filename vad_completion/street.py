"""StreetGaussians Waymo adapter. The host alone owns the optimizer and losses."""
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

import _vadgs
from _vadgs import visibility
from _vadgs.rays import native_rays
from _vadgs.lib.config import cfg as vad
from _vadgs.lib.datasets.waymo_full_readers import readWaymoFullInfo
from _vadgs.lib.models.mvs import get_actor_pose_world
from _vadgs.lib.models.street_gaussian_model import StreetGaussianModel
from _vadgs.lib.utils.camera_utils import loadguidance
from .core import Completion, Layer, PointBatch, ordered_views


@torch.no_grad()
def insert(model, batch: PointBatch):
    """Supply the extra host channel and use its Adam-aware append without reinitialization."""
    n = len(batch.xyz)
    if model.model_name != batch.model:
        raise ValueError(f"Cannot append {batch.model} in {model.model_name} coordinates")
    fields = dict(batch.tensors)
    fields["semantic"] = model._semantic.new_zeros((n, model._semantic.shape[1]))
    # Validate all groups before cat_optimizer can replace any parameters.
    for group in model.optimizer.param_groups:
        name = group["name"]
        param = group["params"][0]
        extra = fields[name]
        if (extra.shape != (n, *param.shape[1:]) or extra.device != param.device
                or extra.dtype != param.dtype or not torch.isfinite(extra).all()):
            raise ValueError(f"Incompatible {name} in {batch.model} insertion")
    model.densification_postfix(fields)


class StreetGraph:
    """Reuse the current host pose and scene graph with VAD's normal convention."""
    get_normals = StreetGaussianModel.get_normals

    def __init__(self, native, layers):
        self.native = native
        self.layers = layers

    def __getattr__(self, attr):
        if attr in self.layers:
            return self.layers[attr]
        return getattr(self.native, attr)


def configure(cfg):
    if cfg.data.type != "Waymo" or not cfg.model.nsg.include_bkgd:
        raise ValueError("Street adapter requires a Waymo scene with background")
    # Keep the two configs and module namespaces independent. Import the auxiliary
    # renderer only after setting its default background color.
    private = cfg.clone()
    options = yaml.safe_load((Path(_vadgs.__file__).parent / "completion.yaml").read_text())["optim"]
    for name in ("propagation_progress", "completion_view_selection", "skip_view_selection", "normal_loss"):
        private.optim[name] = cfg.optim.get(name, options[name])
    private.render.render_normal = True
    private.data.vggt_predictions = cfg.data.get("vggt_predictions", "predictions_train.npz")
    private.data.load_pcd_from = False
    private.model_path = str(Path(cfg.model_path) / "vad_visibility")
    vars(vad).update(private)
    folder = Path(vad.model_path)
    folder.mkdir(parents=True, exist_ok=True)
    colmap = Path(cfg.model_path) / "colmap"
    if not (colmap / "triangulated/sparse/model/points3D.bin").is_file():
        raise FileNotFoundError(f"Missing host COLMAP reconstruction in {colmap}")
    if not (folder / "colmap").exists():
        (folder / "colmap").symlink_to(colmap.resolve(), target_is_directory=True)
    elif not (folder / "colmap").samefile(colmap):
        raise ValueError("Visibility cache points to a different reconstruction")


def read_views(scene):
    """Scale official priors to the host pixel grid and preserve its intrinsics."""
    info = readWaymoFullInfo(vad.source_path, **vad.data)
    views, ids = ordered_views(scene.getTrainCameras(), scene.getTestCameras())
    if ids != sorted(c.uid for c in info.train_cameras) or len(views) != info.metadata["num_images"]:
        raise ValueError("Mismatched train/test split or camera count")
    for src in [*info.train_cameras, *info.test_cameras]:
        target = copy(views[src.uid])
        if (src.image_name != target.image_name or not np.allclose(src.R, target.R)
                or not np.allclose(src.T, target.T)):
            raise ValueError(f"Pose or image mismatch for view {src.uid}")
        target.meta = dict(target.meta)
        target.guidance = dict(target.guidance)
        if src.uid in ids:
            extras = {k: v for k, v in src.guidance.items() if k not in target.guidance}
            target.guidance.update(loadguidance(extras, (target.image_width, target.image_height)))
            target.guidance.update(native_rays(
                src, target.K.detach().cpu().numpy(), (target.image_width, target.image_height),
                target.image_width / src.width))
            required = {"sky_mask", "dynamic_mask", "seg_bkgd", "mono_depth", "mono_normal"}
            missing = required.difference(target.guidance)
            if missing:
                raise ValueError(f"{target.image_name} is missing {sorted(missing)}")
        views[src.uid] = target
        src.image.close()
        src.guidance.clear()
    return views, ids, info.metadata


class StreetAdapter:
    def __init__(self, scene, cfg):
        configure(cfg)
        from _vadgs.lib.models.street_gaussian_renderer import StreetGaussianRenderer
        self.renderer = StreetGaussianRenderer()
        self.views, self.train_ids, metadata = read_views(scene)
        self.dataset = SimpleNamespace(source_path=cfg.source_path, scene_info=SimpleNamespace(metadata=metadata))
        self.layers = {}
        self.graph = StreetGraph(scene.gaussians, self.layers)
        self.output = Path(cfg.model_path) / "added_points"
        self.export = cfg.get("vad_export", True)
        if self.export:
            self.output.mkdir(exist_ok=True)
        for name in ["background", *scene.gaussians.obj_list]:
            model = getattr(scene.gaussians, name)
            layer = Layer(model, self.publish)
            if name == "background":
                visibility.background(layer, self.train_ids)
            else:
                visibility.actor(layer, self.train_ids)
                layer.random_initialization |= model.random_initialization
                metadata["obj_view_dict"].setdefault(model.track_id, {})
            if layer.grape_trellis is not None:
                layer.grape_trellis.set_param(metadata["c2ws"], metadata["ixts"], cfg.data.selected_frames,
                                              cams_per_frame=len(cfg.data.cameras))
            self.layers[name] = layer
        # The sidecar PLYs are only for visibility. Completion logs belong to the host run.
        vad.model_path = cfg.model_path
        print(f"VAD-GS {_vadgs.REVISION}, {len(self.train_ids)} training views, "
              f"{len(self.views) - len(self.train_ids)} held out, {list(self.layers)}")

    def capture(self, camera, render):
        # The host renderer has already parsed this exact camera. Render only
        # the detached auxiliary normals with VAD conventions and the same pose.
        auxiliary = self.renderer.render_kernel(camera, self.graph)
        return dict(rgb=render["rgb"], depth=render["depth"], acc=render["acc"], normals=auxiliary["normals"])

    def publish(self, batch):
        model = getattr(self.graph.native, batch.model)
        insert(model, batch)
        if self.export:
            pose = None
            if batch.model != "background":
                pose = get_actor_pose_world(self.graph.actor_pose, model.track_id, self.reference)
            name = f"{self.iteration:06d}_{self.reference.image_name}_{batch.model}.npz"
            batch.save(self.output / name, world_from_local=pose)


def attach(scene, cfg, start_iter=0):
    return Completion(StreetAdapter(scene, cfg), vad, start_iter)
