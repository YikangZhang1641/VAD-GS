"""Host-independent lifetime of the pinned VAD-GS completion policy."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Protocol

import numpy as np
import torch

from _vadgs import active, REVISION
from .build import VAD_COMMIT
from _vadgs.lib.models.gaussian_model import GaussianModel
from _vadgs.lib.models.gaussian_model_actor import GaussianModelActor
from _vadgs.lib.utils.sh_utils import SH2RGB


@dataclass(frozen=True)
class PointBatch:
    """One insertion, in world coordinates for background and local coordinates for actors."""
    model: str
    tensors: Mapping[str, torch.Tensor]

    @property
    def xyz(self):
        return self.tensors["xyz"]

    @property
    def rgb(self):
        return SH2RGB(self.tensors["f_dc"][:, 0, :])

    def save(self, path: Path, *, world_from_local=None):
        if self.model != "background" and world_from_local is None:
            raise ValueError(f"Actor {self.model} needs its reference pose for world-space export")
        pose = torch.eye(4, device=self.xyz.device) if world_from_local is None else world_from_local
        xyz_world = self.xyz @ pose[:3, :3].T + pose[:3, 3]
        arrays = dict(self.tensors, rgb=self.rgb, xyz_world=xyz_world, world_from_local=pose)
        np.savez(path, model=self.model, **{k: v.detach().cpu().numpy() for k, v in arrays.items()})


class Layer:
    """VAD methods read live host parameters. Only the final append crosses into the host."""
    get_normals = GaussianModel.get_normals
    weighted_random_sampling = GaussianModel.weighted_random_sampling
    _completion_voxel_keys = staticmethod(GaussianModel._completion_voxel_keys)
    completion_target_results = staticmethod(GaussianModel.completion_target_results)
    prepare_completion_core = GaussianModel.prepare_completion_core
    finish_completion_targets = GaussianModel.finish_completion_targets
    filter_completion_candidates = GaussianModel.filter_completion_candidates
    update_completion_occupancy = GaussianModel.update_completion_occupancy

    def __init__(self, model, publish: Callable[[PointBatch], None]):
        self.model = model
        self.publish = publish
        self.completion_stats = None
        self._completion_occupancy = None
        self.grape_trellis = None

    def __getattr__(self, attr):
        return getattr(self.model, attr)

    def densify_from_depth_propagation(self, *args, **kwargs):
        method = GaussianModel if self.model_name == "background" else GaussianModelActor
        return method.densify_from_depth_propagation(self, *args, **kwargs)

    def densification_postfix(self, tensors):
        self.publish(PointBatch(self.model_name, {k: v.detach() for k, v in tensors.items()}))


def ordered_views(train, test):
    """The host may shuffle cameras. VAD uses dense global IDs as table indices."""
    views = sorted([*train, *test], key=lambda c: c.id)
    if not train or [c.id for c in views] != list(range(len(views))):
        raise ValueError("Expected unique, contiguous camera IDs and a nonempty training set")
    return views, sorted(c.id for c in train)


class RenderHistory:
    def __init__(self):
        self.previous, self.iterations = {}, {}
        self.current, self.current_iterations = {}, {}

    def rotate(self):
        self.previous, self.current = self.current, {}
        self.iterations, self.current_iterations = self.current_iterations, {}

    def save(self, view_id, iteration, render):
        active.cache(render, view_id, iteration, self.current, self.current_iterations)


class Adapter(Protocol):
    """A host provides calibrated cameras, scene graph, per-actor renderer and training renders."""
    views: list
    train_ids: list
    dataset: object
    graph: object
    renderer: object
    layers: Mapping[str, Layer]
    iteration: int
    reference: object

    def capture(self, camera, render: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        """Return rgb, acc, sum(w*z) depth and unit camera-space normals."""
        ...

    def publish(self, batch: PointBatch) -> None:
        """Append to the live model before its differentiable forward pass."""
        ...


class Completion:
    def __init__(self, adapter: Adapter, cfg, start_iter=0):
        self.host = adapter
        self.optim = cfg.optim
        self.cams_per_frame = len(cfg.data.cameras)
        self.length = len(adapter.train_ids)
        self.stack = start_iter // self.length
        self.stacks = active.schedule(cfg.train, cfg.optim, cfg.data, self.length)
        if REVISION != VAD_COMMIT:
            raise ValueError(f"Rebuild the plugin with VAD-GS {VAD_COMMIT} in a fresh work directory")
        train_views = [adapter.views[i] for i in adapter.train_ids]
        active.validate_prior(self.stacks, cfg.optim, cfg.data, adapter.dataset,
                              adapter.train_ids, train_views)
        for cam in train_views:
            rays = cam.guidance.get("lidar_ray_mask")
            if rays is None or not rays.any():
                raise ValueError(f"No valid native LiDAR rays for {cam.image_name}")
        self.selection = cfg.optim.get("completion_view_selection", "fisher")
        if self.selection not in ("fisher", "heuristic"):
            raise ValueError(f"Unknown completion_view_selection: {self.selection}")
        self.history = RenderHistory()
        self.pending, self.fisher_features = {}, {}
        self.remaining = set()
        self.in_flight = None

    def _verifying(self, view):
        group = self.pending.get((view, "background"), {})
        return any(t["awaiting_verification"] for t in group.values())

    @torch.no_grad()
    def before_render(self, iteration, camera):
        if self.in_flight is not None:
            raise ValueError("Missing after_render for the previous training camera")
        if not self.remaining:
            self.remaining = set(self.host.train_ids)
            self.history.rotate()
            self.stack += 1
            for layer in self.host.layers.values():
                layer._completion_occupancy = None
        if camera.id not in self.remaining:
            raise ValueError(f"Repeated or held-out camera {camera.id} in training stack {self.stack}")
        self.remaining.remove(camera.id)
        self.in_flight = (iteration, camera.id)
        view = self.host.views[camera.id]
        # Build fixed voxel maps on first visit. Skip only iterations where the
        # official decision tree cannot detect, insert or verify any points.
        if ("bkgd_voxel" in view.guidance and self.stack not in self.stacks
                and not self._verifying(camera.id)):
            return
        self.host.iteration, self.host.reference = iteration, view
        active.complete(
            iteration=iteration, viewpoint_cam=view, viewpoint_full_stack=self.host.views,
            train_view_ids=self.host.train_ids, dataset=self.host.dataset, gaussians=self.host.graph,
            gaussians_renderer=self.host.renderer, cams_per_frame=self.cams_per_frame,
            train_stack_length=self.length, view_stack_iter=self.stack, propagation_stack_iters=self.stacks,
            render_cache=self.history.previous, render_cache_iterations=self.history.iterations,
            completion_pending=self.pending, fisher_feature_cache=self.fisher_features,
            completion_view_selection=self.selection, optim_args=self.optim,
        )

    @torch.no_grad()
    def after_render(self, iteration, camera, render):
        if self.in_flight != (iteration, camera.id):
            raise ValueError("Only the matching training render may populate the completion cache")
        self.in_flight = None
        # Only a detection stack reads all views. Feedback reads its reference
        # camera alone. Unconsumed copies would cost tens of MB per iteration.
        if self.stack + 1 in self.stacks or self._verifying(camera.id):
            self.history.save(camera.id, iteration, self.host.capture(camera, render))
