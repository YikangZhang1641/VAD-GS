"""Preserve host state omitted from GaussianModel.capture, including its second Adam."""

import json
import random
import time
from pathlib import Path
import numpy as np
import torch


def rng():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    )


def restore(s):
    random.setstate(s[0])
    np.random.set_state(s[1])
    torch.set_rng_state(s[2])
    if s[3] is not None:
        torch.cuda.set_rng_state(s[3])


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def log(path, **values):
    with path.open("a") as stream:
        print(json.dumps(values, allow_nan=False), file=stream)


def cache_maps(path, state):
    # Persist the large voxel/depth tensors once per generation, outside
    # the native .pth files. Later checkpoints between passes only refer to them.
    dst = path.parent / f"maps_{state['last_update']}.pt"
    items = state.pop("maps")
    if not dst.is_file():
        atomic(dst, items)
    state["maps_file"] = dst.name


def read_maps(path, state):
    state = dict(state)
    state["maps"] = torch.load(path.with_name(state["maps_file"]), weights_only=False)
    return state


def save_extra(path, step, model, stack, completion):
    # The native checkpoint is written first. Only a matching sidecar commits a step.
    state = dict(
        step=step,
        rng=rng(),
        stack=stack,
        no_time_split=model.no_time_split,
        trajectory=model.trajectory_cp_tensor.detach(),
        clock=model.cp_recorded_timestamp_2_bezier_t.detach(),
        optimizer=model.bezier_optimizer.state_dict(),
        completion=completion.snapshot() if completion else None,
    )
    if completion:
        state["completion"]["last_update"] = completion.last_update
        cache_maps(path, state["completion"])
    atomic(path, state)


@torch.no_grad()
def restore_extra(path, step, model, completion):
    state = torch.load(path, weights_only=False)
    if step != state["step"] or (completion is None) != (state["completion"] is None):
        raise ValueError("Mismatch between host and completion checkpoint")
    model.trajectory_cp_tensor.copy_(state["trajectory"])
    model.cp_recorded_timestamp_2_bezier_t.copy_(state["clock"])
    model.bezier_optimizer.load_state_dict(state["optimizer"])
    model.no_time_split = state["no_time_split"]
    if completion:
        completion.resume(read_maps(path, state["completion"]))
        completion.last_update = state["completion"]["last_update"]
    restore(state["rng"])
    return state["stack"]


class Run:
    def __init__(self, args, scene, background, light, color, enabled):
        self.args, self.scene = args, scene
        self.path = Path(args.model_path)
        self.model = scene.gaussians
        self.completion = None
        if args.use_pose_correction or args.dynamic_mode != "Bezier":
            raise ValueError("Use the official Waymo Bézier settings without learned camera poses")
        if args.checkpoint:
            # The stock loader restores values but omits the optimizer bindings
            # for the two auxiliary modules when no training_args are supplied.
            ck = Path(args.checkpoint)
            for prefix, component in [("env_light_", light), ("color_correction_", color)]:
                if component is not None:
                    values, _ = torch.load(ck.with_name(prefix + ck.name), weights_only=False)
                    component.restore(values, args)
        if enabled:
            original = rng()
            try:
                from .adapter import BezierCompletion

                self.completion = BezierCompletion(args, scene, background, light, color)
            finally:
                restore(original)
        self.started = time.monotonic()

    def start(self, step):
        if not step:
            return None
        self.scene.scale_index = max(
            0, len(self.scene.resolution_scales) - 1 - step // self.args.scale_increase_interval
        )
        return restore_extra(
            Path(self.args.checkpoint).with_name(f"extra_{step}.pt"), step, self.model, self.completion
        )

    def before(self, step, camera):
        self.frame = camera.image_name
        self.scale = int(self.scene.resolution_scales[self.scene.scale_index])
        if self.completion:
            self.completion.before(step, camera)

    def end(self, step, stack, meters):
        if step in self.args.checkpoint_iterations:
            save_extra(self.path / f"extra_{step}.pt", step, self.model, stack, self.completion)
        if step % 50 == 0 or step == 1:
            log(
                self.path / "progress.jsonl",
                step=step,
                elapsed=time.monotonic() - self.started,
                scale=self.scale,
                frame=self.frame,
                loss=float(meters["loss"]),
                points=int(self.model.get_group.numel()),
                psnr=float(meters["psnr"]),
                peak_mb=torch.cuda.max_memory_allocated() / (1024**2),
            )
