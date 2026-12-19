"""Build an isolated VAD-GS import tree and an opt-in host training entry point.

The upstream driver keeps its completion policy inside training(). Extract those
statements verbatim at build time, without importing either training program.
"""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
from textwrap import dedent, indent

VAD_COMMIT = "316329f6523b918c645de684ca31ec6cb9ecfde8"
STREET_COMMIT = "c343613afadcb0006b1dfd1ffa8597132f662d26"
VAD_TRAIN = "da23ef24300013f83a4248d14e439245a1a74120b17f48c8e9f73ba71c872e84"
HOST_TRAIN = "a52dd4d476b3e3f3a6989f4e3d064cd3845b7f12aeedbe8dabd694bab14c2395"
OMNIRE_COMMIT = "e59bda4fa681f829dbb1d65f0de582b0f633c450"
OMNIRE_TRAIN = "dcbe848cf562c50b1dc6efbd220a6e476a5c45353ce6887fcebeeb73b0d2d3a0"


def checked(path, expected, revision=VAD_COMMIT):
    source = path.read_text(encoding="utf8")
    if hashlib.sha256(source.encode()).hexdigest() != expected:
        raise ValueError(f"Unsupported {path}. Expected source revision {revision}.")
    return source


def namespace(source):
    # Both projects have a top-level lib package. Leave the host imports alone.
    return re.sub(r"(?m)^(\s*from )(lib\.|densification\b)", r"\1_vadgs.\2", source)


def active_module(train):
    lines = train.splitlines(keepends=True)

    def section(first, last):
        return indent(dedent("".join(lines[first - 1:last])), "    ")

    # These spans are valid only under the checked train.py digest above.
    return namespace('''"""Generated from the pinned official VAD-GS training loop."""
import json
import os
import time
import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from tqdm import tqdm
from lib.config import cfg
from lib.utils.loss_utils import ssim
from lib.models.fisher_view_selection import sample_viewset_from_fisher
from lib.datasets.vggt_prediction_io import get_vggt_pixel_source_views
from densification import (reconstruct_global, reconstruct_local, reconstruct_actor,
                           plot_densification_projection, background_completion_depth)

''' + "".join(lines[110:193]) + '''
def schedule(training_args, optim_args, data_args, train_stack_length):
''' + section(265, 294) + '''
    return propagation_stack_iters


def cache(soft_render_pkg, randidx, iteration, next_render_cache, next_render_cache_iterations):
''' + section(916, 921) + '''

@torch.no_grad()
def complete(*, iteration, viewpoint_cam, viewpoint_full_stack, train_view_ids, dataset,
             gaussians, gaussians_renderer, cams_per_frame, train_stack_length, view_stack_iter,
             propagation_stack_iters, render_cache, render_cache_iterations, completion_pending,
             fisher_feature_cache, completion_view_selection, optim_args):
''' + section(338, 373) + section(388, 887) + '''
    if optim_args.normal_loss:
        viewpoint_cam.guidance["mono_normal"] = mono_normal
''')


def with_hooks(host):
    init = "    gaussians_renderer = StreetGaussianRenderer()"
    render = "        render_pkg = gaussians_renderer.render(viewpoint_cam, gaussians)"
    if host.count(init) != 1 or host.count(render) != 1:
        raise ValueError("Ambiguous host hook positions")
    return host.replace(init, init + """
    from vad_completion.street import attach
    completion = attach(scene, cfg, start_iter)""").replace(render, """
        completion.before_render(iteration, viewpoint_cam)
""" + render + """
        completion.after_render(iteration, viewpoint_cam, render_pkg)""")


def with_omnire_hooks(host):
    # Bind restored parameters before Adam is created. Completion runs before
    # the host's sampling and differentiable forward pass, including on resume.
    hooks = (
        ("    trainer.initialize_optimizer()",
         "    from vad_completion.omnire_state import OmniRun\n"
         "    completion = OmniRun(cfg, trainer, dataset, args.resume_from)", True),
        ("    all_iters = np.arange(trainer.step, trainer.num_iters + 1)",
         "    all_iters = completion.start(all_iters)", False),
        ("        trainer.set_train()\n        trainer.preprocess_per_train_step(step=step)",
         "        completion.before(int(step))", True),
        ('    logger.info("Training done!")', "        completion.end(int(step))\n", True),
    )
    for anchor, code, before in hooks:
        if host.count(anchor) != 1:
            raise ValueError(f"Ambiguous DriveStudio hook at {anchor!r}")
        host = host.replace(anchor, code + "\n" + anchor if before else anchor + "\n" + code)
    return host


def build_vad(vad: Path, output: Path):
    """Build the isolated completion policy shared by all adapters."""
    train = checked(vad / "train.py", VAD_TRAIN)
    bkgd = checked(vad / "lib/models/gaussian_model_bkgd.py",
                   "99428f727f10e712453ba4934b5d19483506a5c469268323872f99d319c22a6a")
    actor = checked(vad / "lib/models/gaussian_model_actor.py",
                    "1210f5c999a729d3d62005e1395c9936b6022391ebc7823200f75946c32870a5")
    root = output / "_vadgs"
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(vad / "LICENSE", root / "LICENSE")
    shutil.copyfile(vad / "configs/experiments_waymo/waymo_val_181.yaml", root / "completion.yaml")
    files = ["densification.py"]
    for folder, modules in {
        "models": "mvs completion_depth fisher_view_selection trellis gaussian_model gaussian_model_actor "
                  "gaussian_model_bkgd gaussian_model_sky actor_pose camera_pose color_correction "
                  "sky_cubemap street_gaussian_model street_gaussian_renderer",
        "datasets": "base_readers vggt_prediction_io waymo_full_readers",
        "utils": "general_utils graphics_utils camera_utils system_utils sh_utils data_utils waymo_utils "
                 "box_utils colmap_utils img_utils loss_utils",
    }.items():
        files.extend(f"lib/{folder}/{name}.py" for name in modules.split())
    for name in files:
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(namespace((vad / name).read_text(encoding="utf8")), encoding="utf8")
    # No VAD argument parsing, global config merge or optimizer setup.
    (root / "lib/config.py").write_text("from types import SimpleNamespace\ncfg = SimpleNamespace()\n")
    (root / "__init__.py").write_text(f'REVISION = "{VAD_COMMIT}"\n')
    (root / "active.py").write_text(active_module(train), encoding="utf8")
    # Take only the visibility initialization from each create_from_pcd.
    # The remainder would create a second model with its own parameters.
    visibility = """import os
import numpy as np
from _vadgs.lib.config import cfg
from _vadgs.lib.datasets.base_readers import fetchPly
from _vadgs.lib.models.trellis import GrapeTrellis

def background(self, train_views):
""" + indent(dedent("".join(bkgd.splitlines(True)[55:74])), "    ") + """
def actor(self, train_views):
""" + indent(dedent("".join(actor.splitlines(True)[88:116])), "    ")
    (root / "visibility.py").write_text(visibility, encoding="utf8")


def build(vad: Path, host: Path, output: Path, adapter="street"):
    if adapter == "street":
        driver = with_hooks(checked(host / "train.py", HOST_TRAIN, STREET_COMMIT))
    elif adapter == "omnire":
        if any(output.resolve().is_relative_to(root.resolve()) for root in (vad, host)):
            raise ValueError("Keep the OmniRe build outside both source trees")
        driver = with_omnire_hooks(checked(host / "tools/train.py", OMNIRE_TRAIN, OMNIRE_COMMIT))
    else:
        raise ValueError(f"Unknown adapter {adapter!r}")
    build_vad(vad, output)
    (output / "train_vad.py").write_text(driver, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("vad", "host", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--adapter", choices=("street", "omnire"), default="street")
    args = parser.parse_args()
    build(args.vad, args.host, args.output, args.adapter)
