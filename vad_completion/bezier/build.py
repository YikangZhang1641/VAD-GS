"""Generate opt-in training drivers outside the pinned source trees."""

import argparse
import hashlib
from pathlib import Path
from vad_completion.build import build_vad

REVISION = "6df0a36e1f6d4d9a43bca76487753bd97f381d47"
# read_text() normalizes the CRLF in the official archive before hashing.
TRAIN = "5d333d049c322637b2b865bf8128908daeb7baf08823f55e759a8a14c5b2233f"


def entry(path, plugin=True):
    source = path.read_text(encoding="utf8")
    if hashlib.sha256(source.encode()).hexdigest() != TRAIN:
        raise ValueError(f"Expected BézierGS {REVISION}")

    def add(marker, lines, before=False):
        nonlocal source
        if source.count(marker) != 1:
            raise ValueError(marker)
        source = source.replace(marker, lines + "\n" + marker if before else marker + "\n" + lines)

    add(
        "    viewpoint_stack = None",
        "    from vad_completion.bezier.journal import Run\n"
        f"    job = Run(args, scene, background, env_map, color_correction, {plugin!r})\n"
        "    viewpoint_stack = job.start(first_iter)",
    )
    add("        # render v", "        job.before(iteration, viewpoint_cam)", before=True)
    add(
        "    from utils.system_utils import Timing",
        "            job.end(iteration, viewpoint_stack, log_dict)\n",
        before=True,
    )
    compile(source, str(path), "exec")
    return source


def build(vad, host, out):
    if any(out.resolve().is_relative_to(p.resolve()) for p in (vad, host)):
        raise ValueError("Build outside both official repositories")
    drivers = {
        name: entry(host / "train.py", use)
        for name, use in [("train_base.py", False), ("train_vad.py", True)]
    }
    from vad_completion.build import checked, namespace

    colmap = checked(
        vad / "script/waymo/colmap_waymo_full.py",
        "a3c7bf532256f3969b31b8ea2f803cceb1ffab19fe389955ddc8d12779bbe2d0",
    )
    build_vad(vad, out)
    (out / "_vadgs/colmap_waymo_full.py").write_text(namespace(colmap), encoding="utf8")
    for name, code in drivers.items():
        (out / name).write_text(code, encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("vad", "host", "out"):
        ap.add_argument(arg, type=Path)
    args = ap.parse_args()
    build(args.vad, args.host, args.out)
