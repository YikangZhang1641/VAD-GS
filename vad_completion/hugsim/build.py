"""Generate opt-in, reversible instrumentation outside both upstream trees."""
from pathlib import Path
import argparse
from ..build import checked, build_vad, namespace
from . import REVISION

TRAIN = "2e8f77faf3021cc4942994352fd94905df37b75d441952eb72cd7bcab4c69957"
GROUND = "af260fd9788836ff34d133106572a88d2e540379a676481f44125e5d151a8e0a"


def entry(path, ground=False, enabled=False):
    src = checked(path, GROUND if ground else TRAIN, REVISION)

    def before(marker, hook):
        nonlocal src
        if src.count(marker) != 1:
            raise ValueError(marker)
        src = src.replace(marker, hook + "  # VAD-HOOK\n" + marker)

    before("def training(cfg):", "from vad_completion.hugsim.journal import Journal as _Journal")
    before("def training(cfg):", f"journal = _Journal(ground={ground}, enabled={enabled})")
    before("    for iteration in range(", "    first_iter = journal.start(cfg, locals())")
    if not ground:
        before("        # Render\n", "        journal.before(iteration, viewpoint_cam)")
        before("        # gsplat\n        image,", "        journal.after(iteration, viewpoint_cam, render_pkg)")
        before("            if config['name'] == 'test':",
               "            journal.measure(iteration, config['name'], viewpoint, psnr_test, ssim_test, lpips_test)")
    before("def prepare_output(args):", "        journal.end(iteration, loss)")
    before("    training(cfg)", "    journal.seed(cfg)")
    compile(src, str(path), "exec")
    return src


def build(vad, host, out):
    if any(out.resolve().is_relative_to(p.resolve()) for p in (vad, host)):
        raise ValueError('Use a separate build directory')
    checked(host/'gaussian_renderer/__init__.py',
            '303918d0097d3759f960a663bd05255ecbb402009cf96117fe2e49ba9a225c22', REVISION)
    checked(host/'scene/gaussian_model.py',
            'c265432315422927a8d6317c71a493da8b6dbb7dd13a0d40da28ed81d4bc9b62', REVISION)
    build_vad(vad, out)
    colmap = checked(vad/'script/waymo/colmap_waymo_full.py',
                     'a3c7bf532256f3969b31b8ea2f803cceb1ffab19fe389955ddc8d12779bbe2d0')
    (out/'_vadgs/colmap_waymo_full.py').write_text(namespace(colmap), encoding='utf8')
    for name in ('ground', 'base', 'vad'):
        code = entry(host/('train_ground.py' if name=='ground' else 'train.py'),
                     name=='ground', name=='vad')
        (out/f'train_{name}.py').write_text(code, encoding='utf8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('vad', 'host', 'out'):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
