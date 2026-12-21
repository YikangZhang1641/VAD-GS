"""Build a training-only directory for VAD-GS's unmodified offline generator."""
import argparse
import os
from pathlib import Path
import yaml
from .prepare import split


def stage(src, dst, n):
    names = {f'{i:06d}_{c}.png' for i in split(n)[0] for c in range(3)}
    for kind in ('images', 'sky_mask', 'sam_masks'):
        d = dst/kind
        d.mkdir(exist_ok=True, parents=True)
        for name in names:
            f = src/kind/name
            if not f.is_file():
                raise FileNotFoundError(f)
            if not (d/name).exists():
                os.link(f, d/name)
            if not f.samefile(d/name):
                raise ValueError(name)
        if {f.name for f in d.iterdir()} != names:
            raise ValueError(f'Unexpected views in {d}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('src', 'dst', 'omega', 'weights'):
        p.add_argument(k, type=Path)
    p.add_argument('--n', type=int, default=60)
    p.add_argument('--chunk', type=int, default=96)
    a = p.parse_args()
    stage(a.src, a.dst, a.n)
    opts = dict(vggt_root=str(a.omega.resolve()), checkpoint=str(a.weights.resolve()),
                device='cuda', image_resolution=512, conf_percentile=20., depth_edge_rtol=.03,
                relative_voxel_size=.01, max_chunk_images=a.chunk, visualize=False)
    data = dict(type='Waymo', selected_frames=[0,a.n-1], cameras=[0,1,2],
                vggt_predictions=str(a.src.resolve()/'predictions_train.npz'),
                vggt_prediction_generation=opts)
    (a.dst/'prior.yaml').write_text(yaml.safe_dump(dict(source_path=str(a.dst.resolve()),data=data)))
