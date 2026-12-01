"""Stack saved detection/projection pairs by reference-view ID, one round per row."""

import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def stack_completion_by_view(completion_dir, output_dir=None):
    completion_dir = Path(completion_dir)
    output_dir = Path(output_dir) if output_dir else completion_dir.with_name('completion_by_view')
    rounds = {}
    round_sizes = {}
    for directory in completion_dir.glob('stack_*'):
        match = re.fullmatch(r'stack_(\d+)', directory.name)
        if not match or not directory.is_dir():
            continue
        stack = int(match.group(1))
        frames = {}
        for path in directory.iterdir():
            match = re.fullmatch(r'(\d+)_view_(\d+)\.(?:jpg|jpeg|png)', path.name, re.IGNORECASE)
            if not match:
                continue
            iteration, view = map(int, match.groups())
            if view in frames:
                raise ValueError(f'Duplicate view {view} in {directory}')
            frames[view] = (iteration, path)
        if frames:
            rounds[stack] = frames
            with Image.open(next(iter(frames.values()))[1]) as image:
                round_sizes[stack] = image.size
    if not rounds:
        raise ValueError(f'No completion images found in {completion_dir}')

    stacks = sorted(rounds)
    views = sorted({view for frames in rounds.values() for view in frames})
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 24)
    except OSError:
        font = ImageFont.load_default()
    header_height = 40
    manifest = {'input_dir': str(completion_dir.resolve()), 'rounds': stacks, 'views': {}}
    for view in views:
        images = {}
        sources = []
        try:
            for stack in stacks:
                if view in rounds[stack]:
                    iteration, path = rounds[stack][view]
                    with Image.open(path) as image:
                        images[stack] = image.convert('RGB')
                    sources.append({'stack': stack, 'iteration': iteration, 'file': str(path.resolve())})
            sizes = {stack: images[stack].size if stack in images else round_sizes[stack] for stack in stacks}
            width = max(size[0] for size in sizes.values())
            height = sum(size[1] + header_height for size in sizes.values())
            with Image.new('RGB', (width, height), 'white') as canvas:
                draw = ImageDraw.Draw(canvas)
                y = 0
                for number, stack in enumerate(stacks, 1):
                    label = f'Round {number} | stack {stack} | view {view}'
                    if stack in images:
                        label += f' | iteration {rounds[stack][view][0]}'
                        canvas.paste(images[stack], (0, y + header_height))
                    else:
                        label += ' | No saved completion image'
                    draw.text((12, y + 7), label, fill='black', font=font)
                    y += sizes[stack][1] + header_height
                destination = output_dir / f'view_{view:04d}.jpg'
                canvas.save(destination, quality=95, subsampling=0)
            manifest['views'][str(view)] = {
                'output': destination.name, 'size': [width, height], 'sources': sources,
                'missing_stacks': [stack for stack in stacks if stack not in images],
            }
        finally:
            for image in images.values():
                image.close()
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{len(views)} views, {len(stacks)} rounds -> {output_dir}', flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('completion_dir', type=Path, help='The log_images/completion directory of a finished run.')
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    stack_completion_by_view(args.completion_dir, args.output_dir)
