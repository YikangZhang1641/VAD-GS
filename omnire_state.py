"""OmniRe checkpoint hooks and isolated random streams for active completion."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

STATS = ('xys_grad_norm', 'vis_counts', 'max_2Dsize')


def save(path, payload):
    staging = path.with_suffix(path.suffix + '.part')
    try:
        with staging.open('wb') as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def rng():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()


def restore(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2].cpu())
    torch.cuda.set_rng_state(state[3].cpu())


@contextmanager
def isolated():
    state = rng()
    try:
        yield
    finally:
        restore(state)


def log(path, data):
    with path.open('a') as f:
        f.write(json.dumps(data, allow_nan=False) + '\n')


def rewind(path, step):
    """Keep an interrupted tail for diagnosis, but never count it twice."""
    archive = path / 'uncommitted' / str(time.time_ns())
    for filename in ('passes', 'completion', 'completion_feedback', 'view_selection'):
        file = path / (filename + '.jsonl')
        if not file.is_file():
            continue
        with file.open('rb') as f:
            size = 0
            for line in f:
                try:
                    item = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    break
                if item.get('step', item.get('iteration')) > step or not line.endswith(b'\n'):
                    break
                size += len(line)
            f.seek(size)
            tail = f.read()
        if tail:
            archive.mkdir(parents=True, exist_ok=True)
            (archive / file.name).write_bytes(tail)
            with file.open('r+b') as f:
                f.truncate(size)
    for folder, pattern in [
        ('added_points', '*.npz'),
        ('log_images/completion', 'stack_*/*.jpg'),
    ]:
        for file in (path / folder).glob(pattern):
            if int(file.name.split('_')[0]) > step:
                dst = archive / file.relative_to(path)
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(file, dst)


class OmniRun:
    """Keep the trainer, Adam and completion histories at the same step."""

    def __init__(self, cfg, trainer, dataset, resume_from):
        if resume_from is not None:
            raise ValueError('Model-only checkpoints lack completion state. Resume with OMNI_VAD_RESUME=1.')
        self.trainer, self.data = trainer, dataset
        self.path = Path(cfg.log_dir)
        self.check = self.path / 'recovery.pt'
        self.recovery = None
        self.identity = (
            int(trainer.num_iters), int(cfg.seed),
            list(map(int, dataset.train_indices)), list(map(int, dataset.test_indices)),
            str(Path(dataset.data_path).resolve()),
            str(Path(os.environ['OMNI_VAD_SCENE']).resolve()),
            str(Path(os.environ['OMNI_COLMAP']).resolve()),
        )
        if os.getenv('OMNI_VAD_RESUME') != '1':
            if self.check.exists() or (self.path / 'completion_cache').exists():
                raise FileExistsError('Choose a new run name or resume with OMNI_VAD_RESUME=1.')
            return

        # Only resume a trusted run. Load the host before it binds Adam to its parameters.
        state = torch.load(self.check, map_location='cpu')
        if self.identity != state['identity']:
            raise ValueError('Incompatible scene, split, seed or training length')
        if state['step'] >= trainer.num_iters:
            raise ValueError('This run has already finished training')
        rigid = state['host']['models'].get('RigidNodes')
        if rigid is not None:
            for name in ('points_ids', 'instances_size', 'instances_fv'):
                rigid[name] = rigid[name].to(trainer.device)
        trainer.load_state_dict(state.pop('host'))
        for name, items in state['stats'].items():
            for key, value in items.items():
                setattr(trainer.models[name], key, None if value is None else value.to(trainer.device))
        self.recovery = state

    def start(self, steps):
        state = self.recovery
        if state:
            self.trainer.optimizer.load_state_dict(state['optimizer'])
            self.trainer.grad_scaler.load_state_dict(state['scaler'])
            steps = steps[steps > state['step']]
        with isolated():
            from .omnire import OmniCompletion

            self.plugin = OmniCompletion(self.trainer, self.data, self.path)
            if state:
                self.plugin.resume(state['plugin'])
        if state:
            rewind(self.path, state['step'])
            restore(state['rng'])
            self.recovery = None
        loop = self.plugin.loop
        self.boundaries = {i * loop.length for phase in loop.stacks for i in (phase - 1, phase)}
        return steps

    def before(self, step):
        if step > 0:
            with isolated():
                self.plugin.step(step)

    def end(self, step):
        t = self.trainer
        if step in self.boundaries or step % 500 == 0 or step == t.num_iters or self.plugin.due(step):
            state = dict(
                identity=self.identity,
                step=step,
                host=t.state_dict(),
                optimizer=t.optimizer.state_dict(),
                stats={k: {m: getattr(t.models[k], m, None) for m in STATS} for k in t.gaussian_classes},
                scaler=t.grad_scaler.state_dict(),
                plugin=self.plugin.snapshot(step),
                rng=rng(),
            )
            save(self.check, state)
            if step in self.boundaries:
                save(self.path / f'stage_{step:05d}.pt', state['host'])
            self.plugin.committed(step)
        if step % 100 == 0 or step in self.plugin.windows:
            torch.cuda.empty_cache()
