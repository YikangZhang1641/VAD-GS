"""Opt-in measurements and crash recovery. Native checkpoints stay in ckpts/."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from omegaconf import OmegaConf

from ..bezier.journal import atomic, log, rng, restore

FIELDS = ('active_sh_degree', '_xyz', '_features_dc', '_features_rest', '_feats3D',
          '_opacity', '_scaling', '_rotation', 'xyz_gradient_accum', 'denom', 'max_radii2D',
          'spatial_lr_scale', 'percent_dense')


def scalar(value):
    value = float(value)
    return value if math.isfinite(value) else str(value)


def capture(model):
    state = {k: getattr(model, k) for k in FIELDS if hasattr(model, k)}
    state['optimizer'] = model.optimizer.state_dict()
    if getattr(model, 'appearance_model', None) is not None:
        state['appearance'] = model.appearance_model.state_dict()
    return state


@torch.no_grad()
def resume(model, state):
    for k in FIELDS:
        if k in state:
            value = state[k]
            old = getattr(model, k)
            if isinstance(old, torch.Tensor):
                old.data = value.to(old.device)
            else:
                setattr(model, k, value)
    if 'appearance' in state:
        model.appearance_model.load_state_dict(state['appearance'])
    model.optimizer.load_state_dict(state['optimizer'])


class Journal:
    def __init__(self, ground, enabled):
        self.ground, self.enabled = ground, enabled
        self.vad = None
        self.seed_value = int(os.environ.get('HUG_SEED', 0))

    def seed(self, cfg):
        if not cfg.unicycle and 'uc_opt_pos' not in cfg:
            cfg.uc_opt_pos = False
        random.seed(self.seed_value)
        np.random.seed(self.seed_value)
        torch.manual_seed(self.seed_value)

    def start(self, cfg, frame):
        self.root = Path(cfg.model_path)
        self.cfg = cfg
        self.steps = set(cfg.train.checkpoint_iterations)
        self.cams = frame['train_cams']
        self.models = dict(main=frame['gaussians'])
        self.start_time = time.monotonic()
        self.trace = self.root/'progress.jsonl'
        self.last = self.root/'resume.pt'
        self.draws = hashlib.sha256()
        if not self.ground:
            import __main__
            self.latest = {}
            def remember(key):
                def observe(module, inputs, output):
                    self.latest[key] = output.detach().clone()
                return observe
            for key in ('psnr','ssim','lpips'):
                getattr(__main__, 'm_'+key).register_forward_hook(remember(key))
            self.models.update(frame['scene'].dynamic_gaussians)
            self.models['ground'] = frame['gaussians'].ground_model
        first = frame['first_iter']
        OmegaConf.save(cfg, self.root/'run.yaml')
        digest = hashlib.sha256()
        for m in self.models.values():
            for k in FIELDS:
                if torch.is_tensor(getattr(m, k, None)):
                    digest.update(getattr(m, k).detach().cpu().contiguous().numpy().tobytes())
            if getattr(m, 'appearance_model', None) is not None:
                for p in m.appearance_model.parameters():
                    digest.update(p.detach().cpu().contiguous().numpy().tobytes())
        log(self.trace, seed=self.seed_value, plugin=self.enabled, initial=digest.hexdigest(),
            train=len(self.cams), points=self.counts(), time=time.time())
        if self.enabled:
            saved = rng()
            try:
                from .adapter import HUGCompletion
                self.vad = HUGCompletion(cfg, frame['scene'], frame['background'])
            finally:
                restore(saved)
        if os.environ.get('HUG_RESUME'):
            state = torch.load(os.environ['HUG_RESUME'], weights_only=False)
            if (self.enabled, self.ground) != state['mode']:
                raise ValueError('Checkpoint from another run')
            for k, m in self.models.items():
                resume(m, state['models'][k])
            if self.vad:
                self.vad.resume(state['vad'])
            first = state['step'] + 1
            if 'metrics' in state:
                frame['progress_bar'].update(first-1)
                # Native validators own the global results object.
                import __main__
                __main__.results.update(state['metrics'])
            restore(state['rng'])
            log(self.trace, resumed=first, time=time.time())
        return first

    def counts(self):
        return {k: int(m._xyz.shape[0]) for k,m in self.models.items()}

    def before(self, step, camera):
        self.draws.update(camera.image_name.encode())
        if self.vad:
            self.vad.before(step, camera)

    def after(self, step, camera, pkg):
        if self.vad:
            self.vad.after(step, camera)

    def measure(self, step, subset, camera, psnr, ssim, lpips):
        if subset != 'test':
            return
        # Record the actual scalar returned by each of the three host metrics.
        total = torch.stack((psnr, ssim, lpips)).detach().cpu().double().numpy()
        diff = total - getattr(self, 'prev', 0.)
        self.prev = total
        if len(self.latest)==3:
            diff = [self.latest[k].item() for k in ('psnr','ssim','lpips')]
        self.latest.clear()
        log(self.root/'views.jsonl', step=step, view=camera.image_name,
            psnr=scalar(diff[0]), ssim=scalar(diff[1]), lpips=scalar(diff[2]))

    @torch.no_grad()
    def end(self, step, loss):
        if step == 1 or step % 100 == 0:
            log(self.trace, step=step, seconds=time.monotonic()-self.start_time,
                time=time.time(), loss=scalar(loss), points=self.counts(), draws=self.draws.hexdigest(),
                peak_bytes=torch.cuda.max_memory_allocated())
        if step in self.steps:
            path = self.root/'ground' if self.ground else self.root
            shutil.copytree(path/'save_test', self.root/'views'/str(step), dirs_exist_ok=True)
            self.prev = 0.
        extra = self.enabled and step in (1000, 2000, 5000, 10000, 14000)
        if step < self.cfg.train.iterations and (step in self.steps or step % 3000 == 0 or extra):
            import __main__
            saved = rng()
            try:
                state = dict(step=step, mode=(self.enabled,self.ground), rng=saved,
                             metrics=__main__.results, models={k:capture(m) for k,m in self.models.items()},
                             vad=self.vad.snapshot() if self.vad else None)
                atomic(self.last, state)
                log(self.trace, recovery=step, time=time.time())
            finally:
                restore(saved)
        if step in self.steps:
            (self.root/f'complete_{step}').touch()
