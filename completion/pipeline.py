"""One completion pass per scheduled training stack, independent of scene IDs."""

import json
import random
import time
from pathlib import Path

import torch

from . import fisher, gate, initialize, match, rigid, score, state, write


class Completion:
    def __init__(self, cfg, model, renderer, cameras):
        if cfg.data.type != "Waymo":
            raise ValueError("Coverage expects a Waymo sequence")
        if not cfg.render.render_normal or not cfg.data.vggt_predictions:
            raise ValueError("Coverage requires rendered normals and a training-only VGGT cache.")
        self.views = {int(c.id): c for c in cameras}
        if len(self.views) != len(cameras) or any(c.meta["is_val"] for c in cameras):
            raise ValueError("Expected unique training views only")
        if len(cfg.data.cameras) > 1:
            pairs = {(c.meta["frame"], c.meta["cam"]) for c in cameras}
            frames = {frame for frame, _ in pairs}
            expected = {(f, cam) for f in frames for cam in cfg.data.cameras}
            if len(pairs) != len(cameras) or pairs != expected:
                raise ValueError("Missing or duplicate (frame, camera) in the training split")
        self.signature = [
            (i, c.image_name, int(c.image_width), int(c.image_height))
            for i, c in sorted(self.views.items())
        ]
        self.model = model
        self.renderer = renderer
        self.clouds = {name: getattr(model, name) for name in ["background"] + model.obj_list}
        self.path = Path(cfg.model_path)
        self.prior_path = Path(cfg.source_path) / cfg.data.vggt_predictions
        self.priors = None
        self.history = {}
        self.order = random.Random(10)
        self.enabled = not cfg.optim.skip_view_selection
        self.iteration = 0
        if len(cfg.data.cameras) > 1:
            self.log("training_views", names={i: c.image_name for i, c in self.views.items()})

    def log(self, event, **data):
        with (self.path / "coverage.jsonl").open("a") as f:
            print(
                json.dumps(dict(event=event, iteration=self.iteration, **data), default=str), file=f
            )

    def shuffle(self, stack):
        stack.sort(key=lambda c: int(c.id))
        self.order.shuffle(stack)
        stack.reverse()

    def snapshot(self, remaining, cache):
        return dict(
            views=self.signature,
            history=self.history,
            rng=self.order.getstate(),
            remaining=[int(c.id) for c in remaining],
            cache=cache,
        )

    def restore(self, saved):
        if not saved or saved["views"] != self.signature:
            raise ValueError(
                "Use an intermediate coverage checkpoint with the same split and resolution"
            )
        self.history = saved["history"]
        self.order.setstate(saved["rng"])
        self.remaining = [self.views[i] for i in saved["remaining"]]
        self.partial_cache = saved["cache"]
        if len(self.partial_cache) + len(self.remaining) != len(self.views):
            raise ValueError("Incomplete training stack in checkpoint")

    @torch.no_grad()
    def run(self, iteration, cache, dataset):
        if not self.enabled:
            return
        self.iteration = iteration
        if set(cache) != set(self.views):
            raise RuntimeError("Completion expects one preceding complete training stack")
        start = time.monotonic()
        with state.isolated(self):
            self.measure_and_write(cache, dataset)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        self.log("round", seconds=time.monotonic() - start)

    def measure_and_write(self, cache, dataset):
        if len({(c.image_width, c.image_height) for c in self.views.values()}) > 1:
            import patchmatch_cuda
            if not getattr(patchmatch_cuda, "per_view_sizes", False):
                raise RuntimeError("Rebuild PatchMatch for mixed sizes with bash completion/build.sh")
        ids = sorted(self.views)
        static = {i: match.camera_for_static(self.views[i]) for i in ids}
        if self.priors is None:
            self.priors = match.priors(static, ids, self.prior_path)
        rays, views = {}, {}
        for i in ids:
            r = views[i] = match.make(static[i], cache[i], self.priors[i], rays)
            score.background(r, self.priors[i][0])
            score.screen(r, self.history)
            # The final claim will be computed from verified layers, not this proposal.
            del r["claim"], r["dense"], r["voxel"], r["omega"]
        choices = fisher.select(views, self.log)
        from lib.models.mvs import depth_propagation

        for i, r in views.items():
            del r["uv"], r["score"], r["invK"]
        for i, r in views.items():
            r["sources"] = choices[i]
            r["label"] = self.views[i].guidance["seg_bkgd"][0].cuda().int()
            match.propagate(i, r, views, static, dataset, depth_propagation)
            del r["depth"], r["acc"], r["prior"], r["normal"], r["available"]
        for r in views.values():
            del r["gray"]
        self.log("background_pm", calls=sum(len(s) >= 2 for s in choices.values()))
        noise = {i: r["noise"] for i, r in views.items()}
        groups = {"background": views}
        groups.update(
            rigid.measure(
                [self.views[i] for i in ids],
                self.model,
                cache,
                self.log,
                noise=noise,
                history=self.history,
            )
        )
        # All groups see the same model, including when one pixel has two proposed depths.
        gate.pack(self, groups.values())
        pending = []
        next_history = {}
        for name, group in groups.items():
            vehicle = name != "background"
            owner = int(self.clouds[name].track_id) if vehicle else -1
            for r in group.values():
                if vehicle:
                    r.update(verified=r["valid"], label=r["mask"])
                else:
                    r["verified"] = match.verify(r, group, pixel=True)["valid"]
                gate.evaluate(self, r, group, vehicle)
            plan = write.plan(self, name, group)
            if plan is not None:
                pending.append(plan)
            state.remember(next_history, group, owner)
            group.clear()
        for plan in pending:
            initialize.apply_points(*plan)
        self.history = next_history
