"""CPU checks, including non-contiguous view IDs and nonstandard image sizes."""

import unittest
from types import SimpleNamespace as NS

import numpy as np
import torch

from . import (
    coverage,
    fisher,
    gate,
    initialize,
    match,
    native,
    score,
    state,
    supply,
    support,
    write,
)
from .pipeline import Completion


class Checks(unittest.TestCase):
    def test_native(self):
        xy = np.array([[1, 5, 5, 0, 3, 3], [0, 3, 3, -1, 0, 0], [0, 20, 20, -1, 0, 0]])
        out = native.sparse_depth(
            np.array([[0, 0, 9], [0, 0, 4], [0, 0, 1]]), xy, np.eye(4), 0, (8, 8)
        )
        self.assertEqual(out["value"].tolist(), [4.0])
        self.assertTrue(out["mask"][3, 3])

    def test_native_multi_camera(self):
        # Same return in two views, second slot only, outside this split, invalid.
        xy = np.array([[0, 4, 3, 3, 1, 1], [1, 7, 0, 3, 7, 2],
                       [2, 3, 2, -1, 0, 0], [3, 0, 3, -1, 0, 0]])
        mask, views = native.frame_observations(xy, {0: (8, 6), 3: (8, 3)})
        self.assertEqual(mask.tolist(), [True, True, False, False])
        self.assertEqual(views[0][0].tolist(), [0])
        self.assertEqual(views[3][0].tolist(), [0, 1])
        self.assertEqual(views[3][1].tolist(), [[1, 1], [7, 2]])
        one, only = native.frame_observations(xy, {3: (8, 3)})
        uv, valid = native.camera_pixels(xy, 3, (8, 3))
        np.testing.assert_array_equal(one, valid)
        np.testing.assert_array_equal(only[3][1], uv[valid])

    def test_layer_and_support(self):
        z = torch.tensor([1.0, 2.0, 3.0])
        one = torch.ones_like(z)
        torch.testing.assert_close(score.error(z, one, z), torch.zeros_like(z))
        torch.testing.assert_close(
            supply.back_gain(z, torch.tensor([0.5, 0.25, 0.25]), torch.tensor(2.0)),
            torch.relu(1 - 2 / z[-1]) * 0.25,
        )
        selected, _ = coverage.cover(one, torch.tensor([0, 1, 1, 2]), torch.tensor([1, 0, 2, 1]))
        self.assertEqual(selected.tolist(), [False, True, False])
        self.assertEqual(support.assign(torch.ones(2, 2), [3, 6]), [[], []])
        self.assertEqual(support.assign(torch.ones(3, 3), [3, 6, 9]), [[6, 9], [3, 9], [3, 6]])
        v = one.bool()
        new, carry, conflict, opposed = supply.reconcile(z, z * 2, v, one * 2, one * 3, ~v)
        self.assertTrue(conflict.all() and not new.any())

    def test_two_rounds(self):
        cam = NS(id=43, image_width=123, meta={"is_val": False})
        one = torch.ones(3, 4)
        keep = one.bool()
        zero = one * 0
        r = dict(
            camera=cam,
            depth=one * 4,
            acc=one,
            prior=one * 5,
            laser=zero,
            noise=0.02,
            dense=one * 5,
            ok=keep,
            near=one,
            far=one * 8,
            x0=9,
            y0=25,
        )
        score.screen(r, {}, 7)
        self.assertEqual(len(r["uv"]), 1)
        r.update(
            verified=keep,
            label=keep,
            z=one * 4,
            _packed=(torch.ones(40, 123) * 4, torch.ones(40, 123) * 0.2),
            gt=one.expand(3, -1, -1),
            ray=torch.stack([zero, zero, one]),
            K=torch.eye(3),
            T=torch.eye(4),
            invT=torch.eye(4),
            pm_normal=torch.stack([zero, zero, one]),
        )
        gate.evaluate(None, r, {}, True)
        self.assertTrue(r["local"].all())
        rows = write.rows_of(43, r)
        self.assertEqual(rows.shape, (12, 22))
        ix, supported = coverage.select(
            rows, {43: r}, NS(model_name="obj_007"), NS(log=lambda *a, **kw: None)
        )
        self.assertEqual(len(ix), 1)
        history = {}
        state.remember(history, {43: r}, 7)
        self.assertEqual(history[(43, 7)][0, 0], 25 * 123 + 9)
        score.screen(r, history, 7)
        self.assertEqual(len(r["uv"]), 0)
        other = dict(r, dense=one * 5)
        score.screen(other, history, 8)
        self.assertEqual(len(other["uv"]), 1)
        self.assertFalse(other["memory"].any())
        r["depth"] = one * 6
        score.screen(r, history, 7)
        self.assertEqual(len(r["uv"]), 1)
        rows = rows[ix].clone()
        rows[:, 20:22] = torch.tensor([0.12, 0.02])
        scales, _ = initialize.initial(rows, torch.tensor([0.6]))
        torch.testing.assert_close(scales, torch.tensor([[0.12, 0.12, 0.02]]))

    def test_round_trip_and_isolation(self):
        # A plane at Z=5 with exactly one pixel of disparity per view.
        h, w = 6, 10
        one = torch.ones(h, w)
        K = torch.tensor([[10.0, 0.0, 5.0], [0.0, 10.0, 3.0], [0.0, 0.0, 1.0]])
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        ray = (K.inverse() @ torch.stack([x, y, one]).flatten(1)).view(3, h, w)
        views = {}
        for i in (0, 1, 2):
            T = torch.eye(4)
            T[0, 3] = 0.5 * i
            views[i] = dict(
                K=K,
                T=T,
                invT=T.inverse(),
                ray=ray,
                z=one * 5,
                valid=one.bool(),
                ok=one.bool(),
                sources=[j for j in range(3) if j != i],
                gt=one.expand(3, -1, -1),
            )
        result = match.verify(views[0], views, pixel=True)
        self.assertTrue(result["valid"][:, 1:7].all())
        # A shorter, narrower source must use its own grid for sampling.
        for field in ("ray", "z", "valid", "ok"):
            views[2][field] = views[2][field][..., :4, :8]
        rect = match.verify(views[0], views, pixel=True)["valid"]
        self.assertTrue(rect[:4, 1:6].all())
        self.assertFalse(rect[4:].any())
        self.assertFalse(rect[:, 6:].any())
        views[2]["valid"].zero_()
        self.assertFalse(match.verify(views[0], views, pixel=True)["valid"].any())
        rows = torch.zeros(1, 22)
        rows[:, 4] = 2.0
        r = dict(
            selected=torch.tensor([[True]]),
            ok=torch.tensor([[True]]),
            z=torch.ones(1, 1),
            label=torch.ones(1, 1),
        )
        _, keep = coverage.select(
            rows, {0: r}, NS(model_name="background"), NS(log=lambda *a, **kw: None)
        )
        self.assertFalse(keep.any())
        self.assertFalse(r["eligible_h"].any())

    def test_plan_releases_images_after_packing(self):
        # Include a zero-row view and a cropped view with a non-contiguous camera ID.
        from unittest.mock import patch

        one = torch.ones(1, 2)
        rgb = torch.tensor([[[0.3, 0.4]], [[0.2, 0.5]], [[0.6, 0.9]]])
        r = dict(
            camera=NS(image_width=2, original_image=rgb),
            selected=one.bool(), local=one.bool(), need=one * 4,
            z=one, label=one, carry=one * 0, ray=torch.stack([one * 0.05, one * 0, one]),
            K=torch.eye(3), T=torch.eye(4), invT=torch.eye(4),
            pm_normal=torch.stack([one * 0, one * 0, one]),
        )
        views = {3: r, 5: dict(r, selected=~one.bool()), 17: dict(r, gt=rgb, x0=0, y0=0)}
        expected = torch.cat([write.rows_of(i, dict(v, gt=rgb)) for i, v in views.items()])
        cloud = NS(model_name="background", _xyz=torch.zeros(1, 3))
        ctx = NS(clouds={"background": cloud}, log=lambda *args, **kw: None)
        indices, _ = coverage.select(expected, views, cloud, ctx)
        fake = NS(distCUDA2=lambda xyz: torch.ones(len(xyz)))
        with patch.dict("sys.modules", {"simple_knn._C": fake}):
            _, rows, _ = write.plan(ctx, "background", views)
        self.assertTrue(torch.equal(expected[indices], rows))
        history = {}
        state.remember(history, views, -1)
        self.assertEqual(set(history), {(3, -1), (17, -1)})
        for v in views.values():
            self.assertNotIn("need", v)
            self.assertNotIn("pm_normal", v)

    def test_fisher(self):
        h, w = 32, 42
        one = torch.ones(h, w)
        im = torch.arange(w).float()[None, :].expand(h, w) / w
        views = {}
        for i in (1, 4, 9):
            T = torch.eye(4)
            T[0, 3] = i * 0.1
            K = torch.tensor([[30.0, 0, 21], [0, 30, 16], [0, 0, 1.0]])
            views[i] = dict(
                gt=im.expand(3, -1, -1),
                ok=one.bool(),
                T=T,
                invT=T.inverse(),
                K=K,
                invK=K.inverse(),
                depth=one * 5,
                prior=one * 6,
                score=one * 4,
                noise=0.05,
                uv=torch.tensor([[19, 16]]),
            )
        choices = fisher.select(views, None)
        self.assertEqual(choices, {1: [4, 9], 4: [1, 9], 9: [1, 4]})
        self.assertEqual(match.labels(one, one.int()).unique().tolist(), [1])
        # No change within overlap. Points outside the source cannot get support
        # from the padding used by the batched sampler.
        for k in ("gt", "ok", "depth", "prior", "score"):
            views[9][k] = views[9][k][..., :24, :35]
        self.assertEqual(fisher.select(views, None), choices)
        views[1]["uv"] = torch.tensor([[19, 25]])
        self.assertFalse(any(fisher.select(views, None).values()))

    def test_cache_resume(self):
        cameras = [
            NS(id=i, image_name=str(i), image_width=120, image_height=64, meta={"is_val": False})
            for i in [2, 5, 9, 11]
        ]
        cfg = NS(
            data=NS(type="Waymo", cameras=[0], vggt_predictions="foo.npz"),
            source_path=".",
            model_path=".",
            optim=NS(skip_view_selection=False),
            render=NS(render_normal=True),
        )

        def create():
            return Completion(cfg, NS(obj_list=[], background=None), None, cameras)

        a, b = create(), create()
        stack = cameras.copy()
        a.shuffle(stack)
        consumed = stack.pop()
        b.restore(a.snapshot(stack, {consumed.id: {}}))
        self.assertEqual(stack, b.remaining)
        a.shuffle(stack)
        b.shuffle(b.remaining)
        self.assertEqual(stack, b.remaining)
        cfg.data.cameras = [0, 3]
        for n, c in enumerate(cameras):
            c.meta.update(frame=n // 2, cam=cfg.data.cameras[n % 2])
        from unittest.mock import patch
        with patch.object(Completion, "log"):
            multi = create()
            self.assertEqual(len(multi.views), 4)
            cameras[3].meta["cam"] = 0
            with self.assertRaisesRegex(ValueError, "duplicate"):
                create()


if __name__ == "__main__":
    unittest.main()
