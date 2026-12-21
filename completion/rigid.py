"""Train-view PatchMatch in each rigid actor's own coordinate system.

The only scene state read here is the preceding stack's normalized render
cache, calibrated cameras, instance masks, and the renderer's actor poses and
boxes. Neither a point cloud nor a visibility table is required. No edits to
the model or to camera guidance are made.
"""

from itertools import product

import torch
import torch.nn.functional as F


def _bounds(c, T, half, track_id):
    """Clip the search for mask pixels to the projected 3D box."""
    h, w = c.original_image.shape[-2:]
    corners = half.new_tensor(list(product((-1, 1), repeat=3))) * half
    p = (corners @ T[:3, :3].T + T[:3, 3]) @ c.K.T
    if not torch.isfinite(p).all() or p[:, 2].max() <= 0.1:
        return None
    if p[:, 2].min() <= 0.1:
        left, top, right, bottom = 0, 0, w, h
    else:
        uv = p[:, :2] / p[:, 2:]
        left, top = uv.amin(0).floor().clamp_min(0).long().tolist()
        right, bottom = (uv.amax(0).ceil().long() + 1).tolist()
        right, bottom = min(right, w), min(bottom, h)
    if right <= left or bottom <= top:
        return None
    roi = (slice(top, bottom), slice(left, right))
    dyn = c.guidance["dynamic_mask"][(slice(None),) + roi]
    mask = (dyn == track_id).any(0)
    mask &= ~c.guidance["sky_mask"][0][roi].to(mask.device).bool()
    y, x = mask.nonzero(as_tuple=True)
    if not x.numel():
        return None
    x, y = x + left, y + top
    box = torch.stack((x.min(), y.min(), x.max() + 1, y.max() + 1)).tolist()
    return box, x, y


def _intersection(T, invT, ray, half):
    """Slab test. Camera rays have z=1, so both limits are camera Z."""
    d = (invT[:3, :3] @ ray.flatten(1)).view_as(ray)
    origin = invT[:3, 3, None, None]
    radius = half[:, None, None]
    parallel = d.abs() < 1e-8
    safe = torch.where(parallel, 1.0, d)
    a, b = (-radius - origin) / safe, (radius - origin) / safe
    lo = torch.minimum(a, b).masked_fill(parallel, -torch.inf)
    hi = torch.maximum(a, b).masked_fill(parallel, torch.inf)
    near, face = lo.max(0)
    far = hi.amin(0)
    hit = (
        ~(parallel & (origin.abs() > radius)).any(0) & (near > 0.1) & (far >= near) & far.isfinite()
    )
    sign = -d.gather(0, face[None]).sign()
    normal = T[:3, :3][:, face] * sign
    return torch.where(hit, near, 0.0), torch.where(hit, far, 0.0), normal


def _view(c, render, T, half, bounds, h, w):
    (left, top, right, bottom), x, y = bounds
    H, W = c.original_image.shape[-2:]
    x0, y0 = (left + right - w) // 2, (top + bottom - h) // 2
    device = T.device

    def crop(img):
        a, b = max(x0, 0), max(y0, 0)
        u, v = min(x0 + w, W), min(y0 + h, H)
        data = img[:, b:v, a:u].to(device=device, dtype=torch.float32)
        pad = a - x0, x0 + w - u, b - y0, y0 + h - v
        # Replicate only image content at the original camera border. The
        # mask below is false at every padded pixel, including patch centres.
        return F.pad(data, pad, mode="replicate") if any(pad) else data.contiguous()

    mask = torch.zeros((h, w), dtype=torch.bool, device=device)
    mask[y.to(device) - y0, x.to(device) - x0] = True
    K = c.K.clone()
    K[0, 2] -= x0
    K[1, 2] -= y0
    invK, invT = torch.linalg.inv(K), torch.linalg.inv(T)
    v, u = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    xy = torch.stack((u, v, torch.ones_like(u))).float()
    ray = (invK @ xy.flatten(1)).view_as(xy)
    near, far, face_normal = _intersection(T, invT, ray, half)
    ok = mask & (near > 0)
    if not ok.any():
        return None
    gt = crop(c.original_image).clamp(0, 1)
    depth, acc = crop(render["depth"])[0], crop(render["acc"])[0]
    return dict(
        camera=c,
        x0=x0,
        y0=y0,
        T=T,
        invT=invT,
        K=K,
        invK=invK,
        ray=ray,
        gt=gt,
        rgb=crop(render["rgb"]).clamp(0, 1),
        depth=depth,
        acc=acc,
        normal=crop(render["normals"]),
        near=near,
        far=far,
        ok=ok,
        mask=mask,
        prior=torch.where(ok, near, 0.0),
        _face=face_normal,
        _gray=gt.mean(0),
    )


def _project(r, s, z):
    T = s["T"] @ r["invT"]
    d = (T[:3, :3] @ r["ray"].flatten(1)).view_as(r["ray"])
    X = d * z + T[:3, 3, None, None]
    p = (s["K"] @ X.flatten(1)).view_as(X)
    u, v = p[:2] / p[2].clamp_min(1e-6)
    h, w = s["ok"].shape
    inside = (p[2] > 0) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    grid = torch.stack((2 * u / (w - 1) - 1, 2 * v / (h - 1) - 1), -1)[None]
    return grid, inside, X, d, T


def _sample(pack, grid):
    return F.grid_sample(pack[None], grid, align_corners=True, mode="bilinear")[0]


def _initialize(r, views):
    """Compare entry and cached Z on exactly the same visible pixels."""
    old, prior = r["depth"], r["prior"]
    usable = r["ok"] & (r["acc"] >= 0.5) & (old >= r["near"]) & (old <= r["far"])
    improvement = torch.zeros_like(prior)
    for j in r["sources"]:
        s = views[j]
        pack = torch.stack((s["_gray"], s["ok"].float()))
        common = usable
        costs = []
        for z in (old, prior):
            grid, inside, *_ = _project(r, s, z)
            gray, mask = _sample(pack, grid)
            common = common & inside & (mask > 0.999)
            costs.append((gray - r["_gray"]).abs())
        improvement += torch.where(common, costs[1] - costs[0], 0.0)
    old_wins = usable & (F.avg_pool2d(improvement[None], 3, 1, 1)[0] > 0)
    r["seed"] = torch.where(old_wins, old, prior)
    normal = r["normal"]
    use_normal = old_wins & normal.isfinite().all(0) & (normal.norm(dim=0) > 1e-6)
    guess = torch.where(use_normal[None], normal, r["_face"])
    return torch.where(r["ok"][None], guess, 0.0).permute(1, 2, 0).contiguous()


def _propagate(r, views, pm):
    """lib.models.mvs.depth_propagation camera packing with local intrinsics."""
    normal = _initialize(r, views)
    h, w = r["ok"].shape
    if not r["sources"]:
        r.update(
            z_raw=torch.zeros_like(r["near"]),
            valid_raw=torch.zeros_like(r["ok"]),
            pcost=torch.full_like(r["near"], 2.0),
            pm_normal=torch.zeros_like(r["normal"]),
        )
        return
    # The upstream pybind wrapper multiplies the two inputs by .6 and 1.2.
    # Undo that widening for this actor. Final validity also tests each ray.
    limits = torch.stack((r["near"][r["ok"]].min() / 0.6, r["far"].max() / 1.2))
    shape = limits.new_tensor([h, w])
    images, masks, cameras = [], [], []
    for v in [r] + [views[j] for j in r["sources"]]:
        T = v["T"]
        row = torch.cat((T[:3, :3].flatten(), T[:3, 3], v["K"].flatten(), shape, limits))
        cameras.append(row[None].contiguous())
        images.append(v["_gray"].contiguous())
        masks.append((255 * v["ok"].byte()).contiguous())
    seed = r["seed"].contiguous()
    masks[0] = (masks[0] > 0).byte().contiguous()
    plane, cost = pm(images, masks, cameras, seed, torch.zeros_like(seed), normal)
    # CUDA returns the normal in the common (here, object) coordinate frame.
    normal = (plane[..., :3] @ r["T"][:3, :3].T).permute(2, 0, 1).contiguous()
    z = plane[..., 3]
    valid = (
        r["ok"]
        & z.isfinite()
        & (z != 300)
        & (z >= r["near"])
        & (z <= r["far"])
        & cost.isfinite()
        & (cost < 2)
        & normal.isfinite().all(0)
        & (normal.norm(dim=0) > 1e-6)
    )
    r.update(
        z_raw=torch.where(r["ok"] & z.isfinite(), z, 0.0),
        valid_raw=valid,
        pm_normal=torch.where(valid[None], normal, 0.0),
        pcost=cost,
    )


def _verify(r, views):
    """Independent PM maps, using the upstream geometric_evidence tests."""
    raw = r["valid_raw"]
    z = torch.where(raw, r["z_raw"], 0.0)
    count, agree = torch.zeros_like(z), torch.zeros_like(z)
    rgb, rgb2 = torch.zeros_like(r["gt"]), torch.zeros_like(z)
    dz2 = torch.zeros_like(z)
    for j in r["sources"]:
        s = views[j]
        grid, inside, X, d, T = _project(r, s, z)
        src_depth = torch.where(s["valid_raw"], s["z_raw"], 0.0)
        sample = _sample(torch.cat((src_depth[None], s["valid_raw"][None].float(), s["gt"])), grid)
        sd, known, color = sample[0], sample[1], sample[2:]
        cross = torch.linalg.cross(X, d, dim=0)
        parallax = cross.square().sum(0) >= 1e-6 * X.square().sum(0) * d.square().sum(0)
        compare = raw & inside & parallax & (known > 0.999) & (sd > 0) & (X[2] <= 1.01 * sd)
        scaled = X * (sd / X[2].clamp_min(1e-6)) - T[:3, 3, None, None]
        back = (T[:3, :3].T @ scaled.flatten(1)).view_as(X)
        delta = back / back[2].clamp_min(1e-6) - r["ray"]
        repro = (r["K"][:2] @ delta.flatten(1)).view(2, *z.shape)
        diff = back[2] / z.clamp_min(1e-6) - 1
        yes = compare & (repro.square().sum(0) < 4) & (diff.abs() < 0.01)
        count += compare
        agree += yes
        rgb += torch.where(yes[None], color, 0.0)
        rgb2 += torch.where(yes, color.square().sum(0), 0.0)
        dz2 += torch.where(yes, diff.square(), 0.0)
    valid = raw & (agree >= 2) & (2 * agree >= count)
    n = agree.clamp_min(1.0)
    other = rgb / n
    var = (rgb2 / n - other.square().sum(0)).clamp_min(0.0) / (agree - 1).clamp_min(1.0)
    r.update(
        z=torch.where(valid, z, 0.0),
        valid=valid,
        agree=agree,
        views=count,
        other=other,
        var=var,
        conf=agree / (count + 1.0),
        nu2=0.01**2 + dz2 / n,
    )


@torch.no_grad()
def measure(cameras, gaussians, render_cache, log=None, *, noise, history):
    """Yield (model name, {camera.id: ROI}) once per measurable rigid model.

    Pass training cameras only and the previous stack's depth/acc-normalized
    render cache. ROI pixel (x, y) corresponds to (x+x0, y+y0) in the image.
    K and T project object coordinates into the ROI. Depth maps use camera Z,
    normals are in camera axes, and colours are float RGB in [0,1], CHW.
    valid_raw includes the instance, ray/box, finite plane and cost tests.
    valid additionally requires two source PM maps and geometric majority.
    Only valid pixels carry nonzero z. The prior and seed are never votes.
    """
    import patchmatch_cuda

    from lib.config import cfg
    from lib.models.mvs import get_actor_pose_world

    cameras = list(cameras)
    if any(c.meta.get("is_val", False) for c in cameras):
        raise ValueError("rigid.measure expects training cameras only")
    if len({int(c.id) for c in cameras}) != len(cameras):
        raise ValueError("duplicate training camera IDs")
    scale = float(cfg.data.get("box_scale", 1.0))
    for name in gaussians.obj_list:
        model = getattr(gaussians, name)
        if model.deformable:
            continue
        # waymo_utils scales length and width for training. Restore the
        # physical dimensions before deriving any candidate depth.
        candidates = []
        for c in cameras:
            if not model.start_frame <= c.meta["frame"] <= model.end_frame:
                continue
            if c.id not in render_cache:
                continue
            o2w = get_actor_pose_world(gaussians.actor_pose, model.track_id, c)
            T = c.world_view_transform.T @ o2w
            half = torch.as_tensor(model.bbox, device=T.device, dtype=T.dtype)
            half = half / T.new_tensor([2 * scale, 2 * scale, 2])
            bounds = _bounds(c, T, half, model.track_id)
            if bounds is not None:
                candidates.append((c, T, half, bounds))
        info = dict(
            model=name, random_init=bool(model.random_initialization), masked_views=len(candidates)
        )
        if len(candidates) < 3:
            if log:
                log("rigid", **info, reason="insufficient_masked_views")
            continue
        # The binding uploads every image using the reference pitch. Use
        # one common H,W per actor, with at least the NCC radius on all sides.
        boxes = [bounds[0] for _, _, _, bounds in candidates]
        w = (max(x2 - x1 for x1, _, x2, _ in boxes) + 10 + 31) // 32 * 32
        h = (max(y2 - y1 for _, y1, _, y2 in boxes) + 10 + 31) // 32 * 32
        views = {}
        for c, T, half, bounds in candidates:
            r = _view(c, render_cache[c.id], T, half, bounds, h, w)
            if r is not None:
                views[int(c.id)] = r
        if len(views) < 3:
            if log:
                log("rigid", **info, reason="insufficient_box_hits", nviews=len(views))
            continue
        from . import score, support

        for i, r in views.items():
            r["noise"] = noise[i]
            score.actor(r)
            score.screen(r, history, int(model.track_id))
        support.rank(views)
        for r in views.values():
            _propagate(r, views, patchmatch_cuda.run_propagation)
        for r in views.values():
            _verify(r, views)
            del r["_gray"], r["_face"]
        if log:
            keys = ("mask", "ok", "valid_raw", "valid")
            counts = torch.stack(
                [torch.stack([r[k].sum() for k in keys]) for r in views.values()]
            ).cpu()
            log(
                "rigid",
                **info,
                nviews=len(views),
                height=h,
                width=w,
                pm_calls=sum(bool(r["sources"]) for r in views.values()),
                sources={i: r["sources"] for i, r in views.items()},
                by_view={i: v for i, v in zip(views, counts.tolist())},
                **dict(zip(keys, counts.sum(0).tolist())),
            )
        yield name, views
