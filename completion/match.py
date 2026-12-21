"""Shared-reference PatchMatch on the preceding training stack only."""

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def camera_for_static(c):
    """Reuse projected track boxes & sky only. No SAM label controls the gate."""
    v = copy.copy(c)
    v.guidance = {
        k: c.guidance[k]
        for k in ("sky_mask", "bkgd_voxel", "lidar_depth", "vggt_voxel_id", "obj_bound")
        if k in c.guidance
    }
    box = v.guidance["obj_bound"].bool()
    sky = v.guidance["sky_mask"].bool()
    v.guidance["dynamic_mask"] = (
        torch.where(box.to(sky.device), 0, 255).to(torch.uint8).expand(3, -1, -1)
    )
    return v


def cpu(a):
    if torch.is_tensor(a):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def gpu(a):
    return torch.as_tensor(a, device="cuda", dtype=torch.float32)


def robust(v, default):
    good = v[torch.isfinite(v)]
    return max(default, 1.4826 * float(good.abs().median())) if good.numel() else default


def priors(cameras, ids, fn):
    """Use exactly the already-present train-only predictions. Never use
    a held-out depth to set the metric scale or the estimated uncertainty."""
    import cv2

    out = {}
    with np.load(fn) as f:
        names = [Path(str(n)).stem for n in f["image_names"]]
        assert sorted(names) == sorted(cameras[i].image_name for i in ids)
        ds = f["depth"]
        tr = f.get("pixel_transform")
        for i in ids:
            v = cameras[i]
            idx = names.index(v.image_name)
            z = ds[idx].squeeze().astype(np.float32)
            if tr is not None:
                l, t, w, h, rw, rh, u, q = np.rint(tr[idx]).astype(int)
                z = z[q : q + rh, u : u + rw]
                if l or t:
                    arr = np.zeros((h + 2 * t, w + 2 * l), np.float32)
                    arr[t : t + h, l : l + w] = cv2.resize(z, (w, h))
                    z = arr
            z = gpu(cv2.resize(z, (v.image_width, v.image_height)))
            z = torch.where(z.isfinite() & (z > 0), z, 0.0)
            ok = (
                ~v.guidance["sky_mask"][0].bool().cuda() & ~v.guidance["obj_bound"][0].bool().cuda()
            )
            laser = gpu(v.guidance["lidar_depth"][0])
            k = ok & (z > 0) & (laser > 0) & laser.isfinite()
            scale = float((laser[k] / z[k]).median()) if k.any() else 0.0
            z = z * scale
            # Relative precision floor matches the native consistency test.
            noise = robust(z[k] / laser[k] - 1, 0.01) if scale else float("inf")
            out[i] = (z, noise, ok, laser, scale)
    return out


def make(c, render, prior):
    z, noise, static, laser, scale = prior
    vox = gpu(c.guidance["bkgd_voxel"][0])
    old = gpu(render["depth"][0])
    a = gpu(render["acc"][0])
    C = gpu(render["rgb"]).clamp(0, 1)
    I = gpu(c.original_image).clamp(0, 1)
    ref = torch.where(vox > 0, vox, z)
    ref = torch.where(laser > 0, laser, ref)
    rel = noise
    if not np.isfinite(rel):
        rel = 0.1
    available = (ref > 0) & ref.isfinite()
    H, W = static.shape
    K = gpu(c.K)
    T = gpu(c.world_view_transform.T)
    y, x = torch.meshgrid(
        torch.arange(H, device="cuda"), torch.arange(W, device="cuda"), indexing="ij"
    )
    rays = torch.stack([x, y, torch.ones_like(x)], 0).float()
    rays = (torch.linalg.inv(K) @ rays.reshape(3, -1)).view(3, H, W)
    return dict(
        camera=c,
        prior=ref,
        ok=static,
        laser=laser,
        noise=rel,
        rgb=C,
        gt=I,
        depth=old,
        acc=a,
        normal=gpu(render["normals"]),
        available=available,
        K=K,
        T=T,
        invK=torch.linalg.inv(K),
        invT=torch.linalg.inv(T),
        ray=rays,
        scale=scale,
    )


def proj(ref, source, d):
    H, W = d.shape
    T = source["T"] @ ref["invT"]
    R = T[:3, :3]
    t = T[:3, 3, None, None]
    J = (R @ ref["ray"].flatten(1)).reshape(3, H, W)
    U = J * d[None] + t
    V = (source["K"] @ U.flatten(1)).reshape(3, H, W)
    z = V[2]
    u, v = V[:2] / z.clamp_min(1.0e-6)
    inside = (z > 0) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    # sine of the angle between the ray from each of the camera centres
    cr = torch.linalg.cross(U, J, dim=0)
    par = cr.square().sum(0) >= 1.0e-6 * U.square().sum(0) * J.square().sum(0)
    grid = torch.stack([2 * u / (W - 1) - 1, 2 * v / (H - 1) - 1], -1)[None]
    return grid, inside & par, z, T, U


def sample(x, g):
    return F.grid_sample(x[None], g, align_corners=True, mode="bilinear", padding_mode="zeros")[0]


def initialize(r, views):
    """Let two source-tested initializations compete before CUDA propagation.
    A single sum over the common visible support, never two different masks.
    """
    d0 = r["depth"]
    d1 = r["prior"]
    take = torch.zeros_like(d0)
    gt = r["gt"].mean(0)
    for s in r["sources"]:
        other = views[s]
        inp = torch.stack((other["gt"].mean(0), other["ok"].float()))
        costs = []
        ok = r["ok"] & r["available"]
        for d in [d0, d1]:
            grid, k, *_ = proj(r, other, d)
            value, mask = sample(inp, grid)
            ok = ok & k & (mask > 0.999)
            costs.append((gt - value).abs())
        take += torch.where(ok, costs[0] - costs[1], 0.0)
    change = r["ok"] & r["available"] & ((d0 <= 0) | (F.avg_pool2d(take[None], 3, 1, 1)[0] > 0))
    seed = torch.where(change, d1, d0)
    measured = (r["laser"] > 0) & r["ok"]
    seed = torch.where(measured, r["laser"], seed)
    return seed, int(change.sum())


def propagate(i, r, views, cameras, dataset, pm):
    r["changed"] = 0
    if len(r["sources"]) >= 2:
        seed, r["changed"] = initialize(r, views)
        d, c, n = pm(
            i,
            r["sources"],
            seed,
            r["normal"],
            cameras,
            dataset,
            vehicle_name=None,
            reference_labels=r["label"],
        )
        if d is None:
            raise RuntimeError("PatchMatch failed")
        d = gpu(d)
        c = gpu(c)
        k = (
            r["ok"]
            & d.isfinite()
            & (d > 0)
            & (d != 300)
            & c.isfinite()
            & (c < 2)
            & gpu(n).isfinite().all(-1)
            & (gpu(n).norm(dim=-1) > 1.0e-6)
        )
        r["pm_normal"] = gpu(n).permute(2, 0, 1).contiguous()
    else:
        r["pm_normal"] = torch.zeros_like(r["normal"])
        d = torch.zeros_like(r["depth"])
        k = torch.zeros_like(r["ok"])
    measured = r["ok"] & (r["laser"] > 0)
    r["z"] = torch.where(measured, r["laser"], torch.where(k, d, 0.0))
    r["valid"] = k | measured


def verify(r, views, pixel=False, precision=False):
    """GPU round-trip, one forward table per train view. Unknown and occluded
    measurements abstain. No repeated merge of entire historic source groups."""
    d = r["z"]
    yes = r["valid"]
    weight = torch.zeros_like(d)
    count = torch.zeros_like(d)
    rgb = torch.zeros_like(r["gt"])
    sq = torch.zeros_like(d)
    dz2 = torch.zeros_like(d)
    assert not precision
    for j in r["sources"]:
        s = views[j]
        grid, ok, z, T, U = proj(r, s, d)
        if pixel:
            # Measure at the nearest supported source pixel centre. No
            # best-of-neighbours search and no interpolation across layers.
            pack = torch.cat([s["z"][None], s["valid"][None].float(), s["gt"], s["ray"]])
            q = F.grid_sample(pack[None], grid, align_corners=True, mode="nearest")[0]
            sd, known = q[:2]
            col = q[2:5]
            X = q[5:] * sd
        else:
            q = sample(torch.cat([s["z"][None], s["valid"][None].float(), s["gt"]]), grid)
            sd, known = q[:2]
            col = q[2:]
            X = U * (sd / z.clamp_min(1.0e-6))
        compare = yes & ok & (known > 0.999) & (sd > 0) & (z <= sd * 1.01)
        back = (T[:3, :3].T @ (X - T[:3, 3, None, None]).flatten(1)).view_as(U)
        uv = (r["K"] @ back.flatten(1)).view_as(U)
        repro = (uv[:2] / uv[2].clamp_min(1.0e-6)) - (r["K"] @ r["ray"].flatten(1)).view_as(U)[:2]
        diff = back[2] / d.clamp_min(0.01) - 1.0
        agree = compare & (repro.square().sum(0) < 4.0) & (diff.abs() < 0.01)
        count += compare
        weight += agree
        rgb += torch.where(agree[None], col, 0.0)
        sq += torch.where(agree, col.square().sum(0), 0.0)
        dz2 += torch.where(agree, diff.square(), 0.0)
    valid = yes & (weight >= 2) & (2 * weight >= count)
    n = weight.clamp_min(1.0)
    fitted = rgb / n
    var = (sq / n - fitted.square().sum(0)).clamp_min(0.0) / (weight - 1.0).clamp_min(1.0)
    confidence = weight / (count + 1.0)
    # No source colours for a bare laser return. It remains a PM seed and
    # an ordinary loss, never evaluate it using its own reference colour.
    return dict(
        other=fitted,
        var=var,
        d=d,
        nu2=0.01**2 + dz2 / n,
        valid=valid,
        conf=confidence,
        agree=weight,
        views=count,
    )


def labels(mask, tags):
    # The active SAM labels are local to each view. No cross-view index equality.
    if tags is None:
        return (mask > 0).byte()
    present = torch.bincount(tags.flatten().long(), minlength=256) > 0
    lut = present.cumsum(0)
    assert int(lut[-1]) < 255
    return torch.where(mask > 0, lut[tags.long()], 0).byte().contiguous()
