"""Depth-only proposal score. The only direct range input is retained training lidar."""

import torch
import torch.nn.functional as F


def error(d, a, z):
    # Predicted hit with probability a, escape to an unknown layer otherwise.
    a = a.clamp(0, 1)
    ok = (d > 0) & d.isfinite()
    return torch.where(ok, (1 - a) + a * (d - z).abs() / torch.maximum(z, d).clamp_min(1.0e-7), 1.0)


def score(r, vehicle):
    d, a, valid = r["depth"], r["acc"], r["ok"]
    laser = r["laser"]
    dense = r["dense"]
    direct = valid & (laser > 0) & laser.isfinite()
    if vehicle:
        direct &= (laser >= r["near"]) & (laser <= r["far"])
    use = valid & (dense > 0) & dense.isfinite()

    # Do not spread a sparse lidar return to the surrounding eight pixels.
    def mean(x):
        return F.avg_pool2d(x.float()[None], 3, 1, 1)[0]

    raw = error(d, a, dense) / r["noise"]
    sm = mean(torch.where(use, raw, 0.0)) / mean(use).clamp_min(1.0e-7)
    mass = torch.where(direct, error(d, a, laser) / 0.01, torch.where(use, sm, 0.0))
    peak, idx = F.max_pool2d(mass[None], 32, 32, return_indices=True, ceil_mode=True)
    j = idx[peak > 1]
    w = d.shape[1]
    r.update(
        score=mass,
        claim=(mass - 1.0).clamp_min(0),
        uv=torch.stack((j % w, j // w), 1),
        direct=direct,
    )


def background(r, prediction):
    r["omega"] = prediction
    r["voxel"] = torch.as_tensor(
        r["camera"].guidance["bkgd_voxel"][0], device=r["depth"].device, dtype=r["depth"].dtype
    )
    r["dense"] = torch.where(prediction > 0, prediction, r["voxel"])


def actor(r):
    h, w = r["ok"].shape
    l, u = r["x0"], r["y0"]
    im = r["camera"].guidance["lidar_depth"][0].to(r["depth"])
    x0, y0 = max(0, l), max(0, u)
    x1, y1 = min(im.shape[1], l + w), min(im.shape[0], u + h)
    q = r["laser"] = torch.zeros_like(r["depth"])
    q[y0 - u : y1 - u, x0 - l : x1 - l] = im[y0:y1, x0:x1]
    r["dense"] = r["prior"]


def screen(r, history, owner=-1):
    """Score one full image or actor crop, with the previous verified surface."""
    vehicle = owner != -1
    score(r, vehicle)
    previous = history.get((int(r["camera"].id), owner))
    z = torch.zeros_like(r["depth"])
    r["memory"] = z
    if previous is None:
        return
    width = r["camera"].image_width
    p, h = previous.to(z.device).T
    x = (p.long() % width) - r.get("x0", 0)
    y = (p.long() // width) - r.get("y0", 0)
    k = (x >= 0) & (x < z.shape[1]) & (y >= 0) & (y < z.shape[0])
    z[y[k], x[k]] = h[k]
    good = (z > 0) & z.isfinite() & r["ok"] & ~r["direct"]
    if vehicle:
        good &= (z >= r["near"]) & (z <= r["far"])
    z[~good] = 0
    r["prior"] = torch.where(good, z, r["prior"])
    r["dense"] = torch.where(good, z, r["dense"])
    if not vehicle:
        r["available"] |= good
    score(r, vehicle)
    values = torch.where(good, error(r["depth"], r["acc"], z) / 0.01, r["score"])
    peak, idx = F.max_pool2d(values[None], 32, 32, return_indices=True, ceil_mode=True)
    j = idx[peak > 1]
    w = z.shape[1]
    r.update(score=values, claim=(values - 1.0).clamp_min(0), uv=torch.stack([j % w, j // w], 1))
