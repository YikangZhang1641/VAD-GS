"""Measure missing surface support on a frozen scene before any writes."""

import torch

from . import match, rigid
from .supply import reconcile


def gain(t, r, fresh, z):
    import diff_gaussian_rasterization as ras

    from .state import isolated

    c = t.views[r["camera"].id]
    assert not c.meta["is_val"]
    out = z.new_zeros(z.shape)
    y, x = torch.where(fresh & r["ok"])
    if not y.numel():
        return out
    u = y + r.get("y0", 0)
    v = x + r.get("x0", 0)
    ref = z.new_zeros((c.image_height, c.image_width))
    ref[u, v] = z[y, x]
    R = t.renderer
    with isolated(t), torch.random.fork_rng(devices=[0]):
        R.measure_coverage = True
        ras.measurement = torch.stack((ref, torch.full_like(ref, -2.0), ref))
        try:
            p = R.render(c, t.model)
            out[y, x] = (1 - p["acc"][0, u, v] + p["depth_moment"][0, u, v]).clamp(0, 1)
        finally:
            ras.measurement = None
            R.measure_coverage = False
    return out


def rerun(r, views, vehicle):
    h = r["memory"]
    if not (h > 0).any():
        return torch.zeros_like(h), torch.zeros_like(h)
    if vehicle:
        q = dict(r, z_raw=h, valid_raw=h > 0)
        rigid._verify(q, views)
    else:
        q = match.verify(dict(r, z=h, valid=h > 0), views, pixel=True)
    return q["agree"], q["views"]


def pack(t, groups):
    from collections import defaultdict

    group = defaultdict(list)
    for views in groups:
        for r in views.values():
            group[r["camera"].id].append(r)
    calls = 0
    for f, rows in group.items():
        cam = t.views[f]
        surface = rows[0]["z"].new_zeros((cam.image_height, cam.image_width))
        for r in rows:
            y, x = torch.where(r["ok"] & r["valid"])
            u, v = y + r.get("y0", 0), x + r.get("x0", 0)
            z = torch.where(r["direct"][y, x], r["laser"][y, x], r["z"][y, x])
            surface[u, v] = z
        if (surface > 0).any():
            calls += 1
            out = gain(t, dict(camera=cam, ok=surface > 0), surface > 0, surface)
            for r in rows:
                r["_packed"] = surface, out

    t.log("pack", calls=calls)


def query(t, r, fresh, z):
    env = r.pop("_packed", None)
    if env is None:
        return gain(t, r, fresh, z)
    surf, im = env
    y, x = torch.where(fresh & r["ok"])
    out = torch.zeros_like(z)
    if not y.numel():
        return out
    u, v = y + r.get("y0", 0), x + r.get("x0", 0)
    if not torch.equal(surf[u, v], z[y, x]):
        t.log("fallback", ref=int(r["camera"].meta["frame"]))
        return gain(t, r, fresh, z)
    out[y, x] = im[u, v]
    return out


def evaluate(t, r, views, vehicle):
    h = r["memory"]
    valid = r["verified"] & r["ok"]
    z = torch.where(r["direct"], r["laser"], r["z"])
    agree, seen = rerun(r, views, vehicle)
    fresh, carry, conflict, opposed = reconcile(h, z, valid, agree, seen, r["direct"])
    score = query(t, r, fresh, z) / 0.01
    active = fresh & (score > 1)
    hold = carry | (fresh & ~active & (h > 0))
    r["carry"] = torch.where(hold, torch.where(fresh, z, h), 0.0)
    r["z"] = torch.where(fresh & r["direct"], z, r["z"])
    r.update(verified=fresh, score=score, claim=(score - 1.0).clamp_min(0))
    keep = active
    lab, z = r["label"], r["z"]
    local = torch.zeros_like(keep)
    for dim in (0, 1):
        p = keep.narrow(dim, 1, lenrange := keep.shape[dim] - 1) & keep.narrow(dim, 0, lenrange)
        p &= lab.diff(dim=dim) == 0 if lab.dtype != torch.bool else lab.diff(dim=dim).logical_not()
        p &= z.diff(dim=dim).abs() <= 0.01 * z.narrow(dim, 0, lenrange)
        local.narrow(dim, 1, lenrange).logical_or_(p)
        local.narrow(dim, 0, lenrange).logical_or_(p)
    r.update(selected=keep, local=local, need=score)
