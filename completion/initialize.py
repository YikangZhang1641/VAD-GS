"""Attach geometry to each candidate before voxel ownership is decided."""

import torch
import torch.nn.functional as F


def describe(r, y, x, X):
    z = r["z"]
    n = r["pm_normal"][:, y, x].T
    n = torch.where(torch.isfinite(n).all(1, True), n, 0.0)
    # Both PM wrappers return camera-space normals. T maps model to camera.
    n = F.normalize(n @ r["T"][:3, :3], dim=1)
    count = z.new_zeros(len(x))
    distance = count.clone()
    height2 = count.clone()
    mask = r["selected"]
    for dy, dx in ((0, 1), (0, -1), (-1, 0), (1, 0)):
        u = (x + dx).clamp(0, z.shape[1] - 1)
        v = (y + dy).clamp(0, z.shape[0] - 1)
        valid = mask[v, u] & ((x != u) | (y != v)) & (r["label"][v, u] == r["label"][y, x])
        valid &= (z[v, u] - z[y, x]).abs() <= 0.01 * (z[y, x] if dx + dy > 0 else z[v, u])
        delta = (r["ray"][:, v, u] * z[v, u] - r["ray"][:, y, x] * z[y, x]).T @ r["T"][:3, :3]
        distance += torch.where(valid, delta.norm(dim=1), 0.0)
        height2 += torch.where(valid, (delta * n).sum(1).square(), 0.0)
        count += valid.float()
    assert torch.equal(count > 0, r["local"][y, x])
    return torch.cat(
        [
            n,
            (distance / count.clamp_min(1))[:, None],
            (height2 / count.clamp_min(1)).sqrt()[:, None],
        ],
        1,
    )


def initial(rows, scale):
    n = rows[:, 17:20]
    local = (rows[:, 12] > 0) & (rows[:, 20] > 0)
    # PM orientation is axial. Flip to a common hemisphere to avoid the antipodal singularity.
    normal = n.norm(dim=1) > 0.5
    n = F.normalize(torch.where((n[:, 2:3] < 0), -n, n), dim=1)
    rot = F.normalize(torch.stack((1 + n[:, 2], -n[:, 1], n[:, 0], n[:, 2] * 0.0), 1), dim=1)
    s = torch.where(local, rows[:, 20].clamp_min(1.0e-7**0.5), scale)
    axes = s[:, None].expand(-1, 3).clone()
    # Resolve axis ties so the normal is the shortest axis, even on round footprints.
    z = s * (1 - 16 * torch.finfo(s.dtype).eps)
    thickness = rows[:, 21].clamp_min(1.0e-7**0.5)
    z = torch.where(local, torch.minimum(z, thickness), z)
    axes[:, 2] = torch.where(normal, z, s)
    assert torch.isfinite(axes).all() and (axes > 0).all() and torch.isfinite(rot).all()
    assert torch.allclose(rot.norm(dim=1), torch.ones_like(scale), atol=1e-5)
    assert (axes.log().exp()[normal].argmin(1) == 2).all()
    w, x, y, h = rot[normal].T
    axis = torch.stack((2 * (x * h + w * y), 2 * (y * h - w * x), 1 - 2 * (x * x + y * y)), 1)
    assert ((axis * n[normal]).sum(1).abs() > 0.9999).all()
    return axes, rot


def apply_points(m, rows, scale):
    peak = rows[:, 3]
    from lib.utils.sh_utils import RGB2SH

    n = len(rows)
    axes, rot = initial(rows, scale)
    dc = rows.new_zeros((n, *m._features_dc.shape[1:]))
    dc[:, 0, :] = RGB2SH(rows[:, 8:11])
    data = {
        "xyz": rows[:, 5:8].contiguous(),
        "f_dc": dc,
        "f_rest": rows.new_zeros((n, *m._features_rest.shape[1:])),
        "opacity": torch.logit(peak[:, None]),
        "scaling": axes.log().contiguous(),
        "rotation": rot,
    }
    print(
        "INIT",
        m.model_name,
        n,
        "local",
        int(rows[:, 12].sum()),
        "rotated",
        int((rows[:, 17:20].norm(dim=1) > 0.5).sum()),
        "axis_medians",
        axes.median(0).values.tolist(),
        flush=True,
    )
    m.densification_postfix(
        {k: torch.nn.Parameter(x.requires_grad_(True)) for k, x in data.items()}
    )
