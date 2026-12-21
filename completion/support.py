"""Vehicle support selection on the premeasurement score. No truth data."""

import torch


def mass(score, ok):
    return torch.where(ok, (score - 1.0).clamp_min(0), 0.0)


def expected(utility, weight):
    return (utility * weight).sum(1) / weight.sum().clamp_min(1.0e-12)


def pass_gate(verified, score):
    return verified & (score > 1.0)


def assign(scores, ids):
    """A usable source must itself be able to return an independent PM table."""
    import numpy as np

    z = scores.detach().cpu().numpy().copy()
    np.fill_diagonal(z, 0.0)
    available = np.ones(len(ids), bool)
    while True:
        val = (z > 0).sum(1) >= 2
        if np.array_equal(val, available):
            break
        available = val
        z[:, ~val] = 0
    return [
        [ids[j] for j in np.argsort(-row, kind="stable") if row[j] > 0][:4] if good else []
        for row, good in zip(z, available)
    ]


def rank(views):
    ids = list(views)
    T = torch.stack([r["T"] for r in views.values()])
    K = torch.stack([r["K"] for r in views.values()])
    masks = torch.stack([r["ok"] for r in views.values()])
    n, h, w = masks.shape
    batch = torch.arange(n, device=T.device)[:, None]
    scores = T.new_zeros((n, n))
    for ref, r in enumerate(views.values()):
        if not len(r["uv"]):
            continue
        demand = mass(r["score"], r["ok"])
        x, y = r["uv"].T
        idx = y * w + x
        weight = demand.flatten()[idx]
        # Chunking bounds working memory without discarding a single request.
        total = T.new_zeros(n)
        for chunk in idx.split(4096):
            points = r["ray"].flatten(1)[:, chunk] * r["prior"].flatten()[chunk]
            transform = T @ r["invT"]
            t = transform[:, :3, 3:]
            p = K @ (transform[:, :3, :3] @ points + t)
            z = p[:, 2:].clamp_min(1.0e-6)
            uv = p[:, :2] / z
            u, v = uv.round().long().unbind(1)
            visible = (
                (p[:, 2] > 0)
                & (u >= 0)
                & (u < w)
                & (v >= 0)
                & (v < h)
                & masks[batch, v.clamp(0, h - 1), u.clamp(0, w - 1)]
            )
            face = r["_face"].flatten(1)[:, chunk]
            centres = -transform[:, :3, :3].transpose(1, 2) @ t
            visible &= ((centres - points) * face).sum(1) > 0
            kt = K @ t
            du = 0.01 * (uv * kt[:, 2:] - kt[:, :2]) / z
            shift2 = du.square().sum(1)
            utility = torch.where(visible, shift2 / (1 + shift2), 0.0)
            partial = demand.flatten()[chunk]
            total += expected(utility, partial) * partial.sum()
        scores[ref] = total / weight.sum().clamp_min(1.0e-12)
    for r, s in zip(views.values(), assign(scores, ids)):
        r["sources"] = s
