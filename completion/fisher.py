"""Paired sparse photometric Fisher routing on the training stack.

Partition the training stack into mutually measuring groups, still producing one source list per image.
"""

from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F


def utility(t):
    return torch.log1p(t)


def _features(rows):
    # Build the four-channel bank in small
    # batches so there is no full size copy of the RGB stack or gradients.
    n = len(rows)
    # The bank uses a common origin. Pad only below/right, and carry
    # the true source bounds into _measure so padding can never vote.
    h, w = map(max, zip(*(r["ok"].shape for r in rows)))

    def pad(x):
        if x.shape == (h, w):
            return x
        return F.pad(x, (0, w - x.shape[1], 0, h - x.shape[0]))

    bank = rows[0]["ok"].new_empty((n, 4, h, w), dtype=torch.float32)
    dx = bank.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    kernel = torch.stack([dx, dx.T])[:, None]
    for s in range(0, n, 8):
        part = rows[s : s + 8]
        gray = torch.stack([pad(r["gray"] if "gray" in r else r["gt"].mean(0)) for r in part]).float()
        out = bank[s : s + len(part)]
        out[:, 0] = gray
        out[:, 1:3] = F.conv2d(gray[:, None], kernel, padding=1)
        out[:, 3] = torch.stack([pad(r["ok"]) for r in part])
    return bank


def _measure(i, r, bank, K, T, sizes):
    """F/lambda and one-percent log-depth displacement at each hypothesis."""
    n, _, h, w = bank.shape
    uv = torch.as_tensor(r["uv"], device=bank.device, dtype=torch.long).reshape(-1, 2)
    x, y = uv.T
    # Keep two explanations for an uncertain pixel. The two sources must
    # support the SAME hypothesis. Never sum votes across different depths.
    d = torch.stack([r["prior"][y, x], r["depth"][y, x]], 1).float()
    good = (d > 0) & d.isfinite()
    score = r["score"][y, x].float().clamp_min(0)
    weights = score[:, None] * good / good.sum(1, keepdim=True).clamp_min(1)
    d = torch.where(good, d, 1.0).flatten()
    offsets = uv.new_tensor([(a, b) for b in (-2, 0, 2) for a in (-2, 0, 2)])
    patch = uv[:, None, :] + offsets
    px, py = patch.unbind(-1)
    rh, rw = r["ok"].shape
    inside = ((px >= 1) & (px < rw - 2) & (py >= 1) & (py < rh - 2)).all(1)
    ref = bank[i][:, py.clamp(0, h - 1), px.clamp(0, w - 1)]
    inside &= (ref[3] > 0.99).all(1)
    centered = (ref[0] - ref[0].mean(1, keepdim=True)).repeat_interleave(2, 0)
    rays = torch.cat([patch, torch.ones_like(patch[..., :1])], 2).float() @ r["invK"].T
    rays = rays.repeat_interleave(2, 0)
    pose = T @ r["invT"]
    P = K @ pose[:, :3]
    # q = pi(K R ray + rho K t), rho=1/d, eta=rho/rho0.
    t = P[:, None, None, :, 3] / d[None, :, None, None]
    q = (rays.flatten(0, 1) @ P[:, :, :3].transpose(1, 2)).reshape(n, -1, 9, 3) + t
    z = q[..., 2:].clamp_min(1.0e-8)
    xy = q[..., :2] / z
    deriv = (t[..., :2] - xy * t[..., 2:]) / z
    grid = xy * bank.new_tensor([2 / (w - 1), 2 / (h - 1)]) - 1.0
    values = F.grid_sample(bank, grid, align_corners=True)
    u, v = xy.unbind(-1)
    sh, sw = sizes.T[:, :, None, None]
    valid = (
        (q[..., 2] > 0) & (u >= 1) & (u < sw - 2) & (v >= 1) & (v < sh - 2)
        & (values[:, 3] > 0.99)
    ).all(2)
    valid &= (inside[:, None] & good).flatten()[None]
    valid[i] = False
    # Same non-parallel-ray test as PM round-trip verification.
    a = rays[:, 4] @ pose[:, :3, :3].transpose(1, 2)
    b = a + pose[:, None, :3, 3] / d[None, :, None]
    valid &= torch.linalg.cross(a, b, dim=-1).square().sum(-1) >= (
        1.0e-6 * a.square().sum(-1) * b.square().sum(-1)
    )
    src = values[:, 0] - values[:, 0].mean(2, keepdim=True)
    corr = (src * centered).sum(2) / (src.square().sum(2) * centered.square().sum(1)).clamp_min(
        1.0e-12
    ).sqrt()
    jac = values[:, 1] * deriv[..., 0] + values[:, 2] * deriv[..., 1]
    jac = jac - jac.mean(2, keepdim=True)
    fisher = corr.square() * jac.square().sum(2) / (0.05**2 + (src - centered).square().mean(2))
    info = torch.where(valid & (corr > 0.5) & fisher.isfinite(), fisher, 0.0) * r["noise"] ** 2
    shift = 0.01 * deriv[:, :, 4].norm(dim=-1)
    return info, weights.flatten(), torch.where(info > 0, shift, 0.0)


def _groups(pair, active):
    """Seed by mutually informative triples and extend without reusing views."""
    scale = pair.max(axis=(1, 2), keepdims=True)
    rel = pair / np.where(scale > 0, scale, 1.0)
    triple = (rel * rel.transpose(1, 0, 2) * rel.transpose(2, 1, 0)) ** (1.0 / 3)
    free = set(np.flatnonzero(active).tolist())
    groups = []
    while len(free) >= 3:
        seed = np.unravel_index(triple.argmax(), triple.shape)
        if triple[seed] <= 0:
            break
        # Do not strand one or two images when a 3+3 or 4+3 split fits.
        size = len(free) if len(free) <= 5 else min(5, len(free) - 3)
        group = list(map(int, seed))
        free.difference_update(group)
        while len(group) < size:
            gain = sum(triple[a, b] for a, b in combinations(group, 2))
            j = max(sorted(free), key=lambda k: gain[k])
            if gain[j] <= 0:
                break
            group.append(j)
            free.remove(j)
        groups.append(group)
        triple[group] = 0.0
        triple[:, group] = 0.0
        triple[:, :, group] = 0.0
    return groups


def _independent(info, weights):
    # One pair tensor per reference bounds the peak temporary storage.
    n = len(info)
    pairs = info.new_zeros((n, n, n))
    for i, f in enumerate(info):
        # Tile only temporary source pairs. Every source and every
        # hypothesis still participates, with the same reduction order.
        block = max(1, (32 * 1024**2) // max(f.numel(), 1))
        for j in range(0, n, block):
            part = f[j:j+block, None]
            shared = (part > 0) & (f[None] > 0)
            gain = torch.where(shared, utility(part + f[None]), 0.0)
            pairs[i, j:j+block] = 0.5 * (gain * weights[i]).sum(-1)
            del shared, gain
        pairs[i].fill_diagonal_(0)
    # A source with no measurable pair cannot provide a reverse PM table.
    pair = pairs.cpu().numpy()
    active = np.ones(n, dtype=bool)
    while True:
        keep = pair.max(axis=(1, 2)) > 0
        if np.array_equal(active, keep):
            break
        active = keep
        pair[:, ~active] = 0.0
        pair[:, :, ~active] = 0.0
    best = pair.reshape(n, -1).argmax(1)
    ar = torch.arange(n, device=info.device)
    use = torch.as_tensor(active, device=info.device)
    mask = torch.zeros((n, n), dtype=torch.bool, device=info.device)
    for a in (best // n, best % n):
        mask[ar, torch.as_tensor(a, device=info.device)] = use
    for _ in range(2):
        picked = torch.where(mask[:, :, None], info, 0.0)
        count = (picked > 0).sum(1, keepdim=True)
        total = picked.sum(1, keepdim=True)
        old = torch.where(count >= 2, utility(total), 0.0)
        new = torch.where(count + (info > 0) >= 2, utility(total + info), 0.0)
        gain = ((new - old) * weights[:, None]).sum(-1)
        gain.masked_fill_(mask | ~use[None], 0.0)
        value, index = gain.max(1)
        mask[ar, index] |= use & (value > 0)
    return mask, pair, active


def _metrics(info, weights, shift, mask):
    chosen = mask[:, :, None] & (info > 0)
    covered = chosen.sum(1) >= 2
    gain = 0.5 * (weights * covered * utility((info * chosen).sum(1))).sum(1)
    count = covered.reshape(len(info), -1, 2).any(-1).sum(1)
    # The weaker of the two strongest baselines limits two-source evidence.
    second = (shift * chosen).topk(2, dim=1).values[:, 1]
    disp = (weights * second).sum(1) / (weights * covered).sum(1).clamp_min(1.0e-12)
    return torch.stack([gain, count, disp], 1).cpu().numpy()


@torch.no_grad()
def select(views, log):
    """Return {reference_id: [source_id, ...]} from only the provided views."""
    ids = sorted(views)
    n = len(ids)
    rows = [views[i] for i in ids]
    width = max((2 * len(r["uv"]) for r in rows), default=0)
    if n < 3 or not width:
        return {i: [] for i in ids}
    bank = _features(rows)
    sizes = bank.new_tensor([r["ok"].shape for r in rows])
    K, T = [torch.stack([r[k] for r in rows]) for k in ("K", "T")]
    info = bank.new_zeros((n, n, width))
    weights = bank.new_zeros((n, width))
    shift = torch.zeros_like(info)
    for i, r in enumerate(rows):
        k = len(r["uv"]) * 2
        if k:
            info[i, :, :k], weights[i, :k], shift[i, :, :k] = _measure(i, r, bank, K, T, sizes)
    del bank
    own, pair, active = _independent(info, weights)
    grouped = True
    groups = _groups(pair, active) if grouped else []
    chosen = own.cpu().numpy().copy()
    # If no mutually supported triple is left, keep the independent lists.
    for group in groups:
        chosen[group] = False
        chosen[np.ix_(group, group)] = True
    np.fill_diagonal(chosen, False)
    result = {ref: [int(ids[j]) for j in np.flatnonzero(chosen[i])] for i, ref in enumerate(ids)}
    stats = _metrics(info, weights, shift, own)
    actual = (
        _metrics(info, weights, shift, torch.as_tensor(chosen, device=info.device))
        if grouped
        else stats
    )
    if log is not None:
        for i, ref in enumerate(ids):
            log(
                "fisher",
                ref=int(ref),
                sources=result[ref],
                queries=len(rows[i]["uv"]),
                gain=float(actual[i, 0]),
                covered=int(actual[i, 1]),
                shift1pct=float(actual[i, 2]),
                own_gain=float(stats[i, 0]),
                own_covered=int(stats[i, 1]),
                own_shift1pct=float(stats[i, 2]),
            )
        log(
            "fisher_summary",
            grouped=grouped,
            groups=[[int(ids[j]) for j in g] for g in groups],
            active=int(active.sum()),
            queries=int(sum(len(r["uv"]) for r in rows)),
            gain=float(actual[:, 0].sum()),
            own_gain=float(stats[:, 0].sum()),
            covered=int(actual[:, 1].sum()),
            own_covered=int(stats[:, 1].sum()),
        )
    return result
