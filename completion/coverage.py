"""Weighted coverage on the finite set of still-suspicious surface observations.
No top-K, trial renders, view split, per-class patch or neighbourhood expansion.
"""

import torch


def cover(weight, left, right):
    """One-hop set cover. Self edges implicit. Parallel winners own every
    still-open request they touch. A covered centre cannot start a new edit.
    Marginal gains are recomputed on the remaining requests, never propagated
    transitively along a surface. No two simultaneous winners share a request.
    """
    n = len(weight)
    ids = torch.arange(n, device=weight.device)
    chosen = torch.zeros(n, dtype=torch.bool, device=weight.device)
    history = []
    open_ = weight > 0
    while len(ids):
        if not len(left):
            chosen[ids] = True
            history.append(torch.stack([weight[ids].sum(), weight.new_tensor(len(ids))]))
            break
        gain = weight.clone()
        gain.index_add_(0, left, weight[right])
        # lexicographic max (gain, id) on each open request
        best = gain.clone()
        best.scatter_reduce_(0, right, gain[left], "amax")
        tie = torch.where(gain == best, torch.arange(n, device=ids.device), -1)
        tie.scatter_reduce_(0, right, torch.where(gain[left] == best[right], left, -1), "amax")
        win = tie == torch.arange(n, device=ids.device)
        win[left[tie[right] != left]] = False
        pick = ids[win[ids]]
        if not len(pick):
            raise RuntimeError("coverage stalled")
        chosen[pick] = True
        open_[pick] = False
        open_[right[win[left]]] = False
        history.append(torch.stack((gain[pick].sum(), gain.new_tensor(len(pick)))))
        ids = ids[open_[ids]]
        k = open_[left] & open_[right]
        left, right = left[k], right[k]
    return chosen, torch.stack(history)


def cells(x):
    # Lossless integer indexing of the official 10 cm lattice. No world bounds.
    ijk = torch.floor(x.double() / 0.1).long()
    ijk -= ijk.amin(0)
    span = ijk.amax(0) + 1
    if float(span.double().prod()) >= 2**63:
        raise ValueError("cell span overflow")
    return (ijk[:, 0] * span[1] + ijk[:, 1]) * span[2] + ijk[:, 2]


def select(rows, views, m, t, sizes=None):
    # Weight a measurement by the remaining supply above the acceptance threshold.
    if sizes is None:
        sizes = [int(r["selected"].sum()) for r in views.values()]
    # Column 4 stores G / 0.01 for exactly these observations.
    excess = (rows[:, 4] - 1.0).clamp_min_(0.0)
    keys = cells(rows[:, 5:8])
    _, g = torch.unique(keys, sorted=True, return_inverse=True)
    del keys
    n = int(g.max()) + 1
    ids = torch.arange(len(rows), device=g.device)
    # Use the measured point nearest the weighted centroid, preserving colour and normal.
    x = rows[:, 5:8].double()
    w = excess.double()
    den = w.new_zeros(n).index_add_(0, g, w)
    centre = x.new_zeros((n, 3)).index_add_(0, g, w[:, None] * x) / den[:, None]
    sq = (x - centre[g]).square().sum(1)
    least = sq.new_full((n,), float("inf")).scatter_reduce_(0, g, sq, "amin")
    winner = g.new_full((n,), -1).scatter_reduce_(
        0, g, torch.where(sq == least[g], ids, -1), "amax"
    )
    assert (winner >= 0).all()
    del x, w, den, centre, sq, least, ids
    # Repeat observations register the same physical cell but may link to
    # different neighbours. A local edge requires an actual 3x3 observation,
    # same region, same layer. Isolated cells follow the global voxel route.
    mass = excess.new_zeros(n).index_add_(0, g, excess)
    del excess
    start = 0
    pairs = []
    for r in views.values():
        y, x = torch.where(r["selected"])
        length = len(y)
        lut = g.new_full(r["selected"].shape, -1)
        lut[y, x] = g[start : start + length]
        start += length
        z, lab = r["z"], r["label"]
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            a = (slice(0, -1 if dy else None), slice(1 if dx < 0 else 0, -1 if dx > 0 else None))
            b = (slice(dy, None), slice(max(dx, 0), -1 if dx < 0 else None))
            u, v = lut[a], lut[b]
            k = (
                (u >= 0)
                & (v >= 0)
                & (u != v)
                & (lab[a] == lab[b])
                & ((z[a] - z[b]).abs() <= 0.01 * torch.minimum(z[a], z[b]))
            )
            l, h = u[k], v[k]
            pairs.append(torch.minimum(l, h) * n + torch.maximum(l, h))
    assert start == len(g)
    joined = torch.cat(pairs)
    del pairs
    edges = torch.unique(joined)
    del joined
    p, q = edges // n, edges % n
    chosen, h = cover(mass, torch.cat((p, q)), torch.cat((q, p)))
    reduction = float(h[:, 0].sum() / mass.sum())
    assert abs(1 - reduction) < 0.0001, reduction
    t.log(
        "cover",
        model=m.model_name,
        pixels=len(g),
        cells=n,
        edges=len(edges),
        rounds=len(h),
        proxy_covered=reduction,
        first_gain=float(h[0, 0] / mass.sum()),
        first_picks=int(h[0, 1]),
    )
    if m.model_name == "background":
        # Reuse the exact cells and edges. No additional width or peer filter.
        linked = torch.zeros_like(chosen)
        linked[p] = True
        linked[q] = True
        multi = torch.bincount(g, minlength=n) > 1
        keep = (rows[winner[chosen], 12] > 0) | multi[chosen] | linked[chosen]
    else:
        keep = None
    del mass, edges, p, q
    eligible = torch.ones_like(chosen)
    if keep is not None:
        eligible[chosen] = keep
    offset = 0
    for r, size in zip(views.values(), sizes):
        r["eligible_h"] = eligible[g[offset : offset + size]]
        offset += size
    return winner[chosen], keep
