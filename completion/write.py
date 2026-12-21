"""Same score, identity and optimizer for static and rigid scenes."""

import torch

from . import coverage, initialize


def rows_of(i, r):
    y, x = torch.where(r["selected"])
    z = r["z"][y, x]
    T = r["invT"]
    X = (r["ray"][:, y, x].T * z[:, None]) @ T[:3, :3].T + T[:3, 3]
    # Rigid crops already have RGB; background RGB is needed only for the selected rows.
    colors = r.get("gt")
    if colors is None:
        colors = r["camera"].original_image.to(z).clamp(0, 1)
    return torch.cat(
        [
            torch.stack(
                [
                    x + r.get("x0", 0),
                    y + r.get("y0", 0),
                    z,
                    torch.full_like(z, 0.1),
                    r["need"][y, x],
                ],
                1,
            ),
            X,
            colors[:, y, x].T,
            torch.stack(
                [
                    z / r["K"][0, 0],
                    r["local"][y, x],
                    torch.full_like(x, i),
                    torch.zeros_like(z),
                    x,
                    y,
                ],
                1,
            ),
            initialize.describe(r, y, x, X),
        ],
        1,
    )


def plan(t, name, views):
    from simple_knn._C import distCUDA2

    m = t.clouds[name]
    # Allocate the final table once. Preserve the old view and row-major pixel order.
    sizes = torch.stack([r["selected"].sum() for r in views.values()]).tolist()
    if not sum(sizes):
        t.log("edit", model=name, n=0, written=0)
        return
    rows = next(iter(views.values()))["z"].new_empty((sum(sizes), 22))
    start = 0
    for (i, r), size in zip(views.items(), sizes):
        if size:
            rows[start:start+size].copy_(rows_of(i, r))
        start += size
        # Voting is complete for every view. Only the graph and history still need images.
        for key in tuple(r):
            if key not in ("z", "selected", "label", "carry", "camera", "x0", "y0"):
                del r[key]
    keep, supported = coverage.select(rows, views, m, t, sizes)
    w = rows[keep].contiguous()
    del rows, keep
    xyz = torch.cat([w[:, 5:8], m._xyz.detach()]).contiguous()
    scale = distCUDA2(xyz)[: len(w)].clamp_min(1e-7).sqrt()
    if supported is not None:
        t.log("isolation", before=len(w), removed=int((~supported).sum()))
        w, scale = w[supported], scale[supported]
    t.log("edit", model=name, n=start, written=len(w), local=int(w[:, 12].sum()))
    if len(w):
        return m, w, scale
