"""Same score, identity and optimizer for static and rigid scenes."""

import torch

from . import coverage, initialize


def rows_of(i, r):
    y, x = torch.where(r["selected"])
    z = r["z"][y, x]
    T = r["invT"]
    X = (r["ray"][:, y, x].T * z[:, None]) @ T[:3, :3].T + T[:3, 3]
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
            r["gt"][:, y, x].T,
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
    rows = torch.cat([rows_of(i, r) for i, r in views.items()])
    if not len(rows):
        t.log("edit", model=name, n=0, written=0)
        return
    keep, supported = coverage.select(rows, views, m, t)
    w = rows[keep].contiguous()
    xyz = torch.cat([w[:, 5:8], m._xyz.detach()]).contiguous()
    scale = distCUDA2(xyz)[: len(w)].clamp_min(1e-7).sqrt()
    if supported is not None:
        t.log("isolation", before=len(w), removed=int((~supported).sum()))
        w, scale = w[supported], scale[supported]
    t.log("edit", model=name, n=len(rows), written=len(w), local=int(w[:, 12].sum()))
    if len(w):
        return m, w, scale
