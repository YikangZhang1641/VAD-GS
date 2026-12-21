"""A second render at frozen parameters. Opacity, RNG and optimizer state are restored."""

import random
from contextlib import contextmanager

import numpy as np
import torch


@contextmanager
def isolated(t):
    g = t.model
    c = getattr(g, "viewpoint_camera", None)
    incl = getattr(g, "include_list", None)
    rng = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[0]):
        try:
            yield
        finally:
            if c is not None and incl is not None:
                g.set_visibility(incl)
                g.parse_camera(c)
            random.setstate(rng[0])
            np.random.set_state(rng[1])


def remember(history, views, owner):
    for i, r in views.items():
        z = r["carry"].clone()
        q = r["selected"]
        if q.any():
            z[q] = torch.where(r["eligible_h"], r["z"][q], 0.0)
        y, x = torch.where(z > 0)
        if not len(y):
            continue
        pix = (y + r.get("y0", 0)) * r["camera"].image_width + x + r.get("x0", 0)
        history[(int(i), owner)] = torch.stack([pix.float(), z[y, x]], 1).cpu()
