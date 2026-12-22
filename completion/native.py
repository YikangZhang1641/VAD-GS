"""Native Waymo return -> pixel -> nearest-Z. No model pose or actor trajectory is involved.
Coordinates follow half-open pixel cells. Sizes are (width, height)."""

import numpy as np


def camera_pixels(camera_projection, camera, size=None):
    """Return the camera's recorded (u,v) and validity for every row, either Waymo slot."""
    raw = np.asarray(camera_projection)
    if raw.ndim != 2 or raw.shape[1] not in (3, 6):
        raise ValueError("expected one or two camera triples per point")
    slots = raw.reshape(len(raw), raw.shape[1] // 3, 3)
    match = slots[:, :, 0] == camera
    if size is not None:
        match &= ((slots[:, :, 1:] >= 0) & (slots[:, :, 1:] < size)).all(2)
    uv = slots[np.arange(len(raw)), match.argmax(1), 1:]
    return uv.astype(np.int64), match.any(1)


def frame_observations(projection, sizes):
    """One point per return, with one or two native pixel observations.

    Return the union mask in scan order and per-camera (compact rows, pixels).
    A return seen by two cameras must not become two initial Gaussians.
    """
    obs = {c: camera_pixels(projection, c, size) for c, size in sizes.items()}
    keep = np.logical_or.reduce([ok for _, ok in obs.values()])
    return keep, {c: (np.flatnonzero(ok[keep]), uv[ok]) for c, (uv, ok) in obs.items()}


def sparse_depth(cloud, projection, extrinsic, camera, size):
    """One positive camera-Z value per native pixel. Keep the nearest return."""
    uv, ok = camera_pixels(projection, camera, size)
    z = (cloud[:, :3] - extrinsic[:3, 3]) @ extrinsic[:3, 2]
    ok &= (z > 0) & np.isfinite(z)
    out = np.full((size[1], size[0]), np.inf, np.float32)
    x, y = uv[ok].T
    np.minimum.at(out, (y, x), z[ok])
    mask = np.isfinite(out)
    return {"mask": mask, "value": out[mask]}
