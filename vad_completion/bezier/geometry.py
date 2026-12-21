"""Map metric background positions and actor-local VAD-GS points to cubic controls."""

import math
import torch

from _vadgs.lib.utils.general_utils import (
    matrix_to_quaternion,
    quaternion_raw_multiply,
    quaternion_to_matrix,
)


@torch.no_grad()
def insert(model, fields, controls, group):
    """Use the host append for Adam. A VAD insertion must not erase pending native split statistics."""
    data = dict(
        control_points=controls,
        **{key: fields[key] for key in ("f_dc", "f_rest", "opacity", "scaling", "rotation")},
    )
    n = len(controls)
    old = len(model.get_group)
    if n == 0 or not 0 <= group <= model.group_num:
        raise ValueError("Invalid insertion target")
    groups = model.optimizer.param_groups
    if len(groups) != len(data) or {g["name"] for g in groups} != set(data):
        raise ValueError("Unexpected BézierGS optimizer layout")
    for g in groups:
        (p,) = g["params"]
        x = data[g["name"]]
        if (
            p.shape[0] != old
            or x.shape != (n, *p.shape[1:])
            or p.dtype != x.dtype
            or x.device != p.device
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Invalid insertion for " + g["name"])
        state = model.optimizer.state.get(p)
        if state is not None and any(state[k].shape != p.shape for k in ("exp_avg", "exp_avg_sq")):
            raise ValueError("Stale Adam state")
    ids = torch.cat((model.get_group, model.get_group.new_full((n,), group)))
    stats = (model.xyz_gradient_accum, model.denom, model.max_radii2D)
    if any(len(stat) != old for stat in stats):
        raise ValueError("Stale host densification buffers")
    model.densification_postfix(
        controls, data["f_dc"], data["f_rest"], data["opacity"], data["scaling"], data["rotation"]
    )
    model._group = ids
    for dst, src in zip((model.xyz_gradient_accum, model.denom, model.max_radii2D), stats):
        dst[:old].copy_(src)


def time_at(m, group, timestamp):
    t = m.trajectory_cp_tensor.new_tensor([[timestamp]])
    return m.BezierCoeff(t) @ m.cp_recorded_timestamp_2_bezier_t[group - 1]


def actor_controls(m, group, xyz, rotations, scale, timestamp):
    # Use exactly the host's chord-time parameterization and polynomial fitter.
    # A constant translation of all four controls pins the sample at the
    # observed frame even after training has adjusted the trajectory clock.
    times = m.world_bezier_time_map[group]
    curve_t = torch.cat(list(times.values()), dim=0)
    indices = [i for i, t in enumerate(times) if abs(t - timestamp) < 1e-6]
    if len(indices) != 1:
        raise ValueError("Ambiguous or missing actor timestamp")
    (i,) = indices
    offsets = torch.einsum("tij,nj->nti", rotations, xyz) * scale
    controls = m.generate_control_points(offsets, curve_t)
    weights = m.BezierCoeff(time_at(m, group, timestamp))
    return controls + (offsets[:, i : i + 1] - weights @ controls)


class Track:
    def __init__(self, group, rotations, ids):
        self.group = group
        self.rotations = rotations
        self.slots = {frame: i for i, frame in enumerate(ids)}

    def rotation(self, frame):
        return self.rotations[self.slots[frame]]


def match_groups(m, cameras, meta, basis):
    """Waymo IDs can be zero. The host reserves group zero for background and skips sparse tracks."""
    poses = m.get_control_points.new_tensor(meta["ego_frame_poses"])
    records = m.get_control_points.new_tensor(meta["obj_tracklets"])
    result = {}
    for group, trajectory in m.trajectory_dict.items():
        targets = torch.stack(list(trajectory.values()))
        candidates = []
        for key in meta["obj_meta"]:
            ids, col = torch.where(records[:, :, 0] == int(key))
            frames = ids.tolist()
            if [cameras[i].timestamp for i in frames] != list(trajectory):
                continue
            rows = records[ids, col]
            ego = poses[ids]
            xyz = (ego[:, :3, :3] @ rows[:, 1:4, None]).squeeze(-1) + ego[:, :3, 3]
            if not torch.allclose(basis.host(xyz), targets, atol=2e-5, rtol=0):
                continue
            R = ego[:, :3, :3] @ quaternion_to_matrix(rows[:, 4:8])
            candidates.append((int(key), Track(group, R, frames)))
        if len(candidates) != 1 or candidates[0][0] in result:
            raise ValueError(f"Cannot identify host trajectory {group} unambiguously")
        key, track = candidates[0]
        result[key] = track
    if len(result) != m.group_num:
        raise ValueError("Unmapped host trajectory")
    return result


class Live:
    scaling_activation = staticmethod(torch.exp)
    opacity_activation = staticmethod(torch.sigmoid)
    random_initialization = False
    deformable = False
    fourier_dim = 1  # BézierGS stores just the constant colour and spatial SH.

    def __init__(self, host, track_id=None):
        self.host, self.track_id = host, track_id
        self.model_name = "background" if track_id is None else f"obj_{track_id:03d}"
        self.group = 0 if track_id is None else host.tracks[track_id].group
        self.max_sh_degree = host.model.max_sh_degree
        if self.group:
            info = host.meta["obj_meta"][track_id]
            self.max_xyz = host.basis.t.new_tensor([info[k] for k in ("length", "width", "height")]) / 2
            self.min_xyz = -self.max_xyz

    @property
    def _xyz(self):
        h = self.host
        if not self.group:
            return h.basis.world(h.model.get_control_points[h.model.get_group == 0, 0])
        # The official log asks for counts on absent actors, too. Only the
        # actual reference pose is used for overlap tests and insertions.
        track = h.tracks[self.track_id]
        frame = h.reference.id if h.reference.id in track.slots else next(iter(track.slots))
        param = time_at(h.model, self.group, h.cameras[frame].timestamp)
        offset = h.model.predict_xyz(param, self.group)
        return offset @ (h.basis.R @ track.rotation(frame)) / h.basis.scale

    get_xyz = _xyz

    def rotation(self):
        if self.group:
            return self.host.basis.R @ self.host.tracks[self.track_id].rotation(self.host.reference.id)
        return self.host.basis.R

    @property
    def _opacity(self):
        m = self.host.model
        return m._opacity[m.get_group == self.group]

    @property
    def _scaling(self):
        m = self.host.model
        return m._scaling[m.get_group == self.group] - math.log(self.host.basis.scale)

    @property
    def get_scaling(self):
        return self._scaling.exp()

    @property
    def get_rotation(self):
        m = self.host.model
        return quaternion_raw_multiply(
            matrix_to_quaternion(self.rotation().T), m.get_rotation[m.get_group == self.group]
        )

    def append(self, batch):
        h = self.host
        if not self.group:
            controls = h.basis.host(batch.xyz).unsqueeze(1).repeat(1, 4, 1)
        else:
            t = h.cameras[h.reference.id].timestamp
            R = h.basis.R @ h.tracks[self.track_id].rotations
            controls = actor_controls(h.model, self.group, batch.xyz, R, h.basis.scale, t)
        fields = dict(batch.tensors)
        fields["scaling"] = fields["scaling"] + math.log(h.basis.scale)
        fields["rotation"] = quaternion_raw_multiply(
            matrix_to_quaternion(self.rotation()), fields["rotation"]
        )
        insert(h.model, fields, controls, self.group)
        return controls
