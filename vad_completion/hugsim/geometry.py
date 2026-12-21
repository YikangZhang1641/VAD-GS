"""Read HUGSIM's live tensors in the coordinate system used by VAD-GS."""
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from _vadgs.lib.models.gaussian_model import GaussianModel
from _vadgs.lib.utils.general_utils import matrix_to_quaternion, quaternion_raw_multiply

from ..bezier.views import bind
from .frames import actor_frame


class Live:
    scaling_activation = staticmethod(torch.exp)
    opacity_activation = staticmethod(torch.sigmoid)
    random_initialization = False
    deformable = False
    fourier_dim = 1

    def __init__(self, h, key=None):
        self.host = h
        self.track_id = key
        self.model_name = 'background' if key is None else f'obj_{key:03d}'
        if key is None:
            self.model = h.scene.gaussians
            self.R, self.t = h.basis.R, h.basis.t
        else:
            self.group = h.tracks[key]
            self.model = h.scene.dynamic_gaussians[self.group]
            vertices = h.scene.dynamic_verts[self.group]
            height = float(vertices[:,1].max() - vertices[:,1].min())
            self.local = h.basis.R.new_tensor(actor_frame(height))
            self.R, self.t = self.local[:3,:3], self.local[:3,3]
            info = h.meta['obj_meta'][key]
            self.max_xyz = self.R.new_tensor([info[k] for k in ('length','width','height')]) / 2
            self.min_xyz = -self.max_xyz
        self.max_sh_degree = self.model.max_sh_degree

    @property
    def _xyz(self):
        xyz = self.model.get_full_xyz if self.track_id is None else self.model.get_xyz
        return (xyz - self.t) @ self.R

    get_xyz = _xyz

    @property
    def _opacity(self):
        if self.track_id is None:
            return torch.cat((self.model._opacity, self.model.ground_model._opacity))
        return self.model._opacity

    @property
    def get_scaling(self):
        return self.model.get_full_scaling if self.track_id is None else self.model.get_scaling

    @property
    def _scaling(self):
        return self.get_scaling.log()

    @property
    def get_rotation(self):
        q = self.model.get_full_rotation if self.track_id is None else self.model.get_rotation
        return quaternion_raw_multiply(matrix_to_quaternion(self.R.T), q)

    def append(self, batch):
        m, p = self.model, batch.tensors
        xyz = batch.xyz @ self.R.T + self.t
        q = quaternion_raw_multiply(matrix_to_quaternion(self.R), p['rotation'])
        if self.track_id is None:
            # Same trainable semantic initialization as GaussianModel.create_from_pcd.
            smt = torch.rand((len(xyz),20)).to(m._feats3D)
        else:
            smt = m._feats3D[:1].expand(len(xyz),-1)
        stats = ('xyz_gradient_accum','denom','max_radii2D')
        previous = {k: getattr(m,k) for k in stats}
        n = len(m._xyz)
        if any(not torch.isfinite(t).all() for t in (xyz,q,p['scaling'],p['f_dc'],p['opacity'])):
            raise ValueError('Nonfinite VAD insertion')
        # Extend Adam with zero moments via HUGSIM's own append. Its native
        # densification resets statistics. An extra append must retain old rows.
        m.densification_postfix(xyz, p['f_dc'], p['f_rest'], smt, p['opacity'], p['scaling'], q)
        for name, value in previous.items():
            getattr(m,name)[:n].copy_(value)
        if len(m._xyz) != n+len(xyz):
            raise RuntimeError('HUGSIM append count mismatch')
        return xyz


class Graph:
    def __init__(self, host):
        self.host, self.actor_pose = host, self
        self.obj_list = [k for k in host.layers if k != 'background']
        for k, v in host.layers.items():
            setattr(self, k, v)
        self.set_visibility(host.layers)
        self.parse_camera(host.views[host.train_ids[0]])

    def set_visibility(self, items):
        self.include_list = list(items)

    def parse_camera(self, cam):
        self.viewpoint_camera = cam
        d = self.host.cameras[cam.id].dynamics
        self.graph_obj_list = [k for k in self.obj_list if k in self.include_list
                               and self.host.layers[k].group in d]

    def pose(self, key, cam):
        h = self.host
        layer = h.layers[f'obj_{key:03d}']
        return h.inverse @ h.cameras[cam.id].dynamics[layer.group].float() @ layer.local

    def get_tracking_rotation(self, key, cam):
        return matrix_to_quaternion(self.pose(key, cam)[:3,:3])

    def get_tracking_translation(self, key, cam):
        return self.pose(key, cam)[:3,3]


class Auxiliary:
    """A detached HUGSIM pass. Reuse its projection, SH, compositing and affine model."""
    def render_kernel(self, cam, graph):
        import gaussian_renderer as renderer
        h = graph.host
        native = h.cameras[cam.id]
        full = 'background' in graph.include_list
        if not full:
            if len(graph.graph_obj_list) != 1:
                raise ValueError('Expected one active object')
            group = h.layers[graph.graph_obj_list[0]].group
            native = SimpleNamespace(**{k:getattr(native,k) for k in ('timestamp','K','c2w','width','height')},
                                     dynamics={group:native.dynamics[group]})

        def raster(**kw):
            xyz = kw['means']
            mesh = SimpleNamespace(get_scaling=kw['scales'], get_rotation=kw['quats'])
            normals = GaussianModel.get_normals(mesh, cam)
            inside = ((xyz-native.c2w[:3,3])*normals).sum(-1,keepdim=True)<0
            normals = torch.where(inside, normals, -normals) @ native.c2w[:3,:3]
            # The official +S kernel sums depth with alpha weights. Use three
            # auxiliary channels for normals, never change the training outputs.
            kw['smts'] = torch.cat((normals[None],kw['smts'][...,3:]),dim=-1)
            return renderer.rasterization(**kw)

        render = bind(renderer.render, rasterization=raster,
                      cat_bgfg=renderer.cat_bgfg if full else lambda bg,fg: fg)
        out = render(native,None,h.scene.gaussians,h.scene.dynamic_gaussians,{},h.background)
        return dict(rgb=out['render'], acc=out['alphas'][0].permute(2,0,1),
                    depth=out['depth'], normals=F.normalize(out['feats'][:3],dim=0))
