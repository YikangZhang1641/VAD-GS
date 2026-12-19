"""DriveStudio uses a single tensor per class, WXYZ, and world poses relative to ego 0."""

import os
import random
from pathlib import Path
from types import SimpleNamespace, FunctionType

import numpy as np
import torch
import torch.nn.functional as F
from pytorch3d.transforms import matrix_to_quaternion, quaternion_raw_multiply
from models.gaussians.basics import dup_in_optim
from .core import Completion, Layer, PointBatch
from _vadgs import active, visibility
from _vadgs.lib.config import cfg as vad
from .omnire_state import rng, restore, save, log


def frame_at(step, ids, seed):
    # The trainer samples with replacement. Completion needs one independent
    # visit per training view in a pass, without consuming the sampler's RNG.
    epoch, idx = divmod(step - 1, len(ids))
    deck = list(ids)
    random.Random(seed + epoch).shuffle(deck)
    return deck[idx]


def change_basis(matrix, xyz, q):
    return (
        xyz @ matrix[:3, :3].T + matrix[:3, 3],
        quaternion_raw_multiply(matrix_to_quaternion(matrix[:3, :3]), q),
    )


@torch.no_grad()
def insert(model, optimizer, batch, instance=None):
    """Append via the host's Adam expansion routine without touching track parameters."""
    x = batch.tensors
    fields = {
        'xyz': ('_means', x['xyz']),
        'sh_dc': ('_features_dc', x['f_dc'][:, 0]),
        'sh_rest': ('_features_rest', x['f_rest']),
        'opacity': ('_opacities', x['opacity']),
        'scaling': ('_scales', x['scaling']),
        'rotation': ('_quats', x['rotation']),
    }
    n = len(batch.xyz)
    if not n or (instance is None) != (batch.model == 'background'):
        raise ValueError('Invalid insertion target')
    if instance is not None and not 0 <= instance < model.num_instances:
        raise ValueError('Invalid rigid instance')
    groups = {g['name']: g['params'][0] for g in optimizer.param_groups}
    for key, (attr, extra) in fields.items():
        old = getattr(model, attr)
        if (
            extra.shape != (n, *old.shape[1:])
            or extra.dtype != old.dtype
            or extra.device != old.device
            or not torch.isfinite(extra).all()
            or groups[model.class_prefix + key] is not old
        ):
            raise ValueError(f'Invalid {key} insertion')
        state = optimizer.state.get(old, {})
        if not all(k in state and state[k].shape == old.shape for k in ('exp_avg', 'exp_avg_sq')):
            raise ValueError('Adam not initialized for ' + key)
    for attr, extra in fields.values():
        setattr(model, attr, torch.nn.Parameter(torch.cat([getattr(model, attr).detach(), extra])))
    # Only the shape of these indices matters. dup_in_optim appends zero moments.
    dup_in_optim(
        optimizer,
        torch.zeros(n, dtype=torch.long, device=batch.xyz.device),
        model.get_gaussian_param_groups(),
        n=1,
    )
    if instance is not None:
        ids = model.point_ids
        model.point_ids = torch.cat([ids, ids.new_full((n, 1), instance)])
    for name, initial in (('xys_grad_norm', 0), ('vis_counts', 1), ('max_2Dsize', 0)):
        data = getattr(model, name, None)
        if data is not None:
            setattr(model, name, torch.cat([data, data.new_full((n,), initial)]))


class Live:
    """Expose the host's current geometry in the VAD-GS coordinate system."""

    scaling_activation = staticmethod(torch.exp)
    opacity_activation = staticmethod(torch.sigmoid)
    fourier_dim = 1
    deformable = False
    random_initialization = False

    def __init__(self, host, track=None, slot=None):
        self.host, self.track_id, self.slot = host, track, slot
        self.model_name = 'background' if track is None else f'obj_{track:03d}'
        self.native = host.trainer.models['Background' if track is None else 'RigidNodes']
        self.max_sh_degree = self.native.sh_degree
        if track is not None:
            self.max_xyz = self.native.instances_size[slot] * 0.5
            self.min_xyz = -self.max_xyz

    def select(self, p):
        if self.slot is None:
            return p
        return p[self.native.point_ids[:, 0] == self.slot]

    @property
    def _xyz(self):
        x = self.select(self.native._means)
        if self.slot is not None:
            return x
        mat = self.host.to_vad
        return x @ mat[:3, :3].T + mat[:3, 3]

    @property
    def _scaling(self):
        return self.select(self.native._scales)

    @property
    def _opacity(self):
        return self.select(self.native._opacities)

    @property
    def get_scaling(self):
        return self._scaling.exp()

    @property
    def get_rotation(self):
        q = self.select(self.native.get_quats)
        if self.slot is not None:
            return q
        return quaternion_raw_multiply(matrix_to_quaternion(self.host.to_vad[:3, :3]), q)

    get_xyz = _xyz


class Graph:
    # OmniRe stores actor poses directly in world coordinates.
    def __init__(self, host):
        self.host = host
        self.actor_pose = self
        self.obj_list = [k for k in host.layers if k != 'background']
        for k, v in host.layers.items():
            setattr(self, k, v)
        self.set_visibility(list(host.layers))
        self.parse_camera(host.views[host.train_ids[0]])

    def set_visibility(self, items):
        self.include_list = list(items)

    def parse_camera(self, camera):
        self.viewpoint_camera = camera
        self.graph_obj_list = [
            name
            for name in self.obj_list
            if name in self.include_list
            and bool(self.host.rigid.instances_fv[camera.id, self.host.layers[name].slot])
        ]

    def pose(self, track, camera):
        slot = self.host.slots[track]
        m = self.host.rigid
        return change_basis(
            self.host.to_vad,
            m.instances_trans[camera.id, slot],
            m.quat_act(m.instances_quats[camera.id, slot]),
        )

    def get_tracking_rotation(self, track, camera):
        return self.pose(track, camera)[1]

    def get_tracking_translation(self, track, camera):
        return self.pose(track, camera)[0]


class Auxiliary:
    """Rasterize VAD-GS minimum-axis normals and raw sum(w*z) with native gsplat."""

    def render_kernel(self, cam, graph):
        from gsplat.rendering import rasterization
        from pytorch3d.transforms import quaternion_to_matrix

        blocks = []
        names = (['background'] if 'background' in graph.include_list else []) + graph.graph_obj_list
        for name in names:
            model = getattr(graph, name)
            xyz, q = model.get_xyz, model.get_rotation
            if not len(xyz):
                continue
            normals = model.get_normals(cam)
            if name != 'background':
                t, r = graph.pose(model.track_id, cam)
                mat = quaternion_to_matrix(r)
                xyz = xyz @ mat.T + t
                normals = F.normalize(normals @ mat.T, dim=1)
                q = quaternion_raw_multiply(r, q)
            normals = normals * torch.where(
                ((xyz - cam.camera_center) * normals).sum(-1, keepdim=True) < 0, 1.0, -1.0
            )
            normals = normals @ cam.world_view_transform[:3, :3]
            blocks.append((xyz, q, model.get_scaling, model._opacity.sigmoid().flatten(), normals))
        if not blocks:
            empty = torch.zeros((1, cam.image_height, cam.image_width), device=cam.K.device)
            return dict(acc=empty, depth=empty, normals=empty.expand(3, -1, -1))
        x, q, scales, opacity, colors = [torch.cat(k).contiguous() for k in zip(*blocks)]
        out, alpha, _ = rasterization(
            means=x,
            quats=q,
            scales=scales,
            opacities=opacity,
            colors=colors,
            viewmats=cam.world_view_transform.T.contiguous()[None],
            Ks=cam.K.contiguous()[None],
            width=cam.image_width,
            height=cam.image_height,
            render_mode='RGB+D',
            packed=False,
            near_plane=0.1,
            far_plane=1e10,
        )
        im = out[0].permute(2, 0, 1)
        return dict(acc=alpha[0].permute(2, 0, 1), depth=im[3:], normals=F.normalize(im[:3], dim=0))


def scheduled_passes(cfg, length, offset):
    # OmniRe resets alpha one refinement interval after each multiple. Supply
    # that calendar only to the VAD schedule's local range, preserving its
    # rounding, overlap rules, and preference for an earlier pass.
    def calendar(first, stop, stride):
        return range(first + offset, stop, stride)

    f = FunctionType(active.schedule.__code__, dict(active.schedule.__globals__, range=calendar))
    return f(cfg.train, cfg.optim, cfg.data, length)


def match_instances(rigid, source):
    result = {}
    for slot in range(rigid.num_instances):
        xyz = rigid.instances_trans[:, slot].detach().cpu()
        poses = source.instances_pose[:, :, :3, 3].cpu()
        valid = rigid.instances_fv[:, slot].cpu().bool()
        distance = (poses[valid] - xyz[valid, None]).norm(dim=-1).amax(dim=0)
        idx = torch.where(distance < 1e-3)[0]
        if len(idx) != 1:
            raise ValueError(f'Unknown or ambiguous track in slot {slot}: {distance}')
        track = int(source.instances_true_id[idx.item()])
        if track in result:
            raise ValueError('Duplicate track')
        result[track] = slot
    return result


def cache_input(out, normals):
    # OmniRe requests RGB+ED, VAD expects D and normalizes once in active.cache.
    return dict(
        rgb=out['rgb'].permute(2, 0, 1),
        acc=out['opacity'].permute(2, 0, 1),
        depth=(out['depth'] * out['opacity']).permute(2, 0, 1),
        normals=normals,
    )


def configure(trainer, data):
    import yaml
    import _vadgs
    from addict import Dict

    if data.type != 'waymo' or data.start_timestep != 0 or list(data.data_cfg.pixel_source.cameras) != [0]:
        raise ValueError('Expected a Waymo sequence starting at frame 0 with the front camera only')
    if set(trainer.gaussian_classes) - {'Background', 'RigidNodes'}:
        raise ValueError('This adapter supports only background and rigid vehicles')
    config = yaml.safe_load((Path(_vadgs.__file__).parent / 'completion.yaml').read_text(encoding='utf8'))
    vad.source_path = str(Path(os.environ['OMNI_VAD_SCENE']).resolve())
    folder = Path(os.environ['OMNI_VISIBILITY']).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    colmap = Path(os.environ['OMNI_COLMAP']).resolve()
    if not (colmap / 'triangulated/sparse/model/points3D.bin').is_file():
        raise FileNotFoundError(colmap)
    if not (folder / 'colmap').exists():
        (folder / 'colmap').symlink_to(colmap, target_is_directory=True)
    elif not (folder / 'colmap').samefile(colmap):
        raise ValueError('Different reconstruction in visibility cache')
    vad.model_path = str(folder)
    vad.mode, vad.debug = 'train', False
    vad.data = Dict(
        type='Waymo',
        selected_frames=[0, int(data.num_img_timesteps) - 1],
        split_test=int(data.data_cfg.pixel_source.test_image_stride) or int(data.num_img_timesteps) + 1,
        split_train=-1,
        cameras=[0],
        use_tracker=True,
        extent=20,
        filter_colmap=False,
        use_colmap=True,
        box_scale=1.0,
        vggt_predictions='predictions.npz',
        white_background=False,
    )
    vad.model = Dict(config['model'])
    vad.render = Dict(config['render'])
    vad.train = Dict(iterations=trainer.num_iters)
    vad.optim = Dict(config['optim'])
    ctrl = trainer.models['Background'].ctrl_cfg
    vad.optim.densify_until_iter = ctrl.stop_split_at
    vad.optim.opacity_reset_until_iter = ctrl.stop_split_at
    vad.optim.opacity_reset_interval = ctrl.reset_alpha_interval
    vad.optim.densify_from_iter = ctrl.warmup_steps


def rectify(src, sensor):
    import cv2
    from PIL import Image

    if not sensor.undistort:
        return
    k = sensor.intrinsics[src.uid].cpu().numpy()
    d = sensor.distortions[src.uid].cpu().numpy()
    maps = cv2.initUndistortRectifyMap(k, d, None, k, (src.width, src.height), cv2.CV_32FC1)
    for key, v in src.guidance.items():
        if key in ('sky_mask', 'lidar_depth'):
            continue
        raw = np.asarray(v)
        border = 255 if key == 'dynamic_mask' else -1 if key == 'vggt_voxel_id' else 0
        out = cv2.remap(raw.astype(np.float32), *maps, cv2.INTER_NEAREST, borderValue=(border,) * 3).astype(
            raw.dtype
        )
        src.guidance[key] = Image.fromarray(out) if isinstance(v, Image.Image) else out


def read_views(data, train_ids):
    from _vadgs.lib.datasets.waymo_full_readers import readWaymoFullInfo
    from _vadgs.lib.utils.camera_utils import loadCam

    info = readWaymoFullInfo(vad.source_path, **vad.data)
    if train_ids != sorted(c.uid for c in info.train_cameras) or (
        sorted(map(int, data.test_indices)) != sorted(c.uid for c in info.test_cameras)
    ):
        raise ValueError('Host and completion camera splits differ')
    sensor = data.pixel_source.camera_data[0]
    poses = sensor.cam_to_worlds.cuda()
    target = torch.as_tensor(np.asarray(info.metadata['c2ws']), device=poses.device, dtype=poses.dtype)
    to_vad = target[0] @ torch.linalg.inv(poses[0])
    torch.testing.assert_close(to_vad @ poses, target, rtol=0, atol=1e-4)
    views = []
    for src in sorted([*info.train_cameras, *info.test_cameras], key=lambda c: c.uid):
        if src.uid != len(views) or src.image_name != f'{src.uid:06d}_0':
            raise ValueError('Non-contiguous camera index')
        rectify(src, sensor)
        cam = loadCam(src, 1)
        src.image.close()
        # get_actor_pose_world multiplies by ego_pose. Graph.pose already
        # supplies world poses. Use identity to avoid applying ego motion twice.
        cam.ego_pose = torch.eye(4, device=cam.K.device)
        if src.uid in train_ids:
            image, camera = data.full_image_set.get_image(src.uid, 2)
            torch.testing.assert_close(camera['intrinsics'].cuda(), cam.K, rtol=0, atol=1e-4)
            cam.original_image = image['pixels'].permute(2, 0, 1).contiguous().cpu()
            cam.guidance['lidar_depth'] = image['lidar_depth_map'].cpu()[None]
            cam.guidance['sky_mask'] = image['sky_masks'].cpu()[None].bool()
            required = {'dynamic_mask', 'seg_bkgd', 'mono_depth', 'mono_normal'}
            if required.difference(cam.guidance):
                raise ValueError(f'Missing priors for view {src.uid}')
        views.append(cam)
    return views, info.metadata, to_vad


def sync_fisher(features, view_matrices):
    # Gray images and gradients are constant. The host's CamPose keeps learning.
    if features:
        current = view_matrices.detach().cpu().numpy().astype(np.float64)
        for idx, f in features.items():
            f['w2c'] = current[idx]


class OmniCompletion:
    @torch.no_grad()
    def __init__(self, trainer, data, path):
        import json
        import _vadgs

        self.trainer, self.data, self.path = trainer, data, Path(path)
        self.output = self.path / 'added_points'
        self.cache = self.path / 'completion_cache'
        for folder in [self.output, self.cache]:
            folder.mkdir(exist_ok=True)
        configure(trainer, data)
        self.train_ids = sorted(map(int, data.train_indices))
        self.rigid = trainer.models.get('RigidNodes')
        self.slots = {}
        slot_file = self.path / 'slots.json'
        if self.rigid is not None:
            if (self.path / 'recovery.pt').exists():
                self.slots = {int(k): v for k, v in json.loads(slot_file.read_text()).items()}
                if sorted(self.slots.values()) != list(range(self.rigid.num_instances)):
                    raise ValueError('Inconsistent rigid slots')
            else:
                self.slots = match_instances(self.rigid, data.pixel_source)
                slot_file.write_text(json.dumps(self.slots))
        self.views, metadata, self.to_vad = read_views(data, self.train_ids)
        self.to_host = torch.linalg.inv(self.to_vad)
        self.dataset = SimpleNamespace(
            source_path=vad.source_path, scene_info=SimpleNamespace(metadata=metadata)
        )
        self.layers = {}
        for track, slot in [(None, None), *self.slots.items()]:
            layer = Layer(Live(self, track, slot), self.publish)
            if track is None:
                visibility.background(layer, self.train_ids)
            else:
                visibility.actor(layer, self.train_ids)
                metadata['obj_view_dict'].setdefault(track, {})
            if layer.grape_trellis is not None:
                layer.grape_trellis.set_param(
                    metadata['c2ws'], metadata['ixts'], vad.data.selected_frames, cams_per_frame=1
                )
            self.layers[layer.model_name] = layer
        vad.model_path = str(self.path)
        self.graph = Graph(self)
        self.renderer = Auxiliary()
        self.loop = Completion(self, vad)
        offset = trainer.models['Background'].ctrl_cfg.refine_interval
        self.loop.stacks = scheduled_passes(vad, self.loop.length, offset)
        self.fixed = set()
        self.random = rng()
        self.generation = None
        self.dirty = False
        self.windows = set()
        for phase in self.loop.stacks:
            n = self.loop.length
            self.windows.update(range((phase - 2) * n + 1, (phase + 1) * n + 1))
        print('OMNIRE VAD', _vadgs.REVISION, self.slots, self.loop.stacks, self.train_ids)

    def refresh_poses(self):
        cams = self.data.pixel_source.camera_data[0].cam_to_worlds.cuda()
        if 'CamPose' in self.trainer.models:
            cams = self.trainer.models['CamPose'](cams, torch.arange(len(cams), device=cams.device))
        cams = self.to_vad @ cams
        inv = torch.linalg.inv(cams)
        sync_fisher(self.loop.fisher_features, inv)
        for i, cam in enumerate(self.views):
            cam.world_view_transform = inv[i].T.contiguous()
            cam.full_proj_transform = cam.world_view_transform @ cam.projection_matrix
            cam.camera_center = cams[i, :3, 3]

    def publish(self, batch):
        from pytorch3d.transforms import quaternion_to_matrix

        layer = self.layers[batch.model]
        tensors = dict(batch.tensors)
        pose = None
        if layer.slot is None:
            tensors['xyz'], tensors['rotation'] = change_basis(self.to_host, batch.xyz, tensors['rotation'])
        else:
            i, slot = self.reference.id, layer.slot
            pose = torch.eye(4, device=batch.xyz.device)
            pose[:3, :3] = quaternion_to_matrix(self.rigid.quat_act(self.rigid.instances_quats[i, slot]))
            pose[:3, 3] = self.rigid.instances_trans[i, slot]
        native = PointBatch(batch.model, tensors)
        prefix = f'{self.iteration:06d}_{self.reference.image_name}_{native.model}'
        dst = self.output / f'{prefix}.npz'
        index = 0
        while dst.exists():
            index += 1
            dst = self.output / f'{prefix}_{index}.npz'
        native.save(dst, world_from_local=pose)
        n = layer.native.num_points
        insert(layer.native, self.trainer.optimizer, native, layer.slot)
        if layer.native.num_points != n + len(batch.xyz):
            raise RuntimeError('Host point count mismatch')

    def capture(self, camera, render):
        image, cam = self.data.full_image_set.get_image(camera.id, 2)
        for group in (image, cam):
            for k, value in group.items():
                if torch.is_tensor(value):
                    group[k] = value.cuda()
        t = self.trainer
        previous = t.render_each_class, t.training
        t.set_eval()
        t.render_each_class = False
        try:
            out = t(image, cam)
            self.graph.set_visibility(list(self.layers))
            self.graph.parse_camera(camera)
            normals = self.renderer.render_kernel(camera, self.graph)['normals']
            return cache_input(out, normals)
        finally:
            t.render_each_class = previous[0]
            if previous[1]:
                t.set_train()

    @torch.no_grad()
    def step(self, step):
        loop = self.loop
        view = frame_at(step, self.train_ids, 0)
        camera = self.views[view]
        epoch = (step - 1) // loop.length + 1
        heavy = epoch in loop.stacks or epoch + 1 in loop.stacks or loop._verifying(view)
        if heavy:
            self.refresh_poses()
            self.graph.parse_camera(camera)
            self.dirty = True
        restore(self.random)
        loop.before_render(step, camera)
        loop.after_render(step, camera, None)
        self.random = rng()
        if view not in self.fixed:
            save(self.cache / f'voxel_{view:04d}.pt', camera.guidance['bkgd_voxel'])
            self.fixed.add(view)
        if heavy:
            log(
                self.path / 'passes.jsonl',
                dict(
                    step=step,
                    epoch=epoch,
                    frame=view,
                    detection=epoch in loop.stacks,
                    cached=view in loop.history.current,
                    pending=sum(len(group) for group in loop.pending.values()),
                ),
            )

    def due(self, step):
        return step == self.loop.length or (
            step in self.windows and (step % 8 == 0 or step % self.loop.length == 0)
        )

    def snapshot(self, step):
        loop = self.loop
        if self.dirty:
            # Sources can be updated by multi-view propagation too. Save the
            # whole set atomically before the new trainer checkpoint refers to it.
            maps = {
                c.id: (
                    c.meta.get('complete_depth'),
                    {k: v for k, v in c.guidance.items() if k.startswith('complete_')},
                )
                for c in self.views
                if 'complete_depth' in c.meta
            }
            save(self.cache / f'maps_{step}.pt', maps)
            self.generation = step
            self.dirty = False
        return dict(
            stack=loop.stack,
            remaining=loop.remaining,
            pending=loop.pending,
            fisher=loop.fisher_features,
            history=loop.history,
            random=self.random,
            occupancy={k: l._completion_occupancy for k, l in self.layers.items()},
            fixed=self.fixed,
            generation=self.generation,
            slots=self.slots,
            stacks=loop.stacks,
        )

    def committed(self, step):
        if self.generation is not None:
            for path in self.cache.glob('maps_*.pt'):
                if path.name != f'maps_{self.generation}.pt':
                    path.unlink()

    def resume(self, state):
        loop = self.loop
        if self.slots != state['slots'] or loop.stacks != state['stacks']:
            raise ValueError('Completion policy changed since checkpoint')
        loop.stack, loop.remaining = state['stack'], state['remaining']
        loop.history, loop.pending = state['history'], state['pending']
        loop.fisher_features, self.random = state['fisher'], state['random']
        for k, values in state['occupancy'].items():
            self.layers[k]._completion_occupancy = values
        self.fixed = state['fixed']
        for view in self.fixed:
            self.views[view].guidance['bkgd_voxel'] = torch.load(self.cache / f'voxel_{view:04d}.pt')
        self.generation = state['generation']
        if self.generation is not None:
            maps = torch.load(self.cache / f'maps_{self.generation}.pt')
            for view, (meta, entries) in maps.items():
                self.views[view].meta['complete_depth'] = meta
                self.views[view].guidance.update(entries)
