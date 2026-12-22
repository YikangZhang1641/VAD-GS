"""Opt-in completion before HUGSIM's live forward pass, with private observation renders."""
from pathlib import Path
from types import SimpleNamespace
import os
import json
import time

import numpy as np
import torch
from _vadgs import REVISION, visibility
from _vadgs.lib.utils.camera_utils import loadCam
from ..core import Completion, Layer
from ..bezier.views import Basis
from ..bezier.journal import log, rng
from ..bezier.adapter import private_rng
from .views import read_info, configure
from .prepare import split
from .frames import Cycle
from .geometry import Live, Graph, Auxiliary


def index(cam):
    prefix, c, i = cam.image_name.split('_')
    if prefix != 'cam' or c not in ('1','2','3'):
        raise ValueError(cam.image_name)
    return int(i)*3+int(c)-1


def guide(src, host):
    cam = loadCam(src, 1)
    src.image.close()
    if cam.id != index(host) or (cam.image_width,cam.image_height) != (host.width,host.height):
        raise ValueError('Camera identity or resolution differs')
    if not torch.allclose(cam.K,host.K[:3,:3],atol=1e-4,rtol=0):
        raise ValueError('Camera calibration differs')
    # Graph.pose returns the actor pose in the world, already including ego motion.
    cam.ego_pose = torch.eye(4,device=cam.K.device)
    cam.original_image = host.original_image.detach().cpu().clone()
    return cam


class HUGCompletion:
    @torch.no_grad()
    def __init__(self, args, scene, background):
        self.path, self.scene, self.background = Path(args.model_path), scene, background
        self.output = self.path/'added_points'
        self.output.mkdir(exist_ok=True)
        self.cameras = sorted(scene.train_cameras+scene.test_cameras,key=index)
        self.train_ids = sorted(map(index,scene.train_cameras))
        n = len(self.cameras)//3
        if (list(map(index,self.cameras)) != list(range(3*n))
                or self.train_ids != [3*i+c for i in split(n)[0] for c in range(3)]
                or args.data_type != 'waymo' or args.unicycle):
            raise ValueError('Expected HUGSIM Waymo three-camera split and native tracks')
        root = Path(os.environ['HUG_RAW']).resolve()
        folder = Path(os.environ['HUG_VIEWS']).resolve()
        cfg = configure(root, folder, n, args.train.iterations)
        cfg.data.white_background = args.model.white_background
        for k in ('densify_from_iter', 'densify_until_iter', 'opacity_reset_interval'):
            cfg.optim[k] = args.opt[k]
        info = read_info(cfg,n)
        meta = self.meta = info.metadata
        self.dataset = SimpleNamespace(source_path=str(root),scene_info=SimpleNamespace(metadata=meta))
        native = torch.stack([cam.c2w for cam in self.cameras])
        poses = native.new_tensor(np.asarray(meta['c2ws']))
        self.basis = Basis(poses,native,1.)
        self.inverse = torch.eye(4,device=native.device)
        self.inverse[:3,:3] = self.basis.R.T
        self.inverse[:3,3] = -self.basis.R.T @ self.basis.t
        available = json.loads((Path(args.source_path)/'track_map.json').read_text())
        self.tracks = {tid:j for j,tid in available.items()
                       if j in scene.dynamic_gaussians and tid in meta['obj_meta']}
        sources = sorted(info.train_cameras+info.test_cameras,key=lambda x:x.uid)
        self.views = [guide(src,self.cameras[src.uid]) for src in sources]
        self.layers = {}
        for key in [None,*self.tracks]:
            layer = Layer(Live(self,key),self.publish)
            if key is None:
                visibility.background(layer,self.train_ids)
            else:
                visibility.actor(layer,self.train_ids)
                # A source view without an instantiated HUGSIM actor has no
                # native transform. Never make up a pose or use another car.
                obj = meta['obj_view_dict'].setdefault(key,{})
                for i in list(obj):
                    if self.tracks[key] not in self.cameras[i].dynamics:
                        del obj[i]
            if layer.grape_trellis is not None:
                layer.grape_trellis.set_param(meta['c2ws'],meta['ixts'],cfg.data.selected_frames,
                                              cams_per_frame=3)
            self.layers[layer.model_name] = layer
        cfg.model_path = str(self.path)
        self.graph, self.renderer = Graph(self), Auxiliary()
        self.loop = Completion(self,cfg)
        self.cycle = Cycle(self.train_ids)
        self.random = rng()
        self.checked = False
        maxerror = float((self.basis.world(native[:,:3,3])-poses[:,:3,3]).norm(dim=1).max())
        log(self.path/'alignment.jsonl',revision=REVISION,train=self.train_ids,tracks=self.tracks,
            host_tracks=available, vad_tracks=list(map(int,meta['obj_meta'])),
            camera_error_m=maxerror, stacks=self.loop.stacks, prior=cfg.data.vggt_predictions)
        print('HUGSIM + VAD-GS', len(self.train_ids), self.tracks, self.loop.stacks, maxerror)
        # Compare an untouched live render before the first update. Smoke-test
        # single-object visibility without adding any synthetic points.
        self.capture(self.views[self.train_ids[0]],None)
        for name in self.graph.obj_list:
            layer = self.layers[name]
            valid = [i for i in self.train_ids if layer.group in self.cameras[i].dynamics]
            if valid:
                view = self.views[valid[0]]
                self.graph.set_visibility([name])
                self.graph.parse_camera(view)
                obs = self.renderer.render_kernel(view,self.graph)
                if not torch.isfinite(obs['acc']).all():
                    raise ValueError('Nonfinite actor opacity')
        self.graph.set_visibility(self.layers)
        self.graph.parse_camera(self.views[self.train_ids[0]])

    def publish(self,batch):
        layer = self.layers[batch.model]
        pose = None if batch.model=='background' else self.graph.pose(layer.track_id,self.reference)
        host_local = layer.append(batch)
        self.serial += 1
        name = f'{self.iteration:06d}_{self.serial:02d}_{batch.model}.npz'
        batch.save(self.output/name,world_from_local=pose)
        world = host_local
        if pose is not None:
            transform = self.cameras[self.reference.id].dynamics[layer.group].float()
            world = world @ transform[:3,:3].T+transform[:3,3]
        target = batch.xyz if pose is None else batch.xyz @ pose[:3,:3].T+pose[:3,3]
        err = float((world-self.basis.host(target)).norm(dim=1).max()) if len(world) else 0.
        if err > .001:
            raise ValueError('World-to-host insertion error exceeds 1 mm')
        log(self.path/'insertions.jsonl',step=self.iteration,view=self.reference.id,
            model=batch.model,count=len(world),file=name,error_m=err)

    def capture(self,cam,render):
        self.graph.set_visibility(self.layers)
        self.graph.parse_camera(cam)
        result = self.renderer.render_kernel(cam,self.graph)
        if not self.checked:
            from gaussian_renderer import render as native_render
            ref = native_render(self.cameras[cam.id],None,self.scene.gaussians,
                                self.scene.dynamic_gaussians,{},self.background)
            ref['alphas'] = ref['alphas'][0].permute(2,0,1)
            errs = {k:float((result[k]-ref[v]).abs().max()) for k,v in
                    [('rgb','render'),('depth','depth'),('acc','alphas')]}
            log(self.path/'auxcheck.jsonl',**errs)
            if max(errs.values())>1e-4:
                raise RuntimeError(errs)
            self.checked = True
        return result

    @torch.no_grad()
    def before(self,step,native):
        self.serial = 0
        self.timer = time.monotonic()
        with private_rng(self.random):
            self.current = self.views[self.cycle.take(index(native))]
            self.graph.parse_camera(self.current)
            self.loop.before_render(step,self.current)
            self.random = rng()

    @torch.no_grad()
    def after(self,step,native):
        loop, cam = self.loop,self.current
        with private_rng(self.random):
            loop.after_render(step,cam,None)
            self.random = rng()
        if loop.stack in loop.stacks or cam.id in loop.history.current or loop.stack==1:
            log(self.path/'passes.jsonl',step=step,view=cam.id,host=index(native),stack=loop.stack,
                cache=cam.id in loop.history.current, detect=loop.stack in loop.stacks,
                batches=self.serial,seconds=time.monotonic()-self.timer)

    def snapshot(self):
        from ..bezier.adapter import BezierCompletion
        state = BezierCompletion.snapshot(self)
        state.update(cycle=self.cycle,checked=self.checked)
        return state

    def resume(self,state):
        from ..bezier.adapter import BezierCompletion
        BezierCompletion.resume(self,state)
        self.cycle,self.checked = state['cycle'],state['checked']

    vggt = 'predictions_train.npz'

    def groups(self):
        return self.tracks
