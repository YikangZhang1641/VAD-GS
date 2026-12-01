import torch
import torch.nn as nn
import numpy as np
import os
from simple_knn._C import distCUDA2
from lib.config import cfg
from lib.utils.general_utils import inverse_sigmoid, get_expon_lr_func, quaternion_to_matrix
from lib.utils.sh_utils import RGB2SH, SH2RGB
from lib.utils.graphics_utils import BasicPointCloud
from lib.utils.general_utils import strip_symmetric, build_scaling_rotation
from lib.utils.system_utils import mkdir_p
from lib.utils.data_utils import to_cuda
from lib.utils.waymo_utils import my_vis, create_custom_camera_visualization
from plyfile import PlyData, PlyElement
from lib.utils.camera_utils import Camera


class GaussianModel(nn.Module):
    def __init__(self, model_name='background', num_classes=1):
        super().__init__()
        cfg_model = cfg.model.gaussian
        self.model_name = model_name
        
        # semantic
        self.num_classes = num_classes  
        self.semantic_mode = cfg_model.get('semantic_mode', 'logits')
        assert self.semantic_mode in ['logits', 'probabilities']
        
        # spherical harmonics
        default_max_sh_degree = cfg_model.get('sh_degree')
        if self.model_name == 'background':
            self.max_sh_degree = cfg_model.get('sh_degree_background', default_max_sh_degree)
        elif self.model_name == 'sky':
            self.max_sh_degree = cfg_model.get('sh_degree_sky', default_max_sh_degree)
        else:
            self.max_sh_degree = cfg_model.get('sh_degree_obj', default_max_sh_degree)
        self.active_sh_degree = self.max_sh_degree
        
        # original gaussian initialization
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self._semantic = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self._completion_occupancy = None
        self.completion_stats = None
        self.setup_functions()
    
    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float, N_views: np.array):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        points_normal = np.asarray(pcd.normals)
        points_normal = points_normal / np.linalg.norm(points_normal, axis=1, keepdims=True)
        
        
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[..., 0] = fused_color

        print(f"Number of points at initialisation for {self.model_name}: ", fused_point_cloud.shape[0])
        dist2 = torch.clamp_max(torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001), 3) # clamp max important
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        scales[:,-1] -= 0.2


        axis = np.array([-points_normal[:,1], points_normal[:,0], np.zeros_like(points_normal[:,0])]).T
        axis_norm = np.linalg.norm(axis, axis=1)

        mask = axis_norm > 1e-6
        axis[mask] /= axis_norm[mask].reshape(-1,1)
        axis[~mask][:, 0] = 0
        axis[~mask][:, 1] = 0
        axis[~mask][:, 2] = 1

        half_theta = np.arccos(points_normal[:,2]) / 2
        q_w = np.cos(half_theta).reshape(-1,1)
        q_xyz = axis * np.sin(half_theta).reshape(-1,1)
        rots = torch.from_numpy(np.concatenate([q_w, q_xyz], axis=1)).float().cuda()


        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
        semamtics = torch.zeros((fused_point_cloud.shape[0], self.num_classes), dtype=torch.float, device="cuda")
        
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        # self._semantic = nn.Parameter(semamtics.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def make_ply(self):
        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()
        # semantic = self._semantic.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)#, semantic
        elements[:] = list(map(tuple, attributes))
        
        return elements

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))
        elements = self.make_ply()
        elements = PlyElement.describe(elements, 'vertex')
        PlyData([elements]).write(path)
        
    def load_ply(self, path=None, input_ply=None):
        if path is None:
            plydata = input_ply
        else:
            plydata = PlyData.read(path)
            plydata = plydata.elements[0]

        xyz = np.stack((np.asarray(plydata["x"]),
                        np.asarray(plydata["y"]),
                        np.asarray(plydata["z"])),  axis=1)
        opacities = np.asarray(plydata["opacity"])[..., np.newaxis]
 
        base_f_names = [p.name for p in plydata.properties if p.name.startswith("f_dc_")]
        base_f_names = sorted(base_f_names, key = lambda x: int(x.split('_')[-1]))
        extra_f_names = [p.name for p in plydata.properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        features_dc = np.zeros((xyz.shape[0], len(base_f_names)))
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(base_f_names):
            features_dc[:, idx] = np.asarray(plydata[attr_name])
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata[attr_name])
        features_dc = features_dc.reshape(features_dc.shape[0], 3, -1)
        features_extra = features_extra.reshape(features_extra.shape[0], 3, -1)
       
        scale_names = [p.name for p in plydata.properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata[attr_name])

        rot_names = [p.name for p in plydata.properties if p.name.startswith("rot_")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata[attr_name])

        # semantic_names = [p.name for p in plydata.properties if p.name.startswith("semantic_")]
        # semantic_names = sorted(semantic_names, key = lambda x: int(x.split('_')[-1]))
        # semantic = np.zeros((xyz.shape[0], len(semantic_names)))
        # for idx, attr_name in enumerate(semantic_names):
        #     semantic[:, idx] = np.asarray(plydata[attr_name])
 
        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))
        # self._semantic = nn.Parameter(torch.tensor(semantic, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree
            
    def load_state_dict(self, state_dict):  
        self._xyz = state_dict['xyz']  
        self._features_dc = state_dict['feature_dc']
        self._features_rest = state_dict['feature_rest']
        self._scaling = state_dict['scaling']
        self._rotation = state_dict['rotation']
        self._opacity = state_dict['opacity']
        # self._semantic = state_dict['semantic']
        
        if cfg.mode == 'train':
            self.training_setup()
            if 'spatial_lr_scale' in state_dict:
                self.spatial_lr_scale = state_dict['spatial_lr_scale'] 
            if 'denom' in state_dict:
                self.denom = state_dict['denom'] 
            if 'max_radii2D' in state_dict:
                self.max_radii2D = state_dict['max_radii2D'] 
            if 'xyz_gradient_accum' in state_dict:
                self.xyz_gradient_accum = state_dict['xyz_gradient_accum']
            if 'active_sh_degree' in state_dict:
                self.active_sh_degree = state_dict['active_sh_degree']
            if 'optimizer' in state_dict:
                self.optimizer.load_state_dict(state_dict['optimizer'])

        
    def state_dict(self, is_final=False):
        state_dict = {
            'xyz': self._xyz,
            'feature_dc': self._features_dc,
            'feature_rest': self._features_rest,
            'scaling': self._scaling,
            'rotation': self._rotation,
            'opacity': self._opacity,
            # 'semantic': self._semantic,
        }
        
        if not is_final:
            state_dict_extra = {
                'spatial_lr_scale': self.spatial_lr_scale,
                'denom': self.denom,
                'max_radii2D': self.max_radii2D,
                'xyz_gradient_accum': self.xyz_gradient_accum,
                'active_sh_degree': self.active_sh_degree,
                'optimizer': self.optimizer.state_dict(),
            }
            
            state_dict.update(state_dict_extra)
        
        return state_dict
    
    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        
        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_semantic(self):
        if self.semantic_mode == 'logits':
            return self._semantic
        elif self.semantic_mode == 'probabilities':
            return torch.nn.functional.softmax(self._semantic, dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def get_normals(self, camera: Camera):
        scales, rotations = self.get_scaling, self.get_rotation    
        rotations_mat = quaternion_to_matrix(rotations)    
        min_scales = torch.argmin(scales, dim=-1)
        indices = torch.arange(min_scales.shape[0])
        normals = rotations_mat[indices, :, min_scales]

        # points from gaussian to camera
        # dir_pp = (self.get_xyz - camera.camera_center.repeat(self._xyz.shape[0], 1))
        # dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True) # (N, 3)
        # dotprod = torch.sum(-dir_pp_normalized * normals, dim=1, keepdim=True) # (N, 1)
        # normals = torch.where(dotprod >= 0, normals, -normals) 

        return normals
        
    def scale_flatten_loss(self):
        scales = self.get_scaling
        sorted_scales = torch.sort(scales, dim=1, descending=False).values
        s1, s2, s3 = sorted_scales[:, 0], sorted_scales[:, 1], sorted_scales[:, 2]
        s1 = torch.clamp(s1, 0, 30)
        s2 = torch.clamp(s2, 1e-5, 30)
        s3 = torch.clamp(s3, 1e-5, 30)
        scale_flatten_loss = torch.abs(s1).mean()
        scale_flatten_loss += torch.abs(s2 / s3 + s3 / s2 - 2.).mean()
        return scale_flatten_loss
        
    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def training_setup(self):
        args = cfg.optim
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 2), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.active_sh_degree = 0
                
        l = [
            {'params': [self._xyz], 'lr': args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': args.rotation_lr, "name": "rotation"},
            # {'params': [self._semantic], 'lr': args.semantic_lr, "name": "semantic"},
        ]
        
        self.percent_dense = args.percent_dense
        self.percent_big_ws = args.percent_big_ws
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=args.position_lr_init * self.spatial_lr_scale,
            lr_final=args.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=args.position_lr_delay_mult,
            max_steps=args.position_lr_max_steps
        )
        
        self.densify_and_prune_list = ['xyz, f_dc, f_rest, opacity, scaling, rotation']#, semantic']
        self.scalar_dict = dict()
        self.tensor_dict = dict()  
        
    def update_optimizer(self):
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1] * self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1] * self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        # for i in range(self._semantic.shape[1]):
        #     l.append('semantic_{}'.format(i))
        return l


    def reset_optimizer(self, tensors_dict):
        optimizable_tensors = {}

        name_list = tensors_dict.keys()
        for group in self.optimizer.param_groups:
            if group['name'] in name_list:
                reset_tensor = tensors_dict[group['name']]

                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(reset_tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(reset_tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(reset_tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_optimizer(self, mask, prune_list = None):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:                
            if group['name'] not in prune_list:
                continue
        
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors
    
    def cat_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        name_list = tensors_dict.keys()
        for group in self.optimizer.param_groups:
            if group['name'] not in name_list:
                continue
            
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors
    
    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity) * 0.01))
        d = {'opacity': opacities_new}
        optimizable_tensors = self.reset_optimizer(d)
        self._opacity = optimizable_tensors["opacity"]

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self.prune_optimizer(valid_points_mask, 
            prune_list = ['xyz', 'f_dc', 'f_rest', 'opacity', 'scaling', 'rotation']) #, 'semantic'])

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        # self._semantic = optimizable_tensors["semantic"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]


    def densification_postfix(self, tensors_dict):
        optimizable_tensors = self.cat_optimizer(tensors_dict)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        # self._semantic = optimizable_tensors["semantic"]
        
        cat_points_num = self.get_xyz.shape[0] - self.xyz_gradient_accum.shape[0]
        self.xyz_gradient_accum = torch.cat([self.xyz_gradient_accum, torch.zeros(cat_points_num, 2).cuda()], dim=0)
        self.denom = torch.cat([self.denom, torch.zeros(cat_points_num, 1).cuda()], dim=0)
        self.max_radii2D = torch.cat([self.max_radii2D, torch.zeros(cat_points_num).cuda()], dim=0)

        # self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        # self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        # self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
                
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        padded_extent = torch.zeros((n_init_points), device="cuda")
        padded_extent[:grads.shape[0]] = scene_extent
        
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values > self.percent_dense * padded_extent)

        self.scalar_dict['points_split'] = selected_pts_mask.sum().item()
        # print(f'Number of points to split: {selected_pts_mask.sum()}')

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = quaternion_to_matrix(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)
        # new_semantic = self._semantic[selected_pts_mask].repeat(N, 1)

        self.densification_postfix({
            "xyz": new_xyz, 
            "f_dc": new_features_dc, 
            "f_rest": new_features_rest, 
            "opacity": new_opacity, 
            "scaling" : new_scaling, 
            "rotation" : new_rotation,
            # "semantic" : new_semantic,
        })

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values <= self.percent_dense * scene_extent)

        self.scalar_dict['points_clone'] = selected_pts_mask.sum().item()
        # print(f'Number of points to clone: {selected_pts_mask.sum()}')
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacity = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        # new_semantic = self._semantic[selected_pts_mask]

        self.densification_postfix({
            "xyz": new_xyz, 
            "f_dc": new_features_dc, 
            "f_rest": new_features_rest, 
            "opacity": new_opacity, 
            "scaling" : new_scaling, 
            "rotation" : new_rotation,
            # "semantic" : new_semantic,
        })
        
    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum[:, 0:1] / self.denom
        grads[grads.isnan()] = 0.0
        
        self.scalar_dict.clear()
        self.scalar_dict['points_total'] = self.get_xyz.shape[0]
        # print(f'Number of current gaussians: {self.get_xyz.shape[0]}')

        # Clone and Split        
        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        # Prune 
        prune_mask = (self.get_opacity < min_opacity).squeeze()
        # prune_mask = torch.logical_or(prune_mask, (self.get_scaling < 0.01).squeeze())
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > extent * self.percent_big_ws
            # prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
            prune_mask = torch.logical_or(prune_mask, big_points_ws)



        self.prune_points(prune_mask)
        self.scalar_dict['points_pruned'] = prune_mask.sum().item()            
        # print(f'Number of pruned gaussians: {prune_mask.sum()}')
        
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 2), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

        torch.cuda.empty_cache()
        
        return self.scalar_dict, self.tensor_dict

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter, 0:1] += torch.norm(viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1
        
    def add_densification_stats_grad(self, viewspace_point_tensor_grad, update_filter):
        self.xyz_gradient_accum[update_filter, 0:1] += torch.norm(viewspace_point_tensor_grad[update_filter, :2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1
        
    def parse_camera(self, camera: Camera):
        pass

    def weighted_random_sampling(self, world_coords, colors, normals, mask, acc, target_count=5000, priority_mask=None, return_indices=False):
        H, W = mask.shape

        # Flatten
        world_coords_flat = world_coords.view(-1, 3)
        colors_flat = colors.view(-1, 3)
        normals_flat = normals.view(-1, 3)
        mask_flat = mask.view(-1)
        acc_flat = acc.view(-1)

        # Apply mask
        valid_coords = world_coords_flat[mask_flat]
        valid_colors = colors_flat[mask_flat]
        valid_acc = acc_flat[mask_flat]
        valid_normals = normals_flat[mask_flat]

        N = valid_coords.shape[0]
        if N == 0:
            result = (valid_coords, valid_colors, valid_normals)
            return result + (mask_flat.nonzero(as_tuple=True)[0],) if return_indices else result

        # Compute inverse weight: low acc => high weight
        # weights = 1.0 - valid_acc  # acc越小权重越大

        weights = torch.where(valid_acc < 0.4, 1.0, torch.where(valid_acc < 0.7, 0.3, torch.where(valid_acc < 0.9, 0.1, 0.05)))
        # print("new")
        weights = weights.clamp(min=1e-6)  # 避免为0
        weights = weights / weights.sum()  # 归一化

        # Weighted sampling
        sample_indices = torch.arange(N, device=mask.device)
        target_count = max(0, int(target_count))
        if target_count == 0:
            sample_indices = sample_indices[:0]
        elif N > target_count:
            if priority_mask is None:
                sample_indices = torch.multinomial(weights, target_count, replacement=False)
            else:
                priority = priority_mask.reshape(-1)[mask_flat]
                required = priority.nonzero(as_tuple=True)[0]
                if len(required) > target_count:
                    sample_indices = required[torch.randperm(len(required), device=mask.device)[:target_count]]
                else:
                    remaining = (~priority).nonzero(as_tuple=True)[0]
                    extra = torch.multinomial(weights[remaining], target_count - len(required), replacement=False) if target_count > len(required) else remaining[:0]
                    sample_indices = torch.cat((required, remaining[extra]))
        result = (valid_coords[sample_indices], valid_colors[sample_indices], valid_normals[sample_indices])
        return result + (mask_flat.nonzero(as_tuple=True)[0][sample_indices],) if return_indices else result


    @staticmethod
    def _completion_voxel_keys(xyz, voxel_size, origin):
        # 三个 int64 组成精确键，避免空间哈希碰撞；CPU 上按字典序查询。
        cells = np.ascontiguousarray(np.floor((xyz - origin) / voxel_size), dtype=np.int64)
        return cells.view(np.dtype([('x', np.int64), ('y', np.int64), ('z', np.int64)]))[:, 0]

    @torch.no_grad()
    def filter_completion_candidates(self, xyz, voxel_size, origin=None, grid_max=None, priority=None):
        """普通候选按格去重并排除已有占用；缺失射线的核心候选优先保留。"""
        voxel_size = np.broadcast_to(np.asarray(voxel_size, dtype=np.float64), (3,)).copy()
        origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=np.float64)
        xyz_cpu = xyz.detach().cpu().numpy().astype(np.float64)
        valid = np.isfinite(xyz_cpu).all(axis=1)
        if grid_max is not None:
            grid_max = np.asarray(grid_max, dtype=np.float64)
            valid &= ((xyz_cpu >= origin) & (xyz_cpu <= grid_max)).all(axis=1)
        candidates = np.flatnonzero(valid)
        priority = np.zeros(len(xyz_cpu), dtype=np.bool_) if priority is None else priority.detach().cpu().numpy().astype(np.bool_)
        keys = self._completion_voxel_keys(xyz_cpu[candidates], voxel_size, origin)
        order = np.random.permutation(len(candidates))
        order = order[np.argsort(~priority[candidates[order]], kind='stable')]
        keys, first = np.unique(keys[order], return_index=True)
        candidates = candidates[order[first]]
        # 不同缺失射线可落入同一个 3D 格子；每个目标选中的核心候选均保留。
        candidates = np.concatenate((np.flatnonzero(valid & priority), candidates[~priority[candidates]]))
        keys = self._completion_voxel_keys(xyz_cpu[candidates], voxel_size, origin)
        self.completion_stats['after_downsample'] = len(candidates)
        self.completion_stats['voxel_size'] = voxel_size.tolist()
        if not len(candidates):
            self.completion_stats['after_overlap'] = 0
            return torch.empty(0, dtype=torch.long, device=xyz.device)

        cache = self._completion_occupancy
        if cache is None or not np.array_equal(cache['voxel_size'], voxel_size) or not np.array_equal(cache['origin'], origin):
            occupied = []
            # 分块构建占用表，不产生全场景逐点距离矩阵或持久 GPU 缓存。
            for start in range(0, self._xyz.shape[0], 262144):
                existing = self._xyz[start:start + 262144].detach()
                opacity = self.opacity_activation(self._opacity[start:start + 262144].detach()).flatten()
                scaling = self.scaling_activation(self._scaling[start:start + 262144].detach())
                reliable = (torch.isfinite(existing).all(dim=1) & (opacity >= 0.1)
                            & torch.isfinite(scaling).all(dim=1)
                            & ((scaling >= float(voxel_size.min() * 0.25)).sum(dim=1) >= 2))
                existing_cpu = existing[reliable].cpu().numpy().astype(np.float64)
                if grid_max is not None:
                    existing_cpu = existing_cpu[((existing_cpu >= origin) & (existing_cpu <= grid_max)).all(axis=1)]
                occupied.append(np.unique(self._completion_voxel_keys(existing_cpu, voxel_size, origin)))
            occupied = np.unique(np.concatenate(occupied)) if occupied else keys[:0]
            cache = {'voxel_size': voxel_size, 'origin': origin.copy(), 'keys': occupied}
            self._completion_occupancy = cache

        occupied = cache['keys']
        positions = np.searchsorted(occupied, keys)
        covered = positions < len(occupied)
        covered[covered] = occupied[positions[covered]] == keys[covered]
        covered &= ~priority[candidates]
        candidates = candidates[~covered]
        self.completion_stats['after_overlap'] = len(candidates)
        return torch.as_tensor(candidates, dtype=torch.long, device=xyz.device)

    @staticmethod
    def completion_target_results(missing_uv, core_radius=2, status='no_views'):
        if missing_uv is None:
            return []
        return [{'uv': [int(u), int(v)], 'core_radius': int(core_radius), 'status': status,
                 'valid_candidates': 0, 'selected_pixels': 0} for u, v in missing_uv]

    def prepare_completion_core(self, mask, missing_uv, core_radius):
        targets = self.completion_target_results(missing_uv, core_radius, 'no_valid_candidates')
        self.completion_stats['targets'] = targets
        priority = torch.zeros_like(mask)
        if not targets:
            return priority
        mask_cpu = mask.detach().cpu().numpy()
        height, width = mask.shape
        for target in targets:
            u, v = target['uv']
            x0, x1 = max(0, u - core_radius), min(width, u + core_radius + 1)
            y0, y1 = max(0, v - core_radius), min(height, v + core_radius + 1)
            ys, xs = np.nonzero(mask_cpu[y0:y1, x0:x1])
            target['valid_candidates'] = len(xs)
            if len(xs):
                xs, ys = xs + x0, ys + y0
                closest = np.argmin((xs - u) ** 2 + (ys - v) ** 2)
                priority[int(ys[closest]), int(xs[closest])] = True
                target['status'] = 'filtered'
        return priority

    def finish_completion_targets(self, selected_mask):
        selected = selected_mask.detach().cpu().numpy()
        height, width = selected.shape
        for target in self.completion_stats.get('targets', []):
            u, v = target['uv']; radius = target['core_radius']
            count = int(selected[max(0, v - radius):min(height, v + radius + 1),
                                 max(0, u - radius):min(width, u + radius + 1)].sum())
            target['selected_pixels'] = count
            if count:
                target['status'] = 'inserted'

    @torch.no_grad()
    def update_completion_occupancy(self, xyz):
        # 只登记实际入点；即使初始化透明度低，本窗口也不在同格反复补点。
        cache = self._completion_occupancy
        keys = self._completion_voxel_keys(xyz.detach().cpu().numpy().astype(np.float64),
                                           cache['voxel_size'], cache['origin'])
        cache['keys'] = np.union1d(cache['keys'], keys)

    def densify_from_depth_propagation(self, K, cam2target, propagated_depth, propagated_normal, filter_mask, acc, gt_image, init_opacity=0.5, target_count=2000, *, missing_uv=None, core_radius=2):
        # inverse project pixels into 3D scenes
        # K = viewpoint_cam.K
        # cam2world = viewpoint_cam.world_view_transform.transpose(0, 1).inverse()

        height, width = propagated_depth.shape
        self.completion_stats = {'candidate_points': int(filter_mask.sum()), 'after_downsample': 0,
                                 'after_overlap': 0, 'after_sampling': 0}
        y, x = torch.meshgrid(torch.arange(0, height), torch.arange(0, width))
        coordinates = torch.stack([x.to(propagated_depth.device), y.to(propagated_depth.device), torch.ones_like(propagated_depth)], dim=-1)
        coordinates = coordinates.view(-1, 3).to(K.device).to(torch.float32)
        coordinates_3D = (K.inverse() @ coordinates.T).T
        coordinates_3D *= propagated_depth.view(-1, 1)

        world_coordinates_3D = (cam2target[:3, :3] @ coordinates_3D.T).T + cam2target[:3, 3]
        world_coordinates_3D = world_coordinates_3D.view(height, width, 3)
        
        propagated_normal_cam = propagated_normal.permute(1,2,0).view(-1, 3)
        world_normal = (cam2target[:3, :3] @ propagated_normal_cam.T).T
        world_normal = world_normal.view(height, width, 3)

        gt_image_permuted = gt_image.permute(1, 2, 0)

################# visualize if correct #######################
        # import open3d as o3d
        # world_origin = o3d.geometry.PointCloud()
        # world_origin.points = o3d.utility.Vector3dVector(self.get_xyz.cpu().detach().numpy())
        # # o3d.visualization.draw_geometries([world_origin])

        # # points_xyz = world_coordinates_3D[filter_mask].detach().cpu().numpy()
        # # points_clr = gt_image_permuted[filter_mask].detach().cpu().numpy()
        # # points_n = world_normal[filter_mask].cpu().detach().numpy()

        # points_xyz = coordinates_3D.view(height, width, 3)[filter_mask].detach().cpu().numpy()
        # points_clr = gt_image_permuted[filter_mask].detach().cpu().numpy()
        # points_n = propagated_normal_cam.view(height, width, 3)[filter_mask].cpu().detach().numpy()

        # point_cloud = o3d.geometry.PointCloud()
        # point_cloud.points = o3d.utility.Vector3dVector(points_xyz)
        # point_cloud.colors = o3d.utility.Vector3dVector(points_clr)

        # normal_lines = []
        # line_colors = []
        # # tmp = points_xyz_vehicle[mask_cam] @ ego_pose.T
        # tmp = points_xyz[:,:3]

        # for j in range(tmp.shape[0]):
        #     p1 = tmp[j]
        #     p2 = tmp[j] + points_n[j] * 0.2  # 放大法向量
        #     normal_lines.append([p1, p2])
        #     line_colors.append([1, 0, 0])  # 颜色（红色表示法向量）

        # line_set = o3d.geometry.LineSet()
        # line_set.points = o3d.utility.Vector3dVector(np.vstack(normal_lines))
        # line_set.lines = o3d.utility.Vector2iVector(np.arange(len(normal_lines) * 2).reshape(-1, 2))
        # line_set.colors = o3d.utility.Vector3dVector(np.array(line_colors))

        # # FOR1 = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1, origin=[0, 0, 0])
        # cam_meshs = create_custom_camera_visualization(
        #     view_width_px=width,
        #     view_height_px=height,
        #     intrinsic=K[:3, :3].cpu().detach().numpy(),
        #     extrinsic=np.eye(4),
        #     scale=1,
        #     line_radius=0.03,
        #     color=[1,0,0]
        # )

        # # o3d.visualization.draw_geometries([point_cloud, world_origin, line_set, FOR1])
        # o3d.visualization.draw_geometries([point_cloud, line_set] + cam_meshs)
##################################################
        # #mask the points below the confidence threshold
        # #downsample the pixels; 1/4
        # if filter_mask[::8, ::8].sum() > 100:
        #     step_size = 8
        # elif filter_mask[::4, ::4].sum() > 100:
        #     step_size = 4
        # elif filter_mask[::2, ::2].sum() > 100:
        #     step_size = 2
        # else:
        #     step_size = 1

        # world_coordinates_3D_downsampled = world_coordinates_3D[::step_size, ::step_size]
        # filter_mask_downsampled = filter_mask[::step_size, ::step_size]
        # gt_image_downsampled = gt_image_permuted[::step_size, ::step_size]
        # world_coordinates_3D_downsampled = world_coordinates_3D_downsampled[filter_mask_downsampled]
        # color_downsampled = gt_image_downsampled[filter_mask_downsampled]

        priority_mask = self.prepare_completion_core(filter_mask, missing_uv, core_radius)
        candidate_indices = filter_mask.reshape(-1).nonzero(as_tuple=True)[0]
        if candidate_indices.numel() == 0:
            return
        keep = self.filter_completion_candidates(world_coordinates_3D.reshape(-1, 3)[candidate_indices], voxel_size=0.1,
                                                 priority=priority_mask.reshape(-1)[candidate_indices])
        filter_mask = torch.zeros_like(filter_mask)
        filter_mask.view(-1)[candidate_indices[keep]] = True
        if keep.numel() == 0:
            return

        world_coordinates_3D_downsampled, color_downsampled, world_normal_downsampled, selected_pixels = self.weighted_random_sampling(
            world_coords=world_coordinates_3D,
            colors=gt_image_permuted,
            normals=world_normal, 
            mask=filter_mask,
            acc=acc,
            target_count=target_count, priority_mask=priority_mask, return_indices=True
        )
        self.completion_stats['after_sampling'] = world_coordinates_3D_downsampled.shape[0]
        if selected_pixels.numel() == 0:
            return


        # import open3d as o3d
        # point_cloud = o3d.geometry.PointCloud()
        # point_cloud.points = o3d.utility.Vector3dVector(world_coordinates_3D_downsampled.detach().cpu().numpy())
        # point_cloud.colors = o3d.utility.Vector3dVector(color_downsampled.cpu().detach().numpy())
        # FOR1 = o3d.geometry.TriangleMesh.create_coordinate_frame(size=5, origin=[0, 0, 0])
        # o3d.visualization.draw_geometries([point_cloud, FOR1])



        # initialize gaussians
        fused_point_cloud = world_coordinates_3D_downsampled
        fused_color = RGB2SH(color_downsampled)
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).to(fused_color.device)
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        original_point_cloud = self.get_xyz

        # import open3d as o3d
        # point_cloud_origin = o3d.geometry.PointCloud()
        # point_cloud_origin.points = o3d.utility.Vector3dVector(original_point_cloud.detach().cpu().numpy())
        # point_cloud_origin.colors = o3d.utility.Vector3dVector(np.ones_like(original_point_cloud.detach().cpu().numpy()) * 0.7)

        # FOR1 = o3d.geometry.TriangleMesh.create_coordinate_frame(size=5, origin=[0, 0, 0])
        # o3d.visualization.draw_geometries([point_cloud, point_cloud_origin, FOR1])



        # initialize the scale from the mode, if using the distance to calculate, there are outliers, if using the whole gaussians, it is memory consuming
        # quantile_scale = torch.quantile(self.get_scaling, 0.5, dim=0)
        # scales = self.scaling_inverse_activation(quantile_scale.unsqueeze(0).repeat(fused_point_cloud.shape[0], 1))
        fused_shape = fused_point_cloud.shape[0]
        all_point_cloud = torch.concat([fused_point_cloud, original_point_cloud], dim=0)
        torch.cuda.empty_cache()
        all_dist2 = torch.clamp_min(distCUDA2(all_point_cloud), 0.0000001)
        dist2 = all_dist2[:fused_shape]        
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)


        axis = torch.vstack([-world_normal_downsampled[:,1], world_normal_downsampled[:,0], torch.zeros_like(world_normal_downsampled[:,0])]).T
        # axis_norm = np.linalg.norm(axis, axis=1)
        # mask = axis_norm > 1e-6
        # axis[mask] /= axis_norm[mask].reshape(-1,1)
        # axis[~mask][:, 0] = 0
        # axis[~mask][:, 1] = 0
        # axis[~mask][:, 2] = 1
        # half_theta = np.arccos(world_normal_downsampled[:,2]) / 2
        # q_w = np.cos(half_theta).reshape(-1,1)
        # q_xyz = axis * np.sin(half_theta).reshape(-1,1)
        # rots = torch.from_numpy(np.concatenate([q_w, q_xyz], axis=1)).float().cuda()
        axis_norm = torch.norm(axis, dim=1)
        mask = axis_norm > 1e-6
        axis[mask] /= axis_norm[mask, None]
        axis[~mask][:, 0] = 0
        axis[~mask][:, 1] = 0
        axis[~mask][:, 2] = 1
        half_theta = torch.arccos(world_normal_downsampled[:,2:3].clamp(-1., 1.)) / 2
        q_w = torch.cos(half_theta)
        q_xyz = axis * torch.sin(half_theta)
        rots = torch.hstack([q_w, q_xyz]).float().cuda()

        # rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        # rots[:, 0] = 1

        opacities = inverse_sigmoid(init_opacity * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        new_xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        new_features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        new_features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        new_scaling = nn.Parameter(scales.requires_grad_(True))
        new_rotation = nn.Parameter(rots.requires_grad_(True))
        new_opacity = nn.Parameter(opacities.requires_grad_(True))

        #update gaussians
        # self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation)
        self.densification_postfix({
            "xyz": new_xyz, 
            "f_dc": new_features_dc, 
            "f_rest": new_features_rest, 
            "opacity": new_opacity, 
            "scaling" : new_scaling, 
            "rotation" : new_rotation,
            # "semantic" : new_semantic,
        })
        self.update_completion_occupancy(fused_point_cloud)
        selected_mask = torch.zeros_like(filter_mask)
        selected_mask.view(-1)[selected_pixels] = True
        self.finish_completion_targets(selected_mask)

    def visualize_gaussian_centers(self):
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        xyz = self.get_xyz.cpu().detach().numpy()
        color = SH2RGB(self._features_dc).cpu().detach().numpy()[:,0,:]

        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(color)
        voxels = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=0.15)

        FOR1 = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1, origin=[0, 0, 0])
        o3d.visualization.draw_geometries([voxels, FOR1])
