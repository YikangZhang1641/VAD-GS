import numpy as np
import torch
import matplotlib.pyplot as plt
from lib.models.mvs import depth_propagation, get_actor_pose_world
from lib.models.completion_depth import complete_depth, read_completion_depth, numpy as _numpy
from lib.datasets.vggt_prediction_io import get_vggt_pixel_source_views


def _completion_mask(camera, actor_id=None):
    dynamic = _numpy(camera.guidance['dynamic_mask'])
    mask = np.all(dynamic == 255, axis=0) if actor_id is None else np.any(dynamic == actor_id, axis=0)
    return mask & ~_numpy(camera.guidance['sky_mask']).squeeze().astype(bool)


def _completion_guess(camera, depth, normal, layer='background'):
    suffix = '' if layer == 'background' else '_' + layer
    known = camera.guidance['complete_depth_kind' + suffix].to(depth.device)
    known = (known == 1) | (known == 4)
    depth, normal = depth.clone(), normal.clone()
    depth[known] = camera.guidance['complete_depth' + suffix].to(depth.device)[known]
    saved_normal = camera.guidance['complete_normal' + suffix].to(normal)
    normal_valid = known & torch.isfinite(saved_normal).all(dim=0) & (saved_normal.norm(dim=0) > 1e-6)
    normal[:, normal_valid] = saved_normal[:, normal_valid]
    return depth, normal


def _background_observations(camera, missing_uv, dataset, trellis, allowed_views):
    """-1 means unknown availability, not proof of a single-view surface."""
    if missing_uv is None:
        return None
    counts = np.full(len(missing_uv), -1, np.int32)
    allowed = set(allowed_views) - {camera.id}
    voxel = camera.guidance.get('bkgd_voxel')
    visible_ids = np.flatnonzero(voxel[2]) if voxel is not None else np.empty(0, np.int64)
    prior = dataset.scene_info.metadata.get('vggt_voxel_info')
    prior_ids = camera.guidance.get('vggt_voxel_id')
    for i, (u, v) in enumerate(missing_uv):
        if voxel is not None and voxel[0][v, u] > 0 and voxel[1][v, u] >= 0:
            index = int(voxel[1][v, u])
            if index < len(visible_ids):
                views = np.flatnonzero(trellis.get_visibility()[visible_ids[index]])
                counts[i] = len(allowed.intersection(map(int, views)))
                continue
        if prior is not None and prior_ids is not None and int(prior_ids[v, u]) >= 0:
            views = get_vggt_pixel_source_views(camera, prior, int(u), int(v))
            counts[i] = len(allowed.intersection(map(int, views)))
    return counts


def background_completion_depth(viewpoint_cam, viewpoint_full_stack):
    return read_completion_depth(viewpoint_cam.id, viewpoint_full_stack,
        lambda ref: viewpoint_full_stack[ref].world_view_transform.T,
        lambda ref: _completion_mask(viewpoint_full_stack[ref]))


def _background_depth(viewpoint_cam, src_idxs, viewpoint_full_stack, dataset, gaussians,
                      render_cache, request_mask, missing_uv, core_radius, iteration,
                      *, exact_targets=False):
    def propagate(ref, sources):
        package = render_cache[ref]
        device = viewpoint_cam.K.device
        depth, normal = _completion_guess(viewpoint_full_stack[ref], package['depth'][0].to(device),
                                          package['normals'].to(device))
        return depth_propagation(ref, sources, depth, normal, viewpoint_full_stack, dataset,
                                 vehicle_name=None, patch_size=20)

    result = complete_depth(viewpoint_cam.id, src_idxs, viewpoint_full_stack,
        request_mask, propagate,
        lambda ref: _completion_mask(viewpoint_full_stack[ref]),
        lambda ref: viewpoint_full_stack[ref].world_view_transform.T,
        missing_uv=missing_uv, core_radius=core_radius, iteration=iteration, epoch=iteration,
        exact_targets=exact_targets,
        observation_counts=_background_observations(viewpoint_cam, missing_uv, dataset,
                            gaussians.background.grape_trellis, render_cache))
    depth, normal, valid, stats = result
    device = viewpoint_cam.K.device
    return (torch.as_tensor(depth, device=device), torch.as_tensor(normal, device=device),
            torch.as_tensor(valid, device=device), stats)


@torch.no_grad()
def plot_densification_projection(viewpoint_cam, gaussians, points_before, gt_image, ax, *, iteration):
    """Project only the Gaussian centers actually appended by this reference view's completion."""
    ax.imshow(gt_image.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy())
    added_total = 0
    for index, (model_name, count_before) in enumerate(points_before.items()):
        model = getattr(gaussians, model_name)
        xyz = model._xyz[count_before:].detach()
        added = xyz.shape[0]
        added_total += added
        if added == 0:
            continue
        if model_name != 'background':
            o2w = get_actor_pose_world(gaussians.actor_pose, model.track_id, viewpoint_cam).to(xyz)
            xyz = xyz @ o2w[:3, :3].T + o2w[:3, 3]
        w2c = viewpoint_cam.world_view_transform.T.to(xyz)
        camera_xyz = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        in_front = torch.isfinite(camera_xyz).all(dim=1) & (camera_xyz[:, 2] > 1e-6)
        projected = camera_xyz[in_front] @ viewpoint_cam.K.to(xyz).T
        uv = projected[:, :2] / projected[:, 2:3]
        inside = (torch.isfinite(uv).all(dim=1)
                  & (uv[:, 0] >= 0) & (uv[:, 0] < viewpoint_cam.image_width)
                  & (uv[:, 1] >= 0) & (uv[:, 1] < viewpoint_cam.image_height))
        uv = uv[inside].cpu().numpy()
        color = 'deepskyblue' if model_name == 'background' else plt.get_cmap('tab10')(index % 10)
        ax.scatter(uv[:, 0], uv[:, 1], s=3, color=color, alpha=0.65, linewidths=0,
                   label=f'{model_name}: {added} added, {len(uv)} in frame')
    if added_total:
        ax.legend(fontsize=8)
    else:
        ax.text(0.02, 0.98, 'No points added', transform=ax.transAxes, va='top',
                color='white', bbox=dict(facecolor='black', alpha=0.6))
    ax.set_title(f'Actual added Gaussian centers | View {viewpoint_cam.id} | Iteration {iteration} | {added_total} added')
    ax.set_xlim(-0.5, viewpoint_cam.image_width - 0.5)
    ax.set_ylim(viewpoint_cam.image_height - 0.5, -0.5)
    ax.set_axis_off()

@torch.no_grad()
def reconstruct_global(viewpoint_cam, viewpoint_full_stack, dataset, gaussians, render_cache,
                       cams_per_frame, iteration, optim_args, gt_image, sky_mask, dynamic_mask, mono_normal, soft_render_pkg,
                       *, missing_uv=None):
    """Complete the reference background using the previous training stack's render cache."""
    randidx = viewpoint_cam.id
    FULL_STACK_LENGTH = len(viewpoint_full_stack)
    visibility = gaussians.background.grape_trellis.get_visibility()
    # src_idxs = [randidx+itv*cams_per_frame for itv in [-2, -1, 1, 2] if ((itv*cams_per_frame + randidx > 0) and (itv*cams_per_frame + randidx < FULL_STACK_LENGTH))] # 随机选一个视角，与前后2帧作patch matching
    src_idxs = []

    pre = randidx - cams_per_frame
    while pre >= 0 and (pre not in render_cache or visibility[:, pre].sum() == 0):
        pre -= cams_per_frame
    if pre >= 0:
        src_idxs.append(pre)

    pre -= cams_per_frame
    while pre >= 0 and (pre not in render_cache or visibility[:, pre].sum() == 0):
        pre -= cams_per_frame
    if pre >= 0:
        src_idxs.append(pre)

    post = randidx + cams_per_frame
    while post < FULL_STACK_LENGTH and (post not in render_cache or visibility[:, post].sum() == 0):
        post += cams_per_frame
    if post < FULL_STACK_LENGTH:
        src_idxs.append(post)

    post += cams_per_frame
    while post < FULL_STACK_LENGTH and (post not in render_cache or visibility[:, post].sum() == 0):
        post += cams_per_frame
    if post < FULL_STACK_LENGTH:
        src_idxs.append(post)
    request_mask = _completion_mask(viewpoint_cam)
    propagated_depth, propagated_normal, propagated_mask, depth_stats = _background_depth(
        viewpoint_cam, src_idxs, viewpoint_full_stack, dataset, gaussians, render_cache,
        request_mask, missing_uv, 2, iteration)
    mono_normal[:, propagated_mask] = propagated_normal[:, propagated_mask]
    gaussians.background.completion_stats = {'complete_depth': depth_stats}

    # 这一部分补点要考虑，是否一直在反复补充同一区域特定部分，而另一部分始终未补充且导致检测缺失。
    if propagated_mask.sum() > 100: 
        K = viewpoint_cam.K
        cam2target = viewpoint_cam.world_view_transform.transpose(0, 1).inverse()
        bkgd_count = gaussians.background.get_xyz.shape[0]
        if bkgd_count < 1e6:
            target_count = propagated_mask.sum()  # min(propagated_mask.sum() // 4, 800)
        elif bkgd_count < 2e6:
            target_count = propagated_mask.sum() // 4 # min(propagated_mask.sum() // 16, 400)
        else:
            target_count = propagated_mask.sum() // 16 # min(propagated_mask.sum() // 64, 200)
        # only for debug. 后续关闭
        acc = soft_render_pkg['acc']
        gaussians.background.densify_from_depth_propagation(K, cam2target, propagated_depth, propagated_normal, propagated_mask.to(torch.bool), acc, gt_image, init_opacity=0.1, target_count=target_count) 
    gaussians.background.completion_stats['complete_depth'] = depth_stats


@torch.no_grad()
def reconstruct_local(ref_src_views, viewpoint_cam, viewpoint_full_stack, dataset, gaussians,
                      render_cache, mono_normal, soft_render_pkg, *, reconstruction_mask, missing_uv,
                      iteration, optim_args, gt_image, sky_mask, dynamic_mask, sample_radius=16, core_radius=2,
                      depth_only=False, cached_only=False):
    """Complete background squares; sample_radius is the half-side length.

    depth_only updates the records without insertion; cached_only samples them without MVS.
    """
    # # Debug: reference first, followed by selected prior source views.
    # fig, axes = plt.subplots(1, len(ref_src_views), figsize=(5 * len(ref_src_views), 4), squeeze=False)
    # for i, view_id in enumerate(ref_src_views):
    #     camera = viewpoint_full_stack[view_id]
    #     axes[0, i].imshow(camera.original_image.detach().permute(1, 2, 0).cpu().numpy())
    #     axes[0, i].set_title(f"{'ref' if i == 0 else 'src'} {view_id}\n{camera.image_name}")
    #     axes[0, i].axis('off')
    # fig.tight_layout()
    # plt.show()
    
    randidx = viewpoint_cam.id
    model = gaussians.background
    targets = model.completion_target_results(missing_uv, core_radius)
    model.completion_stats = {'targets': targets}
    src_idxs = [view_id for view_id in ref_src_views[1:] if view_id in render_cache]
    obj_mask = _numpy(reconstruction_mask).astype(np.bool_)
    square_mask = np.zeros_like(obj_mask)
    height, width = obj_mask.shape
    for u, v in missing_uv:
        square_mask[max(0, v - sample_radius):min(height, v + sample_radius),
                    max(0, u - sample_radius):min(width, u + sample_radius)] = True
    obj_mask = obj_mask & square_mask

    if cached_only:
        depth, normal, valid = background_completion_depth(viewpoint_cam, viewpoint_full_stack)
        valid = valid & obj_mask
        kinds = _numpy(viewpoint_cam.guidance['complete_depth_kind'])
        depth_stats = dict(reused_depth=True, patchmatch_calls=0, source_views=[], mono_pixels=0,
                           valid_pixels=int(valid.sum()), mvs_pixels=int((valid & (kinds == 1)).sum()),
                           lidar_pixels=int((valid & (kinds == 4)).sum()),
                           ambiguous_pixels=int((obj_mask & (kinds == 3)).sum()))
        device = viewpoint_cam.K.device
        propagated_depth = torch.as_tensor(depth, device=device)
        propagated_normal = torch.as_tensor(normal, device=device)
        propagated_mask = torch.as_tensor(valid, device=device)
    else:
        propagated_depth, propagated_normal, propagated_mask, depth_stats = _background_depth(
            viewpoint_cam, src_idxs, viewpoint_full_stack, dataset, gaussians, render_cache,
            obj_mask, missing_uv, core_radius, iteration, exact_targets=True)
    if depth_only:
        model.completion_stats = {'complete_depth': depth_stats, 'depth_targets': missing_uv.tolist()}
        return
    mono_normal[:, propagated_mask] = propagated_normal[:, propagated_mask]

    valid_count = int(propagated_mask.sum())
    for target in targets:
        target['status'] = 'no_valid_candidates'
    if valid_count > 0:
        K = viewpoint_cam.K
        cam2target = viewpoint_cam.world_view_transform.transpose(0, 1).inverse()
        target_count = valid_count

        # bkgd_count = gaussians.background.get_xyz.shape[0]
        # if bkgd_count < 1e6:
        #     target_count = valid_count
        # elif bkgd_count < 2e6:
        #     target_count = max(1, valid_count // 4)
        # else:
        #     target_count = max(1, valid_count // 16)
        # only for debug. 后续关闭
        acc = soft_render_pkg['acc']
        gaussians.background.densify_from_depth_propagation(K, cam2target, propagated_depth, propagated_normal, propagated_mask.to(torch.bool), acc, gt_image, init_opacity=0.3, target_count=target_count,
                                                          missing_uv=missing_uv, core_radius=core_radius)
        targets = model.completion_stats['targets']
    model.completion_stats['complete_depth'] = depth_stats
    return targets



@torch.no_grad()
def reconstruct_actor(ref_src_views, dynamic_id, viewpoint_cam, viewpoint_full_stack, dataset, gaussians,
                      gaussians_renderer, iteration, optim_args, gt_image, sky_mask, dynamic_mask,
                      mono_normal, obj_render_pkg, *, missing_uv, sample_radius=16, core_radius=2,
                      allowed_view_ids=None):
    """Complete an actor using caller-selected views and its reference render.

    ref_src_views contains the reference ID first, followed by source IDs.
    Actor eligibility and view selection are checked by the caller.
    Insert points only within the actor mask and squares around missing samples.
    Update mono_normal in place.
    """
    
    randidx = viewpoint_cam.id
    obj_name = "obj_%.3d"%dynamic_id
    render_acc = obj_render_pkg['acc']
    # 高覆盖区域使用 camera-Z；低覆盖区域不给深度初值，让 PatchMatch 搜索。
    rendered_depth = torch.where(render_acc[0] >= 0.5,
                                 obj_render_pkg['depth'][0] / render_acc[0].clamp_min(1e-6), 0.)
    rendered_normal = obj_render_pkg['normals']
    obj_model = getattr(gaussians, obj_name)
    targets = obj_model.completion_target_results(missing_uv, core_radius)
    obj_model.completion_stats = {'targets': targets}
    obj_mask = torch.any(dynamic_mask==dynamic_id, axis=0)
    square_mask = torch.zeros_like(obj_mask)
    height, width = obj_mask.shape
    for u, v in missing_uv:
        square_mask[max(0, v - sample_radius):min(height, v + sample_radius),
                    max(0, u - sample_radius):min(width, u + sample_radius)] = True
    obj_mask = obj_mask & square_mask
    if sky_mask is not None:
        obj_mask = obj_mask & ~sky_mask[0]


    track_id = obj_model.track_id
    obj_views = dataset.scene_info.metadata["obj_view_dict"][track_id]
    # Keep the reference object-to-world pose for consistency and insertion.
    ref_o2w = get_actor_pose_world(gaussians.actor_pose, track_id, viewpoint_cam)
    obj_rots = ref_o2w[:3, :3].unsqueeze(0)
    obj_trans = ref_o2w[:3, 3]

    vehicle_name = int(dynamic_id)
    # Use the supplied source IDs directly; do not sample or rank views here.
    src_idxs = [src_idx for src_idx in ref_src_views[1:] if src_idx in obj_views and src_idx != randidx]
    def actor_pose(ref):
        camera = viewpoint_full_stack[ref]
        o2w = get_actor_pose_world(gaussians.actor_pose, track_id, camera)
        return camera.world_view_transform.T @ o2w

    def propagate(ref, sources):
        if ref == randidx:
            depth, normal = rendered_depth, rendered_normal
        else:
            camera = viewpoint_full_stack[ref]
            gaussians.set_visibility([obj_name])
            gaussians.parse_camera(camera)
            package = gaussians_renderer.render_kernel(camera, gaussians)
            acc = package['acc'][0]
            depth = torch.where(acc >= .5, package['depth'][0] / acc.clamp_min(1e-6), 0.)
            normal = package['normals']
        depth, normal = _completion_guess(viewpoint_full_stack[ref], depth, normal, obj_name)
        return depth_propagation(ref, sources, depth, normal, viewpoint_full_stack, dataset,
                                 vehicle_name=vehicle_name, patch_size=20, actor_pose=gaussians.actor_pose)

    train_views = None if allowed_view_ids is None else set(map(int, allowed_view_ids))
    # No per-pixel actor voxel geometry is used. Only an actor seen in <=2
    # training views proves that its surface cannot have two supporting sources.
    available = len(train_views.intersection(obj_views)) - 1 if train_views is not None else -1
    observations = np.full(len(missing_uv), available if 0 <= available < 2 else -1, np.int32)
    depth, normal, valid, depth_stats = complete_depth(randidx, src_idxs, viewpoint_full_stack,
        obj_mask, propagate,
        lambda ref: _completion_mask(viewpoint_full_stack[ref], dynamic_id), actor_pose,
        layer=obj_name, missing_uv=missing_uv, core_radius=core_radius,
        iteration=iteration, epoch=iteration, observation_counts=observations)
    propagated_depth = torch.as_tensor(depth, device=rendered_depth.device)
    propagated_normal = torch.as_tensor(normal, device=rendered_depth.device)
    propagated_mask = torch.as_tensor(valid, device=rendered_depth.device)
    mono_normal[:, propagated_mask] = propagated_normal[:, propagated_mask]

    valid_count = int(propagated_mask.sum())
    for target in targets:
        target['status'] = 'no_valid_candidates'
    if valid_count > 0:
        K = viewpoint_cam.K
        cam2target = viewpoint_cam.world_view_transform.transpose(0, 1).inverse()
        
        target_count = valid_count
        
        # actor_count = obj_model.get_xyz.shape[0]
        # if actor_count < 1000:
        #     target_count = min(valid_count // 2, 800)
        # elif actor_count < 2000:
        #     target_count = min(valid_count // 4, 500)
        # elif actor_count < 4000:
        #     target_count = min(valid_count // 8, 200)
        # else:
        #     target_count = min(valid_count // 16, 100)

        # target_count = min(valid_count, max(10, target_count))
        obj_model.densify_from_depth_propagation(K, cam2target, propagated_depth, propagated_normal, propagated_mask.to(torch.bool), render_acc, gt_image, obj_rots, obj_trans, init_opacity=0.3, target_count=target_count,
                                               missing_uv=missing_uv, core_radius=core_radius)
        targets = obj_model.completion_stats['targets']
    obj_model.completion_stats['complete_depth'] = depth_stats
    return targets
