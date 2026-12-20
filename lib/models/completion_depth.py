"""Per-reference camera-Z completion arrays stored in camera.guidance (CPU)."""

import cv2
import numpy as np
import torch


def numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def project_lidar_depth(guidance, shape):
    """Rasterize native rays once per camera. Keep the nearest positive Z on collisions."""
    uv = numpy(guidance['lidar_uv'])
    z = numpy(guidance['lidar_depth_values'])
    valid = numpy(guidance['lidar_ray_mask']) & np.isfinite(z) & (z > 0)
    u, v = uv[valid].T
    depth = np.full(shape, np.inf, dtype=np.float32)
    np.minimum.at(depth, (v, u), z[valid])
    depth[~np.isfinite(depth)] = 0
    return depth


def _entry(layer, view, cameras, pose, layer_mask):
    camera = cameras[view]
    shape = (camera.image_height, camera.image_width)
    K, w2c = numpy(camera.K).astype(np.float32), numpy(pose(view)).astype(np.float32)
    suffix = '' if layer == 'background' else '_' + layer
    names = dict(depth='complete_depth', normal='complete_normal', valid='complete_depth_valid',
                 kind='complete_depth_kind', support='complete_depth_support', error='complete_depth_error',
                 photo_cost='complete_depth_cost', group='complete_depth_group',
                 last_support='complete_depth_agreeing', last_comparable='complete_depth_compared',
                 last_occluded='complete_depth_occluded')
    state = camera.meta.setdefault('complete_depth', {}).get(layer)
    reset = (state is None or camera.guidance[names['depth'] + suffix].shape != shape
             or not np.allclose(state['K'], K, atol=1e-5, rtol=0)
             or not np.allclose(state['pose'], w2c, atol=1e-5, rtol=0))
    if reset:
        state = dict(groups={}, limited={}, observations={}, K=K, pose=w2c)
        camera.meta['complete_depth'][layer] = state
        arrays = dict(depth=np.zeros(shape, np.float32), normal=np.zeros((3,) + shape, np.float16),
                      valid=np.zeros(shape, bool), kind=np.zeros(shape, np.uint8),
                      support=np.zeros(shape, np.uint8), error=np.full(shape, np.inf, np.float16),
                      photo_cost=np.full(shape, np.nan, np.float16), group=np.zeros(shape, np.int32),
                      last_support=np.zeros(shape, np.uint8), last_comparable=np.zeros(shape, np.uint8),
                      last_occluded=np.zeros(shape, np.uint8))
        # Background and actors share the z-buffer, then apply their own masks.
        if 'lidar_uv' in camera.guidance or 'lidar_depth' in camera.guidance:
            if 'lidar_completion_depth' not in camera.guidance:
                camera.guidance['lidar_completion_depth'] = torch.from_numpy(
                    project_lidar_depth(camera.guidance, shape))
            lidar = numpy(camera.guidance['lidar_completion_depth'])
            measured = numpy(layer_mask(view)).astype(bool) & np.isfinite(lidar) & (lidar > 0)
            arrays['depth'][measured] = lidar[measured]
            arrays['kind'][measured] = 4  # 0 unknown, 1 MVS, 2 mono, 3 ambiguous, 4 LiDAR.
            arrays['valid'][measured] = True
            arrays['error'][measured] = 0
            # Sparse LiDAR measures depth, not normals. Use the existing camera
            # normal guidance for orientation only; its depth priority is separate.
            if 'mono_normal' in camera.guidance:
                normal = numpy(camera.guidance['mono_normal']).reshape((3,) + shape)
                length = np.linalg.norm(normal, axis=0)
                normal_valid = measured & np.isfinite(normal).all(axis=0) & (length > 1e-6)
                arrays['normal'][:, normal_valid] = normal[:, normal_valid] / length[normal_valid]
        for key, value in arrays.items():
            camera.guidance[names[key] + suffix] = torch.from_numpy(value)
    # These are views of the reference's arrays, not an independent depth cache.
    entry = dict(state)
    for key, name in names.items():
        tensor = camera.guidance[name + suffix]
        if tensor.is_cuda or tensor.requires_grad:
            tensor = tensor.detach().cpu()
            camera.guidance[name + suffix] = tensor
        entry[key] = tensor.numpy()
    # A support pose change invalidates its geometry, including optimized actors.
    for group_id, group in list(entry['groups'].items()):
        if any(not np.allclose(saved, numpy(pose(source)), atol=1e-5, rtol=0)
               for source, saved in group['poses'].items()):
            entry['kind'][(entry['group'] == group_id) & (entry['kind'] != 4)] = 0
            entry['kind'][entry['kind'] == 2] = 0
            del entry['groups'][group_id]
    entry['valid'][:] = np.isin(entry['kind'], [1, 2, 4])
    return entry


def _cached_result(entry, mask):
    return dict(depth=entry['depth'].copy(), normal=entry['normal'].copy(), K=entry['K'], pose=entry['pose'],
                valid=np.isin(entry['kind'], [1, 4]) & mask, photo_cost=entry['photo_cost'].copy())


def geometric_evidence(depth, valid, K, pose, sources):
    """Evaluate unique source views; occlusion/unknown/degenerate baselines abstain.

    Geometry thresholds match the existing 2px/1% check. The 1e-3 sine
    excludes almost parallel triangulation rays, as in the Fisher anchor test.
    """
    shape = depth.shape
    support = np.zeros(shape, np.uint16)
    comparable = np.zeros_like(support)
    occluded = np.zeros_like(support)
    error_sum = np.zeros(shape, np.float32)
    y, x = np.nonzero(valid & np.isfinite(depth) & (depth > 0))
    if not len(x):
        return dict(support=support, comparable=comparable, occluded=occluded,
                    error=np.full(shape, np.inf, np.float32), valid=np.zeros(shape, bool))
    uv = np.column_stack((x, y, np.ones(len(x)))).astype(np.float32)
    xyz = (uv @ np.linalg.inv(K).T) * depth[y, x, None]
    for source in sources.values():
        transform = source['pose'] @ np.linalg.inv(pose)
        xyz_src = xyz @ transform[:3, :3].T + transform[:3, 3]
        projected = xyz_src @ source['K'].T
        z = xyz_src[:, 2]
        u = projected[:, 0] / np.maximum(z, 1e-6)
        v = projected[:, 1] / np.maximum(z, 1e-6)
        h, w = source['depth'].shape
        inside = (np.isfinite(u) & np.isfinite(v) & (z > 0)
                  & (u >= 0) & (v >= 0) & (u <= w - 1) & (v <= h - 1))
        map_x = np.full(shape, -1, np.float32)
        map_y = np.full(shape, -1, np.float32)
        map_x[y, x] = np.where(inside, u, -1)
        map_y[y, x] = np.where(inside, v, -1)
        sampled = cv2.remap(source['depth'], map_x, map_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)[y, x]
        # Do not interpolate across unknown/mono/ambiguous depth pixels.
        sampled_valid = cv2.remap(source['valid'].astype(np.float32), map_x, map_y,
                                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[y, x] > .999
        known = inside & sampled_valid & np.isfinite(sampled) & (sampled > 0)
        hidden = known & (z > sampled * 1.01)
        occluded[y, x] += hidden
        source_center = -transform[:3, :3].T @ transform[:3, 3]
        other_ray = xyz - source_center
        sine = np.linalg.norm(np.cross(xyz, other_ray), axis=1) / np.maximum(
            np.linalg.norm(xyz, axis=1) * np.linalg.norm(other_ray, axis=1), 1e-8)
        compare = known & ~hidden & (sine >= 1e-3)
        source_uv = np.column_stack((u, v, np.ones(len(u))))
        back_src = (source_uv @ np.linalg.inv(source['K']).T) * sampled[:, None]
        inverse = np.linalg.inv(transform)
        back = back_src @ inverse[:3, :3].T + inverse[:3, 3]
        back_uv = back @ K.T
        back_uv = back_uv[:, :2] / np.maximum(back[:, 2:3], 1e-6)
        pixel_error = np.linalg.norm(back_uv - uv[:, :2], axis=1)
        relative_error = np.abs(back[:, 2] - depth[y, x]) / depth[y, x]
        score = np.maximum(pixel_error / 2., relative_error / .01)
        agrees = compare & np.isfinite(score) & (score < 1.)
        comparable[y, x] += compare
        support[y, x] += agrees
        error_sum[y, x] += np.where(agrees, score, 0).astype(np.float32)
    error = np.full(shape, np.inf, np.float32)
    np.divide(error_sum, support, out=error, where=support > 0)
    reliable = valid & (support >= 2) & (support * 2 >= comparable)
    return dict(support=support, comparable=comparable, occluded=occluded,
                error=error, valid=reliable)


def merge_depth(entry, candidate, sources, pose):
    """Compare both hypotheses against the same evidence, without accumulating votes."""
    fresh = geometric_evidence(candidate['depth'], candidate['valid'], entry['K'], entry['pose'], sources)
    old_surface = (entry['kind'] == 1) | (entry['kind'] == 3)
    previous = geometric_evidence(entry['depth'], old_surface, entry['K'], entry['pose'], sources)
    close = np.abs(candidate['depth'] - entry['depth']) <= .01 * np.maximum(entry['depth'], 1e-6)
    old_against = previous['comparable'] > previous['support']
    new_against = fresh['comparable'] > fresh['support']
    stronger = ((fresh['support'] > previous['support'])
                & (fresh['error'] <= previous['error']))
    new_wins = fresh['valid'] & old_against & (~previous['valid'] | stronger)
    old_wins = previous['valid'] & new_against & (previous['support'] > fresh['support'])
    conflict = old_surface & fresh['valid'] & ~close
    unresolved = conflict & ~new_wins & ~old_wins
    # Conflicting, supported surfaces are retained as ambiguous, never averaged.
    entry['kind'][unresolved] = 3
    entry['kind'][old_surface & previous['valid'] & ~unresolved] = 1
    take = fresh['valid'] & (entry['kind'] != 4) & (~old_surface | (close & (
        (fresh['support'] > previous['support']) | (fresh['error'] < previous['error']))) | new_wins)
    entry['depth'][take] = candidate['depth'][take]
    entry['normal'][:, take] = candidate['normal'][:, take]
    entry['kind'][take] = 1
    entry['support'][take] = np.minimum(fresh['support'][take], 255)
    entry['error'][take] = fresh['error'][take]
    entry['photo_cost'][take] = candidate['photo_cost'][take]
    # MVS may supply a missing normal at a measured LiDAR pixel, but only when
    # its depth agrees. The LiDAR depth and kind remain untouched.
    normal_length = np.linalg.norm(candidate['normal'], axis=0)
    fill_normal = ((entry['kind'] == 4) & candidate['valid'] & close
                   & (np.linalg.norm(entry['normal'], axis=0) <= 1e-6)
                   & np.isfinite(candidate['normal']).all(axis=0) & (normal_length > 1e-6))
    entry['normal'][:, fill_normal] = candidate['normal'][:, fill_normal] / normal_length[fill_normal]
    if take.any():
        group_id = max(entry['groups'], default=0) + 1
        entry['group'][take] = group_id
        entry['groups'][group_id] = dict(sources=tuple(sorted(sources)),
            poses={s: numpy(pose(s)).astype(np.float32).copy() for s in sources})
    # Metadata is per source set, not a per-pixel list of camera IDs.
    live = set(np.unique(entry['group'][entry['kind'] != 0]).tolist())
    for key in list(entry['groups']):
        if key not in live:
            del entry['groups'][key]
    for name in ['support', 'comparable', 'occluded']:
        entry['last_' + name][:] = np.minimum(fresh[name], 255)
    entry['valid'][:] = np.isin(entry['kind'], [1, 2, 4])
    return fresh


def read_completion_depth(view, cameras, pose, layer_mask, *, layer='background'):
    """Read this camera's completion arrays after validating their saved poses."""
    entry = _entry(layer, view, cameras, pose, layer_mask)
    normal = entry['normal'].astype(np.float32)
    valid = (entry['valid'] & numpy(layer_mask(view)).astype(bool)
             & np.isfinite(entry['depth']) & (entry['depth'] > 0)
             & np.isfinite(normal).all(axis=0) & (np.linalg.norm(normal, axis=0) > 1e-6))
    return entry['depth'], normal, valid


def _target_coverage(entry, request, uv, radius, exact_targets=False):
    valid = entry['valid'] & (np.linalg.norm(entry['normal'], axis=0) > 1e-6) & request
    if exact_targets:
        valid &= (np.isin(entry['kind'], [1, 4]) & np.isfinite(entry['depth'])
                  & (entry['depth'] > 0) & np.isfinite(entry['normal']).all(axis=0))
        return bool(uv is not None and len(uv) and valid[uv[:, 1], uv[:, 0]].all())
    if uv is None:
        return bool(request.any() and valid[request].all())
    h, w = request.shape
    return bool(len(uv) and all(valid[max(0, v-radius):min(h, v+radius+1),
                                       max(0, u-radius):min(w, u+radius+1)].any() for u, v in uv))


def _mono_fallback(entry, camera, request, uv, observation_counts, epoch, anchors_entry=None):
    """Align the reader's inverted DA-v2 proxy to metric inverse depth."""
    if uv is None or observation_counts is None or 'mono_depth' not in camera.guidance:
        return 0
    eligible = np.zeros(request.shape, bool)
    h, w = request.shape
    for (u, v), count in zip(uv, observation_counts):
        key = (int(u), int(v))
        if count < 0 or count >= 2:  # Unknown availability is not a single-view observation.
            entry['limited'].pop(key, None)
            continue
        previous_epoch, seen = entry['limited'].get(key, (-1, 0))
        if previous_epoch != epoch:
            seen += 1
            entry['limited'][key] = (epoch, seen)
        if seen >= 2:
            eligible[max(0, v-2):min(h, v+3), max(0, u-2):min(w, u+3)] = True
    eligible &= request & (entry['kind'] == 0)
    if not eligible.any():
        return 0
    proxy = numpy(camera.guidance['mono_depth']).squeeze().astype(np.float32)
    # The loaders store 255-PNG and may normalize it to [0,1]; affine fitting
    # absorbs this reversal/scale. DA-v2 is affine in inverse depth, not Z.
    anchor = entry if anchors_entry is None else anchors_entry
    # Prefer measured LiDAR anchors; use trusted MVS only if LiDAR is too sparse.
    anchors = (anchor['kind'] == 4) & np.isfinite(proxy) & (anchor['depth'] > 0)
    if anchors.sum() < 32:
        anchors |= (anchor['kind'] == 1) & np.isfinite(proxy) & (anchor['depth'] > 0)
    y, x = np.nonzero(anchors)
    if len(x) < 32:
        return 0
    if len(x) > 8192:
        selected = np.linspace(0, len(x)-1, 8192).astype(np.int64)
        y, x = y[selected], x[selected]
    a, b = proxy[y, x].astype(np.float64), 1. / anchor['depth'][y, x]
    if np.std(a) < 1e-6:
        return 0
    design = np.column_stack((a, np.ones(len(a))))
    keep = np.ones(len(a), bool)
    for _ in range(3):
        fit = np.linalg.lstsq(design[keep], b[keep], rcond=None)[0]
        residual = np.abs(design @ fit - b)
        threshold = max(3 * np.median(residual[keep]), 1e-6)
        keep = residual <= threshold
        if keep.sum() < 32 or np.std(a[keep]) < 1e-6:
            return 0
    if np.median(residual[keep] / b[keep]) > .05:
        return 0
    rho = proxy * fit[0] + fit[1]
    eligible &= np.isfinite(rho) & (rho > 0) & (proxy >= a[keep].min()) & (proxy <= a[keep].max())
    depth = np.zeros_like(proxy)
    np.divide(1., rho, out=depth, where=rho > 0)
    yy, xx = np.indices(depth.shape)
    rays = np.stack((xx, yy, np.ones_like(xx)), axis=-1) @ np.linalg.inv(entry['K']).T
    xyz = rays * depth[..., None]
    normal = np.cross(np.roll(xyz, -1, axis=0) - xyz, np.roll(xyz, -1, axis=1) - xyz)
    length = np.linalg.norm(normal, axis=-1)
    eligible &= np.isfinite(normal).all(axis=-1) & (length > 1e-8)
    eligible[-1, :] = False
    eligible[:, -1] = False
    normal /= np.maximum(length[..., None], 1e-8)
    normal[np.sum(normal * rays, axis=-1) > 0] *= -1
    entry['depth'][eligible] = depth[eligible]
    entry['normal'][:, eligible] = normal.transpose(2, 0, 1)[:, eligible]
    entry['kind'][eligible] = 2  # Never accepted as MVS support in another frame.
    entry['valid'][eligible] = True
    return int(eligible.sum())


def complete_depth(view, source_ids, cameras, request_mask, propagate, layer_mask,
                   pose, *, layer='background', missing_uv=None, core_radius=2,
                   iteration=0, epoch=0, observation_counts=None, exact_targets=False):
    """Reuse trusted targets or run MVS, merge geometry, and return one sampling map.

    Callbacks only supply existing propagation inputs and the camera/object pose;
    this function neither renders nor inserts Gaussian points.
    """
    request = numpy(request_mask).astype(bool)
    uv = None if missing_uv is None else np.asarray(missing_uv, np.int64).reshape(-1, 2)
    entry = _entry(layer, view, cameras, pose, layer_mask)
    stats = dict(reused_depth=False, patchmatch_calls=0, mono_pixels=0,
                 source_views=sorted(set(map(int, source_ids)) - {int(view)}))
    if not _target_coverage(entry, request, uv, core_radius, exact_targets):
        source_ids = sorted(set(int(s) for s in source_ids if s != view))
        raw = {}
        if len(source_ids) >= 2:
            group = [view] + source_ids
            for ref in group:
                stored = _entry(layer, ref, cameras, pose, layer_mask)
                # Source maps can be reused if every eligible source pixel is trusted.
                mask = numpy(layer_mask(ref)).astype(bool)
                if ref != view and mask.any() and (np.isin(stored['kind'], [1, 4]) | ~mask).all():
                    raw[ref] = _cached_result(stored, mask)
                    continue
                depth, photo_cost, normal = propagate(ref, [s for s in group if s != ref])
                stats['patchmatch_calls'] += 1
                if depth is None:
                    continue
                depth = numpy(depth).astype(np.float32)
                normal = numpy(normal).reshape(depth.shape + (3,)).transpose(2, 0, 1).astype(np.float32)
                photo_cost = numpy(photo_cost).astype(np.float32)
                valid = (mask & np.isfinite(depth) & (depth > 0) & (depth != 300)
                         & np.isfinite(normal).all(axis=0) & (np.linalg.norm(normal, axis=0) > 1e-6)
                         & np.isfinite(photo_cost) & (photo_cost < 2))
                raw[ref] = dict(depth=depth, normal=normal, photo_cost=photo_cost,
                                valid=valid, K=stored['K'], pose=stored['pose'])
            # Source evidence at measured pixels always uses LiDAR, even when
            # this round's photometric MVS predicts a different surface.
            for ref in group:
                stored = _entry(layer, ref, cameras, pose, layer_mask)
                measured = stored['kind'] == 4
                if ref not in raw:
                    raw[ref] = _cached_result(stored, numpy(layer_mask(ref)).astype(bool))
                agrees = np.abs(raw[ref]['depth'] - stored['depth']) <= .01 * np.maximum(stored['depth'], 1e-6)
                raw[ref]['normal'][:, measured & ~agrees] = 0
                raw[ref]['depth'][measured] = stored['depth'][measured]
                raw[ref]['valid'][measured] = True
            # Verify source maps in their own pixel coordinates, not using ref masks.
            for ref, candidate in raw.items():
                target = _entry(layer, ref, cameras, pose, layer_mask)
                sources = {s: value for s, value in raw.items() if s != ref}
                prior_sources = set(s for g in target['groups'].values() for s in g['sources'])
                for source in prior_sources - set(sources) - {ref}:
                    previous = _entry(layer, source, cameras, pose, layer_mask)
                    if np.isin(previous['kind'], [1, 4]).any():
                        sources[source] = _cached_result(previous, numpy(layer_mask(source)).astype(bool))
                merge_depth(target, candidate, sources, pose)
        anchor = entry
        if layer != 'background' and 'complete_depth' in cameras[view].guidance:
            background = _entry('background', view, cameras,
                lambda ref: cameras[ref].world_view_transform.T,
                lambda ref: ~numpy(cameras[ref].guidance['sky_mask']).reshape(request.shape).astype(bool)
                    & np.all(numpy(cameras[ref].guidance['dynamic_mask']) == 255, axis=0))
            if np.isin(background['kind'], [1, 4]).sum() > np.isin(entry['kind'], [1, 4]).sum():
                anchor = background
        stats['mono_pixels'] = _mono_fallback(entry, cameras[view], request, uv, observation_counts, epoch, anchor)
    else:
        stats['reused_depth'] = True
    valid = entry['valid'] & request & (np.linalg.norm(entry['normal'], axis=0) > 1e-6)
    if uv is not None:
        for i, (u, v) in enumerate(uv):
            entry['observations'][(int(u), int(v))] = dict(
                iteration=int(iteration), available_views=int(observation_counts[i]) if observation_counts is not None else -1,
                comparable_views=int(entry.get('last_comparable', entry['support'])[v, u]),
                supporting_views=int(entry.get('last_support', entry['support'])[v, u]),
                occluded_views=int(entry['last_occluded'][v, u]) if 'last_occluded' in entry else 0,
                kind=int(entry['kind'][v, u]))
    stats.update(valid_pixels=int(valid.sum()), mvs_pixels=int(((entry['kind'] == 1) & request).sum()),
                 lidar_pixels=int(((entry['kind'] == 4) & request).sum()),
                 ambiguous_pixels=int(((entry['kind'] == 3) & request).sum()))
    return entry['depth'], entry['normal'].astype(np.float32), valid, stats
