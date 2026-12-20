"""Local inverse-depth information for background completion view selection.

This is a diagonal depth/photometric approximation, not FisherRF's Gaussian
parameter Hessian. Camera features are CPU cached; precision lives only within
one call. Images and poses must use the same training camera coordinates.
"""

import time

import cv2
import numpy as np

from lib.datasets.vggt_prediction_io import get_vggt_pixel_source_views


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _camera_features(camera, cache):
    if camera.id not in cache:
        gray = _numpy(camera.original_image).mean(axis=0).astype(np.float32)
        static = ~_numpy(camera.guidance["sky_mask"])[0].astype(bool) & np.all(_numpy(camera.guidance["dynamic_mask"]) == 255, axis=0)
        cache[camera.id] = {
            "gray": gray,
            "gx": cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8),
            "gy": cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8),
            "static": static,
            "K": _numpy(camera.K).astype(np.float64),
            "w2c": _numpy(camera.world_view_transform).T.astype(np.float64),
            "prior_uv": {},
        }
    return cache[camera.id]


def _prior_pixels(camera, ids, features):
    """Median static pixel of each requested pseudo-voxel; no VGGT XYZ is used."""
    table = features["prior_uv"]
    wanted = np.asarray([int(i) for i in np.unique(ids) if i >= 0 and int(i) not in table])
    if len(wanted):
        image_ids = _numpy(camera.guidance["vggt_voxel_id"])
        y, x = np.nonzero(np.isin(image_ids, wanted) & features["static"])
        order = np.argsort(image_ids[y, x])
        seen, starts, counts = np.unique(image_ids[y, x][order], return_index=True, return_counts=True)
        table.update({int(i): (np.nan, np.nan) for i in wanted})
        for i, start, count in zip(seen, starts, counts):
            indices = order[start : start + count]
            table[int(i)] = (float(np.median(x[indices])), float(np.median(y[indices])))
    return np.asarray([table.get(int(i), (np.nan, np.nan)) for i in ids])


def _project(rays, rho, rotation, translation, K):
    """Project rays/rho; return pixels and derivative with respect to rho."""
    xyz = rays @ rotation.T + rho[:, None] * translation
    homogeneous = xyz @ K.T
    # Z is tested by the caller. Avoid divisions by zero before masking.
    denominator = np.where(np.abs(homogeneous[:, 2]) > 1e-12, homogeneous[:, 2], 1e-12)
    uv = homogeneous[:, :2] / denominator[:, None]
    kt = K @ translation
    derivative = (kt[:2] * denominator[:, None] - homogeneous[:, :2] * kt[2]) / denominator[:, None] ** 2
    return uv, derivative, xyz[:, 2] > 1e-8


def _greedy_information(information, precision, count, require_pair=False):
    """Add each observation once; optionally score only MVS-recoverable targets.

    PatchMatch needs two supporting sources. With require_pair, initialize from
    a shared-target source pair, then maximize the gain on targets supported by
    at least two selected sources. The precision update is still lambda += F.
    """
    precision = precision.copy()
    initial = precision.copy()
    remaining = np.ones(len(information), dtype=bool)
    chosen, gains = [], []
    supports = np.zeros(len(precision), dtype=np.int32)
    if require_pair:
        best_pair, best_gain = None, 0.0
        for a in range(len(information) - 1):
            shared = (information[a] > 0) & (information[a + 1 :] > 0)
            gain = 0.5 * np.where(shared, np.log1p((information[a] + information[a + 1 :]) / initial), 0).sum(axis=1)
            b = int(np.argmax(gain))
            if gain[b] > best_gain:
                best_pair, best_gain = (a, a + 1 + b), float(gain[b])
        if count < 2 or best_pair is None:
            return chosen, gains, precision
        chosen.extend(best_pair)
        gains.extend([0.0, best_gain])
        for source in best_pair:
            precision += information[source]
            supports += information[source] > 0
            remaining[source] = False
    for _ in range(min(count, len(information)) - len(chosen)):
        if require_pair:
            current_gain = 0.5 * np.where(supports >= 2, np.log(precision / initial), 0).sum()
            gain = 0.5 * np.where(supports[None] + (information > 0) >= 2, np.log((precision[None] + information) / initial), 0).sum(axis=1) - current_gain
        else:
            gain = 0.5 * np.log1p(information / precision[None]).sum(axis=1)
        gain[~remaining] = -np.inf
        best = int(np.argmax(gain))
        if not np.isfinite(gain[best]) or gain[best] <= 1e-10:
            break
        chosen.append(best)
        gains.append(float(gain[best]))
        precision += information[best]
        supports += information[best] > 0
        remaining[best] = False
    return chosen, gains, precision


def sample_viewset_from_fisher(current_view, missing_uv, cameras, render_cache, trellis, voxel_info, feature_cache, N=4, noise_std=0.05, point_obs_ratio=0.5):
    """Return reference + sources and diagnostics, without rendering or training.

    Keep metric voxel depth, supplement sparse visibility from VGGT. Without depth, triangulate
    corresponding prior pixels using the actual camera poses. Never initialize
    geometry from low-acc rendered depth or arbitrary-scale VGGT coordinates.
    """
    started = time.perf_counter()
    uv = np.asarray(missing_uv, dtype=np.int64).reshape(-1, 2)
    ref = cameras[current_view]
    rf = _camera_features(ref, feature_cache)
    Kinv = np.linalg.inv(rf["K"])
    rays = np.column_stack((uv, np.ones(len(uv)))) @ Kinv.T
    depth_map, sources, visible, _ = ref.guidance["bkgd_voxel"]
    depth = np.asarray(depth_map[uv[:, 1], uv[:, 0]], dtype=np.float64)
    voxel = np.isfinite(depth) & (depth > 0)
    sigma_relative = np.full(len(uv), 0.5)
    sigma_relative[voxel] = np.clip(trellis.voxel_size / depth[voxel], 0.1, 0.5)
    depth[~voxel] = 0
    visibility = trellis.get_visibility()
    visible_ids = np.flatnonzero(visible)
    candidates = sorted(int(v) for v in render_cache if v != current_view)
    # render_cache contains training cameras only, never held-out test images.
    covisible = np.zeros((len(candidates), len(uv)), dtype=bool)
    if voxel.any():
        local_ids = sources[uv[voxel, 1], uv[voxel, 0]]
        valid_ids = (local_ids >= 0) & (local_ids < len(visible_ids))
        covisible[:, np.flatnonzero(voxel)[valid_ids]] = visibility[visible_ids[local_ids[valid_ids]]][:, candidates].T
    # Only augment targets without a pair. Keep any original source and metric Z.
    sparse = covisible.sum(axis=0) < 2
    added = np.zeros_like(covisible)
    for i in np.flatnonzero(sparse):
        views = get_vggt_pixel_source_views(ref, voxel_info, int(uv[i, 0]), int(uv[i, 1]))
        added[:, i] = np.isin(candidates, views) & ~covisible[:, i]
    covisible |= added
    # Retain the existing selectors' minimum co-visibility coverage criterion.
    coverage = covisible.sum(axis=1)
    keep = (coverage > 0) & (coverage >= coverage.max(initial=0) * point_obs_ratio)
    # A common surface can otherwise suppress every source of a small hole.
    recovered = voxel & sparse & (covisible.sum(axis=0) >= 2)
    keep |= covisible[:, recovered].any(axis=1)
    candidates = np.asarray(candidates, dtype=np.int64)[keep]
    covisible = covisible[keep]
    added = added[keep]

    # Recover prior depth in metric camera-Z by two-ray triangulation. Reject
    # parallel rays, negative depths and correspondences with >3 pixel error.
    prior_depths = np.full((len(candidates), len(uv)), np.nan)
    ref_c2w = np.linalg.inv(rf["w2c"])
    for j, source in enumerate(candidates):
        ids = np.flatnonzero(covisible[j] & ~voxel)
        if not len(ids):
            continue
        sf = _camera_features(cameras[source], feature_cache)
        ref_ids = _numpy(ref.guidance["vggt_voxel_id"])[uv[ids, 1], uv[ids, 0]]
        source_uv = _prior_pixels(cameras[source], ref_ids, sf)
        pose = sf["w2c"] @ ref_c2w
        a = rays[ids] @ pose[:3, :3].T
        b = np.column_stack((source_uv, np.ones(len(ids)))) @ np.linalg.inv(sf["K"]).T
        aa, bb, ab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
        determinant = aa * bb - ab**2
        denom = np.maximum(determinant, 1e-12)
        at, bt = a @ pose[:3, 3], b @ pose[:3, 3]
        z = (-bb * at + ab * bt) / denom
        zs = (-ab * at + aa * bt) / denom
        projected = (a * z[:, None] + pose[:3, 3]) @ sf["K"].T
        projected_uv = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-12)
        valid = np.isfinite(z) & np.isfinite(source_uv).all(1) & (z > 0.1) & (zs > 0.1) & (determinant > 1e-6 * aa * bb) & (np.linalg.norm(projected_uv - source_uv, axis=1) < 3)
        prior_depths[j, ids[valid]] = z[valid]
    for i in np.flatnonzero(~voxel):
        z = prior_depths[:, i]
        z = z[np.isfinite(z)]
        if len(z):
            rho = 1 / z
            center = np.median(rho)
            depth[i] = 1 / center
            sigma_relative[i] = np.clip(1.4826 * np.median(np.abs(rho - center)) / center, 0.15, 0.5)

    anchored = np.isfinite(depth) & (depth > 0)
    rho0 = np.zeros(len(uv))
    rho0[anchored] = 1 / depth[anchored]
    # eta=rho/rho0, so lambda and F share dimensionless inverse-depth units.
    initial_precision = 1 / np.maximum(sigma_relative**2, 1e-6)
    information = np.zeros((len(candidates), len(uv)), dtype=np.float64)
    offsets = np.asarray([(x, y) for y in (-2, 0, 2) for x in (-2, 0, 2)], dtype=np.float64)
    patch_uv = uv[:, None, :] + offsets[None]
    patch_rays = np.concatenate((patch_uv, np.ones((*patch_uv.shape[:2], 1))), axis=2) @ Kinv.T

    def sample(image, pixels):
        return cv2.remap(image, pixels[..., 0].astype(np.float32), pixels[..., 1].astype(np.float32), interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    reference_patch = sample(rf["gray"], patch_uv)
    reference_centered = reference_patch - reference_patch.mean(axis=1, keepdims=True)
    ref_valid = (
        (patch_uv[..., 0] >= 1)
        & (patch_uv[..., 0] < rf["gray"].shape[1] - 2)
        & (patch_uv[..., 1] >= 1)
        & (patch_uv[..., 1] < rf["gray"].shape[0] - 2)
        & (sample(rf["static"].astype(np.float32), patch_uv) > 0.99)
    ).all(1)
    for j, source in enumerate(candidates):
        sf = _camera_features(cameras[source], feature_cache)
        pose = sf["w2c"] @ ref_c2w
        # Average over three coarse inverse-depth hypotheses, rather than
        # treating the voxel/prior depth as an exact surface measurement.
        for offset, weight in ((-1, 0.25), (0, 0.5), (1, 0.25)):
            rho = rho0 * (1 + offset * sigma_relative)
            q, derivative, front = _project(patch_rays.reshape(-1, 3), np.repeat(rho, len(offsets)), pose[:3, :3], pose[:3, 3], sf["K"])
            q = q.reshape(-1, len(offsets), 2)
            derivative = derivative.reshape(q.shape) * rho0[:, None, None]
            valid = (
                (q[..., 0] >= 1)
                & (q[..., 0] < sf["gray"].shape[1] - 2)
                & (q[..., 1] >= 1)
                & (q[..., 1] < sf["gray"].shape[0] - 2)
                & front.reshape(-1, len(offsets))
                & (sample(sf["static"].astype(np.float32), q) > 0.99)
            ).all(1)
            valid &= covisible[j] & anchored & ref_valid & (rho > 0)
            source_patch = sample(sf["gray"], q)
            source_centered = source_patch - source_patch.mean(axis=1, keepdims=True)
            residual = source_centered - reference_centered
            correlation = (source_centered * reference_centered).sum(1) / np.sqrt(np.maximum((source_centered**2).sum(1) * (reference_centered**2).sum(1), 1e-12))
            # A large image gradient at an unrelated edge is not a reliable
            # observation. Match the patch appearance before counting its F.
            valid &= correlation > 0.5
            jacobian = sample(sf["gx"], q) * derivative[..., 0] + sample(sf["gy"], q) * derivative[..., 1]
            # Marginalize a constant brightness offset in each patch.
            jacobian -= jacobian.mean(axis=1, keepdims=True)
            fisher = np.clip(correlation, 0, 1) ** 2 * (jacobian**2).sum(1) / (noise_std**2 + (residual**2).mean(1))
            information[j] += weight * np.where(valid & np.isfinite(fisher), fisher, 0)
    selected, gains, final_precision = _greedy_information(information, initial_precision, N, require_pair=True)
    views = [int(current_view)] + candidates[selected].astype(int).tolist()
    selected_support = information[selected] > 0
    supported_pair = selected_support.sum(axis=0) >= 2
    uses_prior = (selected_support & added[selected]).any(axis=0)
    stats = {
        "method": "fisher",
        "targets": len(uv),
        "anchored_targets": int(anchored.sum()),
        "voxel_targets": int(voxel.sum()),
        "voxel_without_pair": int((voxel & sparse).sum()),
        "voxel_pair_candidates_from_prior": int(recovered.sum()),
        "voxel_pair_selected_with_prior": int((voxel & supported_pair & uses_prior).sum()),
        "prior_sources_used": candidates[selected][(selected_support & added[selected]).any(axis=1)].astype(int).tolist(),
        "candidates": len(candidates),
        "sources": views[1:],
        "targets_with_sources": int(covisible.any(axis=0).sum()),
        "informative_targets": int((information > 0).any(axis=0).sum()),
        "targets_with_two_selected_sources": int(supported_pair.sum()),
        "recoverable_marginal_gains": gains,
        "lambda_initial": initial_precision.tolist(),
        "lambda_final": final_precision.tolist(),
        "depth": depth.tolist(),
        "uv": uv.tolist(),
        "seconds": time.perf_counter() - started,
    }
    return views, stats
