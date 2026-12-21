"""Rules shared by both rigid and static observations. All inputs are training data."""

import torch


def reconcile(h, z, verified, votes, seen, direct):
    old = (h > 0) & ~direct
    support = old & (votes >= 2) & (2 * votes >= seen)
    opposed = old & ((seen - votes) >= 2) & (2 * votes < seen)
    conflict = support & verified & ((h - z).abs() > 0.01 * torch.maximum(h, z))
    fresh = verified & ~conflict
    continue_old = old & ~verified & ~opposed
    return fresh, continue_old, conflict, opposed


def back_gain(depth, weights, z):
    return 1 - weights.sum(-1) + (weights * torch.relu(1 - z[..., None] / depth)).sum(-1)
