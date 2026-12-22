"""Prepare a single paired SAR window. All two-channel arrays are VV then VH."""

import json
from pathlib import Path

import numpy as np
import torch

from .csef import direct_csef

STATS = json.loads(Path(__file__).with_name("stats.json").read_text(encoding="utf8"))
GROUPS = np.arange(13) * 8 // 13


def group_changes(changes):
    """Average signed changes at 13 thresholds separately for each polarization."""
    if changes.ndim != 4 or changes.shape[:2] != (2, 13):
        raise ValueError("Expected 2 x 13 x H x W signed CSEF differences")
    bands = np.stack([changes[:, GROUPS == i].mean(1) for i in range(8)], axis=1)
    return bands.reshape(16, *changes.shape[-2:])


def distribution_features(dataset, params, *, kl=None, table=None, device="cpu"):
    """Convert GIG posteriors (date, polarization, parameter, H, W) into KL and CSEF.

    Optionally supply precomputed predictive KL in VV,VH order. Otherwise this
    function calls the predictive intensity KL implementation from D4-GIG.
    For repeated use, construct one pcnet.csef.CSEFTable and pass it as table.
    """
    params = np.asarray(params, dtype=np.float32)
    if params.ndim != 5 or params.shape[:3] != (2, 2, 3):
        raise ValueError("Expected 2 x 2 x 3 x H x W posteriors")
    if not np.isfinite(params).all() or (params[:, :, 1:] <= 0).any():
        raise ValueError("GIG parameters must be finite and gamma, lambda positive")
    h, w = params.shape[-2:]
    grid = np.asarray(STATS[dataset]["grid"], dtype=np.float32)
    if kl is None:
        try:
            from d4gig.predictive_kl import predictive_kl
        except ImportError as e:
            raise ImportError("Provide kl or install the D4-GIG predictive_kl module") from e
        p = torch.as_tensor(params.reshape(2, 2, 3, -1), device=device)
        kl = np.stack([predictive_kl(p[1, i], p[0, i], looks=4,
                                     chunk=2048 if p.is_cuda else 384).cpu().numpy()
                       for i in range(2)]).reshape(2, h, w)
    kl = np.asarray(kl, dtype=np.float32)
    if kl.shape != (2, h, w) or not np.isfinite(kl).all() or (kl < 0).any():
        raise ValueError("Expected finite, nonnegative predictive KL of shape 2 x H x W")
    cumulative = direct_csef if table is None else table.csef
    changes = np.empty((2, 13, h, w), dtype=np.float32)
    for i in range(2):
        pre, post = params[:, i].reshape(2, 3, -1)
        diff = cumulative(post, grid[i]) - cumulative(pre, grid[i])
        changes[i] = diff.reshape(13, h, w)
    return kl, group_changes(changes)


def prepare(dataset, pre_db, post_db, kl, csef, gsw, device="cpu"):
    """Convert unstandardized arrays into the five tensors accepted by PCNet."""
    if dataset not in STATS:
        raise ValueError("Expected urban or siwo")
    profile = STATS[dataset]
    pre, post, kl, csef, gsw = [np.asarray(a, dtype=np.float32)
                                for a in (pre_db, post_db, kl, csef, gsw)]
    if pre.ndim != 3 or pre.shape[0] != 2 or pre.shape != post.shape or kl.shape != pre.shape:
        raise ValueError("Expected 2 x H x W pre_db, post_db and kl")
    if csef.shape != (16, *pre.shape[1:]) or gsw.shape != pre.shape[1:]:
        raise ValueError("Expected 16 x H x W csef and H x W gsw")
    if not all(np.isfinite(x).all() for x in (pre, post, kl, csef)):
        raise ValueError("SAR features require finite values")
    if (kl < 0).any() or (np.abs(csef) > 1.000001).any():
        raise ValueError("Expected nonnegative KL and signed CSEF differences in [-1,1]")

    def standardize(k, values):
        center = np.asarray(profile[k]["mean"], np.float32)[:, None, None]
        scale = np.asarray(profile[k]["sd"], np.float32)[:, None, None]
        return (values - center) / scale

    scale = np.repeat(np.asarray(profile["scale"], np.float32), 8)[:, None, None]
    fields = (standardize("y", post), standardize("dy", post - pre),
              standardize("kl", np.log1p(kl)), np.clip(csef / scale, -8, 8), gsw[None])
    return tuple(torch.from_numpy(x.copy()).unsqueeze(0).to(device) for x in fields)
