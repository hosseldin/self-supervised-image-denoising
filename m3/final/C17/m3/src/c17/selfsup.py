"""Noisy-only training utilities for the team's M2 models.

M3 removes all hidden targets before constructing their replacements. The
U-Net itself is unchanged; this module changes masking and run bookkeeping.
"""
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def configure(seed=681, threads=2):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def grid_mask(x, phases, stride=4):
    y = torch.arange(x.shape[-2], device=x.device)[None, :, None]
    z = torch.arange(x.shape[-1], device=x.device)[None, None, :]
    phases = phases.to(x.device)
    return (((y % stride) == (phases // stride)[:, None, None]) &
            ((z % stride) == (phases % stride)[:, None, None])).unsqueeze(1)


def mask_input(x, mask, radius=5):
    # All RGB channels at every target are excluded together. Excluding only
    # the current centre would allow a neighbouring target to leak into it.
    visible = (~mask).to(x.dtype)
    kernel = torch.ones((x.shape[1], 1, 2*radius+1, 2*radius+1), device=x.device, dtype=x.dtype)
    sums = F.conv2d(x * visible, kernel, padding=radius, groups=x.shape[1])
    counts = F.conv2d(visible, kernel[:1], padding=radius)
    replacement = sums / counts.clamp_min(1)
    return torch.where(mask, replacement, x)


def masked_loss(model, x, phases, stride=4):
    mask = grid_mask(x, phases, stride)
    output = model(mask_input(x, mask))
    return ((output-x).square()*mask).sum()/(mask.sum()*x.shape[1])


@torch.inference_mode()
def denoise_n2v(model, x, stride=4):
    model.eval()
    h, w = x.shape[-2:]
    result = torch.zeros_like(x)
    # Mask first, then pad. Reflecting an unmasked image before masking can
    # duplicate hidden values at the boundary and defeat the blind spot.
    pad = (0, (-w) % 8, 0, (-h) % 8)
    for phase in range(stride*stride):
        mask = grid_mask(x, torch.full((len(x),), phase, device=x.device), stride)
        masked = mask_input(x, mask)
        if pad[1] or pad[3]:
            masked = F.pad(masked, pad, mode='replicate')
        prediction = model(masked)[..., :h, :w]
        result = torch.where(mask, prediction, result)
    return result.clamp(0, 1)


def make_n2n():
    # Same residual CNN and LeakyReLU settings as Malak's M2 notebook.
    return nn.Sequential(nn.Conv2d(3, 48, 3, padding=1),
                         nn.LeakyReLU(0.2, inplace=True),
                         nn.Conv2d(48, 48, 3, padding=1),
                         nn.LeakyReLU(0.2, inplace=True),
                         nn.Conv2d(48, 3, 1))


def downsample_pair(x):
    a = x.new_tensor([[0., .5], [.5, 0.]]).reshape(1, 1, 2, 2).repeat(3, 1, 1, 1)
    b = x.new_tensor([[.5, 0.], [0., .5]]).reshape(1, 1, 2, 2).repeat(3, 1, 1, 1)
    return (F.conv2d(x, a, stride=2, groups=3), F.conv2d(x, b, stride=2, groups=3))


def n2n_loss(model, x, a, b):
    residual_a, residual_b = a-model(a), b-model(b)
    restored_a, restored_b = downsample_pair(x-model(x))
    residual = .5*(F.mse_loss(residual_a, b)+F.mse_loss(residual_b, a))
    consistency = .5*(F.mse_loss(residual_a, restored_a)+F.mse_loss(residual_b, restored_b))
    return residual+consistency
