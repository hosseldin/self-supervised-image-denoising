"""Patch adaptation and phase-wise inference for the M3 ZS-N2N extension.

The original model and loss remain in selfsup.py. Clean images never enter
these functions; global settings are selected separately on validation data.
"""
import torch
from torch.nn import functional as F


def phase_views(x, stride):
    """Keep RGB channels together while separating spatial pixel phases."""
    h, w = x.shape[-2:]
    padded = F.pad(x, (0, (-w) % stride, 0, (-h) % stride), mode='replicate')
    hp, wp = padded.shape[-2:]
    views = padded.reshape(len(x), 3, hp//stride, stride, wp//stride, stride)
    views = views.permute(0, 3, 5, 1, 2, 4).reshape(-1, 3, hp//stride, wp//stride)
    return views, (len(x), h, w, hp, wp)


def merge_views(views, shape, stride):
    batch, h, w, hp, wp = shape
    x = views.reshape(batch, stride, stride, 3, hp//stride, wp//stride)
    return x.permute(0, 3, 4, 1, 5, 2).reshape(batch, 3, hp, wp)[..., :h, :w]


def augment(x, rotation, flip):
    x = torch.rot90(x, rotation, (-2, -1))
    return x.flip(-1) if flip else x


def undo_augment(x, rotation, flip):
    x = x.flip(-1) if flip else x
    return torch.rot90(x, -rotation, (-2, -1))


def sampled_patch(views, size):
    if not size:
        return views
    i = int(torch.randint(len(views), (1,)))
    h, w = views.shape[-2:]
    if h < size or w < size:
        raise ValueError('Requested patch exceeds phase view')
    y = int(torch.randint(h-size+1, (1,)))
    z = int(torch.randint(w-size+1, (1,)))
    patch = views[i:i+1, :, y:y+size, z:z+size]
    patch = augment(patch, int(torch.randint(4, (1,))), bool(torch.randint(2, (1,))))
    return patch.contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(model, x, stride=1, ensemble=False):
    model.eval()
    total = torch.zeros_like(x)
    transforms = [(k, flip) for flip in (False, True) for k in range(4)] if ensemble else [(0, False)]
    for rotation, flip in transforms:
        transformed = augment(x, rotation, flip)
        views, shape = phase_views(transformed, stride)
        # Process one phase at a time to keep peak memory small on the laptop.
        restored = torch.cat([v-model(v.contiguous(memory_format=torch.channels_last)) for v in views.split(1)])
        restored = merge_views(restored, shape, stride)
        total += undo_augment(restored, rotation, flip)
    return (total/len(transforms)).clamp(0, 1)
