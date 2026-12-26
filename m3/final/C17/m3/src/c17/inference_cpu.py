"""Equivalent CPU inference kernels for the large DND export.

Training and the timed SIDD experiments use selfsup.py unchanged. This path
folds evaluation BatchNorm into its convolution, uses channels-last storage,
and computes the same local sums with separable box averages. Floating-point
roundoff can differ; export records a comparison with the reference path.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import fuse_conv_bn_eval
from .models import DoubleConv
from .selfsup import grid_mask


def prepare(model):
    model = copy.deepcopy(model).eval()
    for block in model.modules():
        if isinstance(block, DoubleConv):
            for index in (0, 3):
                block.conv[index] = fuse_conv_bn_eval(block.conv[index], block.conv[index+1])
                block.conv[index+1] = nn.Identity()
    return model.to(memory_format=torch.channels_last)


def mask_input_pool(x, mask, radius=5):
    visible = (~mask).to(x.dtype)
    size = 2*radius+1

    # Horizontal then vertical averaging is the same box filter, with less work.
    # Include zero padding in both passes so boundary normalization is unchanged.
    def box_average(value):
        horizontal = F.avg_pool2d(value, (1, size), 1, (0, radius), count_include_pad=True)
        return F.avg_pool2d(horizontal, (size, 1), 1, (radius, 0), count_include_pad=True)

    sums = box_average(x*visible)
    counts = box_average(visible)
    return torch.where(mask, sums/counts.clamp_min(1/(size*size)), x)


@torch.inference_mode()
def denoise(model, x, stride=4):
    x = x.contiguous(memory_format=torch.channels_last)
    height, width = x.shape[-2:]
    output = torch.zeros_like(x)
    pad = (0, (-width)%8, 0, (-height)%8)
    for phase in range(stride*stride):
        mask = grid_mask(x, torch.full((len(x),), phase, device=x.device), stride)
        masked = mask_input_pool(x, mask)
        if pad[1] or pad[3]:
            masked = F.pad(masked, pad, mode='replicate')
        prediction = model(masked)[..., :height, :width]
        output = torch.where(mask, prediction, output)
    return output.clamp(0, 1)
