"""Independent ZS-N2N models evaluated together, with no shared weights.

Grouped convolutions only combine the work into fewer GPU launches. Each crop
keeps its own parameters, noisy loss and Adam moments. Global settings stay
fixed at the SIDD-selected recipe; no DND reference images are available.
"""
import torch
from torch import nn
from c17.selfsup import make_n2n, downsample_pair
from c17.n2n_extended import phase_views, merge_views, augment, undo_augment


class IndependentModels(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.count = count
        # Match the CPU initialization and RNG position of one original model.
        base = make_n2n()
        with torch.random.fork_rng(devices=[]):
            self.layers = nn.Sequential(
                nn.Conv2d(3*count, 48*count, 3, padding=1, groups=count),
                nn.LeakyReLU(.2, inplace=True),
                nn.Conv2d(48*count, 48*count, 3, padding=1, groups=count),
                nn.LeakyReLU(.2, inplace=True),
                nn.Conv2d(48*count, 3*count, 1, groups=count))
        with torch.no_grad():
            for i in (0, 2, 4):
                self.layers[i].weight.copy_(base[i].weight.repeat(count,1,1,1))
                self.layers[i].bias.copy_(base[i].bias.repeat(count))

    def forward(self, x):
        if x.shape[:2] != (self.count, 3):
            raise ValueError('One RGB crop is required for each independent model')
        h, w = x.shape[-2:]
        result = self.layers(x.reshape(1, 3*self.count, h, w).contiguous(memory_format=torch.channels_last))
        return result.reshape(self.count, 3, h, w)

    def single_state(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        result = {}
        for i in (0, 2, 4):
            layer = self.layers[i]
            width = layer.out_channels//self.count
            result[f'{i}.weight'] = layer.weight[index*width:(index+1)*width].detach().cpu().clone()
            result[f'{i}.bias'] = layer.bias[index*width:(index+1)*width].detach().cpu().clone()
        return result


def sample_patches(views, size):
    # Every original run resets seed 681. With equal image dimensions, its
    # phase, spatial position and D4 transform are therefore identical.
    count, phases, _, h, w = views.shape
    i = int(torch.randint(phases, (1,)))
    y = int(torch.randint(h-size+1, (1,)))
    z = int(torch.randint(w-size+1, (1,)))
    patch = views[:, i, :, y:y+size, z:z+size]
    patch = augment(patch, int(torch.randint(4, (1,))), bool(torch.randint(2, (1,))))
    return patch.contiguous()


def independent_loss(model, x):
    a, b = downsample_pair(x)
    residual_a, residual_b = a-model(a), b-model(b)
    restored_a, restored_b = downsample_pair(x-model(x))
    # Sum the per-crop means: averaging across crops would incorrectly scale
    # each model's gradients and change Adam's epsilon-relative behavior.
    def mse(u, v):
        return (u-v).square().flatten(1).mean(1)
    per_crop = .5*(mse(residual_a,b)+mse(residual_b,a))
    per_crop = per_crop+.5*(mse(residual_a,restored_a)+mse(residual_b,restored_b))
    return per_crop.sum(), per_crop.detach()


@torch.inference_mode()
def predict_independent(model, x, stride=4, ensemble=True):
    model.eval()
    total = torch.zeros_like(x)
    transforms = [(k,flip) for flip in (False,True) for k in range(4)] if ensemble else [(0,False)]
    for rotation, flip in transforms:
        transformed = augment(x, rotation, flip)
        views, shape = phase_views(transformed, stride)
        views = views.reshape(model.count, stride*stride, 3, *views.shape[-2:])
        restored = torch.stack([views[:,j]-model(views[:,j]) for j in range(stride*stride)], dim=1)
        restored = merge_views(restored.flatten(0,1), shape, stride)
        total += undo_augment(restored, rotation, flip)
    return (total/len(transforms)).clamp(0,1)
