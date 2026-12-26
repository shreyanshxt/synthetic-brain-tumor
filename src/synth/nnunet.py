"""nnU-Net's network and training recipe, as a drop-in replacement for synth.train.fit in the matched tests.

The network, patch (128 x 160 x 112) and batch size (2) are what nnU-Net v2.9.2's planner chose for eight of our UCSF cases
(3d_fullres, six stages, about 31 million weights), with nnU-Net's own loss, deep supervision, optimizer and learning-rate decay
(from the nnunetv2 package). What stays ours is everything the comparison must hold fixed: which cases a model sees,
two phases of equal steps, and the GPU augmentation of synth.augment. So this is nnU-Net's configuration on a short
schedule, not a run of the nnU-Net pipeline; there is no test-time mirroring either.
"""
import numpy as np
import torch
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from dynamic_network_architectures.initialization.weight_init import InitWeights_He
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss

from synth.augment import augment
from synth.train import crop

STAGES = 6


class Net(PlainConvUNet):
    """In eval mode only the full-resolution output is returned, in full precision, so synth.train.evaluate can use it."""

    def __init__(self, channels):
        super().__init__(channels, STAGES, [32, 64, 128, 256, 320, 320], torch.nn.Conv3d, 3, [1] + [2] * (STAGES - 2) + [(2, 2, 1)], 2, 2, 2,
                         conv_bias=True, norm_op=torch.nn.InstanceNorm3d, norm_op_kwargs=dict(eps=1e-5, affine=True),
                         nonlin=torch.nn.LeakyReLU, nonlin_kwargs=dict(inplace=True), deep_supervision=True)
        self.apply(InitWeights_He(1e-2))

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=x.is_cuda):
            out = super().forward(x)
        return out if self.training else out[0].float()


def fit(data, epochs, device, steps, patch, model=None, strong=True):
    """Same arguments as synth.train.fit; epochs is ignored and augmentation is always on."""
    model = model or Net(data[0][0].shape[0]).to(device)
    rng = np.random.default_rng(int(torch.initial_seed()) % 2 ** 32)
    opt = torch.optim.SGD(model.parameters(), 1e-2, weight_decay=3e-5, momentum=0.99, nesterov=True)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    weights = np.array([0.5 ** i for i in range(STAGES - 2)] + [0])  # nnU-Net gives the coarsest output no weight
    loss_fn = DeepSupervisionWrapper(DC_and_CE_loss(dict(batch_dice=False, smooth=1e-5, do_bg=False), {}, weight_ce=1, weight_dice=1,
                                                    dice_class=MemoryEfficientSoftDiceLoss), weights / weights.sum())
    torch.backends.cudnn.benchmark = True  # every patch has the same size
    order = []
    model.train()
    for step in range(steps):
        opt.param_groups[0]["lr"] = 1e-2 * (1 - step / steps) ** 0.9
        batch = []
        for _ in range(2):
            if not order:
                order = list(np.random.permutation(len(data)))
            x, m = crop(*data[order.pop()], patch, rng)
            batch.append(augment(x.to(device), m.to(device), rng))
        x, m = (torch.stack(t) for t in zip(*batch))
        targets = [m[:, :, ::2 ** i, ::2 ** i, ::2 ** i] for i in range(STAGES - 1)]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(x.device.type, enabled=x.is_cuda):
            loss = loss_fn(model(x), targets)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
        scaler.step(opt); scaler.update()
    return model
