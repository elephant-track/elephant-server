# Copyright (c) 2020, Ko Sugawara
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1.  Redistributions of source code must retain the above copyright notice,
#     this list of conditions and the following disclaimer.
#
# 2.  Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
# ==============================================================================
"""Implementations of PyTorch models."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from elephant.util import get_next_multiple


class Interpolate(nn.Module):
    def __init__(self, size=None, scale_factor=None, mode='nearest',
                 align_corners=None):
        super(Interpolate, self).__init__()
        self.interpolate = F.interpolate
        self.size = size
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        x = self.interpolate(x,
                             size=self.size,
                             scale_factor=self.scale_factor,
                             mode=self.mode,
                             align_corners=self.align_corners)
        return x


CONV_PADDING_MODES = ('zeros', 'reflect', 'replicate')


def set_conv_padding(model, mode='zeros'):
    """Set how every padded convolution of `model` fills in past its input.

    The models are trained with 'zeros'. At the edge of the image that
    padding is a flat black border the model never had to get right (the
    edges of training crops are mostly unlabelled), and it shows up as
    detections along the image border. 'reflect' mirrors the activations
    instead, so a layer sees a continuation of what is inside; 'replicate'
    repeats the edge voxel. The weights are the same in every mode, so the
    mode of a trained model can be changed for prediction.

    'reflect' needs each padded axis to be longer than the padding; where an
    axis is pooled down to a single voxel there is nothing to mirror, and
    that layer replicates the edge instead.
    """
    if mode not in CONV_PADDING_MODES:
        raise ValueError(
            f'conv padding should be one of {CONV_PADDING_MODES}, got {mode!r}')
    for module in model.modules():
        if not (isinstance(module, (nn.Conv2d, nn.Conv3d)) and
                any(0 < p for p in module.padding)):
            continue
        module.padding_mode = mode
        hook = getattr(module, '_reflect_hook', None)
        if mode == 'reflect' and hook is None:
            module._reflect_hook = module.register_forward_pre_hook(
                _reflect_or_replicate)
        elif mode != 'reflect' and hook is not None:
            hook.remove()
            module._reflect_hook = None
    return model


def _reflect_or_replicate(module, args):
    size = args[0].shape[2:]
    module.padding_mode = (
        'reflect' if all(p < s for p, s in zip(module.padding, size))
        else 'replicate'
    )


class GroupNorm(nn.GroupNorm):
    """GroupNorm that keeps a dark patch from being stretched in prediction.

    GroupNorm divides by the standard deviation of each group over the whole
    patch. On a patch that holds nothing but dark background, that deviation
    is a fraction of what the model saw in training (training crops are
    centred on annotated spots), so the background noise is stretched to the
    contrast of a cell, and the stretch is carried through every later
    layer. In prediction this came out as detections all over patches that
    contained only dark background, which went away when the patch was made
    large enough to take in something bright.

    In training, this layer keeps a running average of the per-group
    variance of its input (`running_var`, saved with the model like the
    running statistics of BatchNorm).

    In prediction, with `variance_floor` set to a threshold t > 0, the model
    decides once per patch, at its first GroupNorm, whether the patch holds
    nothing but background: its variance there, summed over the groups, is
    below t times the variance recorded in training. Only for such a patch
    does every GroupNorm divide by max(patch variance, running_var), so the
    noise is no longer stretched; any other patch is normalised exactly as
    before. Flooring every patch at every layer instead lowered the
    centre probability of cells as well, since a patch with cells but more
    background than the training crops was damped at each layer in turn.

    The decision is shared through `floor_state`, a dict the model that
    owns this layer resets at the start of each forward (UNet does). With
    none, or with `variance_floor` 0, or before any statistics have been
    recorded (a model saved before this layer existed loads with none), it
    is nn.GroupNorm.
    """

    def __init__(self, num_groups, num_channels, eps=1e-5, affine=True,
                 momentum=0.1):
        super().__init__(num_groups, num_channels, eps=eps, affine=affine)
        self.momentum = momentum
        # prediction options, not part of the model
        self.variance_floor = 0.0
        self.floor_state = None
        self.register_buffer('running_var', torch.zeros(num_groups))
        self.register_buffer('num_batches_tracked',
                             torch.tensor(0, dtype=torch.long))

    def forward(self, x):
        if self.training:
            with torch.no_grad():
                var = x.detach().float().reshape(
                    x.shape[0], self.num_groups, -1
                ).var(-1, unbiased=False).mean(0)
                if self.num_batches_tracked == 0:
                    self.running_var.copy_(var)
                else:
                    self.running_var.mul_(1 - self.momentum).add_(
                        var, alpha=self.momentum)
                self.num_batches_tracked += 1
            return super().forward(x)
        state = self.floor_state
        if (self.variance_floor <= 0 or state is None
                or self.num_batches_tracked == 0):
            return super().forward(x)
        N, C = x.shape[:2]
        G = self.num_groups
        xg = x.reshape(N, G, -1)
        var = xg.var(-1, unbiased=False, keepdim=True)
        running_var = self.running_var.to(var.dtype).view(1, G, 1)
        if 'is_background' not in state:
            # the first GroupNorm of this forward decides for every layer
            ratio = var.sum((1, 2)) / running_var.sum().clamp_min(self.eps)
            state['ratio'] = ratio.detach()
            state['is_background'] = ratio < self.variance_floor
        is_background = state['is_background']
        if not is_background.any():
            return super().forward(x)
        var = torch.where(is_background.view(N, 1, 1),
                          torch.maximum(var, running_var), var)
        mean = xg.mean(-1, keepdim=True)
        y = ((xg - mean) / torch.sqrt(var + self.eps)).reshape_as(x)
        if self.affine:
            shape = (1, C) + (1,) * (x.dim() - 2)
            y = y * self.weight.view(shape) + self.bias.view(shape)
        return y

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # models saved before the statistics existed: load with none
        for name in ('running_var', 'num_batches_tracked'):
            if prefix + name not in state_dict:
                state_dict[prefix + name] = getattr(self, name).clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def set_variance_floor(model, threshold=0.1):
    """Set the variance floor threshold of every GroupNorm of `model`.

    A patch whose variance at the first GroupNorm is below `threshold` times
    the variance recorded in training is taken for background, and floored
    at every GroupNorm (see GroupNorm); 0 turns it off. Returns whether
    every GroupNorm of the model has statistics to apply it with; a model
    trained before they were recorded has none, and is then left as it was.
    """
    if threshold < 0:
        raise ValueError(f'variance floor should be >= 0, got {threshold}')
    has_stats = True
    for module in model.modules():
        if isinstance(module, GroupNorm):
            module.variance_floor = float(threshold)
            has_stats = has_stats and 0 < int(module.num_batches_tracked)
    return has_stats


class UNet(nn.Module):
    """ UNet 2D/3D implementation
    Arguments:
      in_channels: number of input channels
      out_channels: number of output channels
      final_activation: activation applied to the network output
      keep_axials: specify levels to keep axials (only used for 3D)
      is_pad: True if padding is used
      is_3d: True if 3D
    """

    # _conv_block, _pooler and _upsampler are just helper functions to
    # construct the model.
    # encapsulating them like so also makes it easy to re-use
    # the model implementation with different architecture elements

    # Convolutional block for single layer of the decoder / encoder
    # we apply to 2d/3d convolutions with relu activation
    def _conv_block(self, in_channels, out_channels):
        n_groups = min(32, out_channels)
        return nn.Sequential(
            self.conv(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            GroupNorm(n_groups, out_channels),
            self.conv(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            GroupNorm(n_groups, out_channels),
        )

    def _encoder_block(self, in_channels, out_channels):
        return self._conv_block(in_channels, out_channels)

    def _decoder_block(self, in_channels, out_channels):
        return self._conv_block(in_channels, out_channels)

    # downsampling via MaxPooling 2d/3d
    def _pooler(self, keep_axial=False):
        if self.n_dims == 2:
            return nn.MaxPool2d(kernel_size=(2, 2))
        elif keep_axial:
            return nn.MaxPool3d(kernel_size=(1, 2, 2))
        return nn.MaxPool3d(kernel_size=(2, 2, 2))

    # upsampling via interpolate function
    def _upsampler(self, keep_axial=False):
        if self.n_dims == 2:
            return Interpolate(scale_factor=(2, 2))
        elif keep_axial:
            return Interpolate(scale_factor=(1, 2, 2))
        return Interpolate(scale_factor=(2, 2, 2))

    def __init__(self, in_channels=1, out_channels=1, final_activation=None,
                 is_pad=False, is_3d=True):
        super().__init__()

        # the depth (= number of encoder / decoder levels) is
        # hard-coded to 4
        self.depth = 4

        self.is_3d = is_3d
        self.n_dims = 2 + self.is_3d
        if is_3d:
            self.conv = nn.Conv3d
            self.interpolate_mode = 'trilinear'
        else:
            self.conv = nn.Conv2d
            self.interpolate_mode = 'bilinear'

        # pad edges if specified
        self.is_pad = is_pad

        # the final activation must either be None or a Module
        if final_activation is not None:
            assert isinstance(final_activation,
                              nn.Module), "Activation must be torch module"

        # all lists of conv layers (or other nn.Modules with parameters) must
        # be wraped into a nn.ModuleList

        # modules of the encoder path
        self.encoder = nn.ModuleList([
            self._encoder_block(in_channels, 16),
            self._encoder_block(16, 32),
            self._encoder_block(32, 64),
            self._encoder_block(64, 128)
        ])
        # the base convolution block
        self.base = self._encoder_block(128, 256)
        # modules of the decoder path
        self.decoder = nn.ModuleList([
            self._decoder_block(384, 128),
            self._decoder_block(192, 64),
            self._decoder_block(96, 32),
            self._decoder_block(48, 16)
        ])

        # output conv and activation
        # the output conv is not followed by a non-linearity, because we apply
        # activation afterwards
        self.out_conv = self.conv(16, out_channels, 1)
        self.activation = final_activation

        # initialize parameters with kaiming_normal
        for m in self.modules():
            if isinstance(m, self.conv):
                nn.init.kaiming_normal_(m.weight.data, mode='fan_in')
                if m.bias is not None:
                    m.bias.data.zero_()

    @staticmethod
    def receptive_field_radius(keep_axials=(True,) * 4, is_3d=True):
        """How far, in voxels, an output voxel reaches into the input.

        Returns the radius along each axis ((Z, Y, X) or (Y, X)) over which
        the convolutions, poolings and upsamplings combine input voxels, so
        it is also how far the zero padding at the edge of a patch reaches
        in. GroupNorm is left out: its statistics span the whole patch.

        Level l of the 4 levels works at a voxel scale s_l (s_0 = 1,
        s_{l+1} = f_l * s_l, with a pooling factor f_l of 2, or of 1 along
        Z where keep_axials[l] is True). Each level has two 3-voxel
        convolutions in the encoder and two in the decoder, the base has two
        at s_4, and a pooling and the matching upsampling add up to
        (f_l - 1) * s_l on the far side:

            r = 4 * sum(s_l) + 2 * s_4 + sum((f_l - 1) * s_l)

        This is the worst case over the positions of a voxel relative to the
        pooling grid; measured on the model it is exact (107 in Y and X, 18
        in Z when no level pools Z).
        """
        depth = 4  # as in __init__

        def radius(factors):
            scales = [1]
            for f in factors:
                scales.append(scales[-1] * f)
            return (4 * sum(scales[:depth]) + 2 * scales[depth]
                    + sum((f - 1) * s for f, s in zip(factors, scales)))

        r_xy = radius((2,) * depth)
        if not is_3d:
            return (r_xy, r_xy)
        r_z = radius(tuple(1 if keep else 2 for keep in keep_axials[:depth]))
        return (r_z, r_xy, r_xy)

    def _conform(self, input, base_size):
        self.org_size = input.size()[-self.n_dims:]
        dst_size = [get_next_multiple(s, base) for s, base in
                    zip(self.org_size, base_size)]
        if list(self.org_size) == dst_size:
            return input, False
        return (F.interpolate(input,
                              dst_size,
                              mode=self.interpolate_mode,
                              align_corners=True),
                True)

    def forward(self, input, keep_axials):
        n_batches = input.shape[0]
        if not self.training:
            # one background decision per forward, shared by every
            # GroupNorm (see GroupNorm); a fresh dict on every call, and on
            # every replica under DataParallel
            floor_state = {}
            for module in self.modules():
                if isinstance(module, GroupNorm):
                    module.floor_state = floor_state
        if self.is_3d:
            z_poolings = max([int(len(ka) - ka.sum()) for ka in keep_axials])
            base_size = (2**z_poolings, 16, 16)
        else:
            base_size = (16, 16)
        # resize if required
        x, is_resized = self._conform(input, base_size)
        # pad if specified
        if self.is_pad:
            # the order for pad size is (left, right, top, bottom, front, back)
            pad_size = sum([[x//2, ] * 2 for x in base_size[::-1]], [])
            x = F.pad(x, pad_size, 'replicate')
        # apply encoder path
        encoder_out = []
        for level in range(self.depth):
            x = self.encoder[level](x)
            encoder_out.append(x)
            # the pooling layers; we use 2x2 MaxPooling
            x = torch.cat([
                self._pooler(keep_axials[n, level])(x[n:n+1])
                for n in range(n_batches)
            ])

        # apply base
        x = self.base(x)

        # apply decoder path
        encoder_out = encoder_out[::-1]
        for level in range(self.depth):
            # the upsampling layers
            x = torch.cat([
                self._upsampler(keep_axials[n, -(1 + level)])(x[n:n+1])
                for n in range(n_batches)
            ])
            x = self.decoder[level](torch.cat((encoder_out[level], x), dim=1))

        # apply output conv and activation (if given)
        x = self.out_conv(x)
        if self.activation is not None:
            x = self.activation(x)
        # remove pad if specified
        if self.is_pad:
            slices = (slice(None), slice(None)) + tuple(
                slice(pad_size[-(2+2*i)], x.shape[2+i] - pad_size[-(1+2*i)])
                for i in range(self.n_dims)
            )
            x = x[slices]
        # put back to the original size
        if is_resized:
            x = F.interpolate(x,
                              self.org_size,
                              mode=self.interpolate_mode,
                              align_corners=True)
        return x

    @ classmethod
    def three_class_segmentation(cls, is_eval=False, device=None,
                                 state_dict=None, is_decoder_only=False,
                                 is_pad=False, is_3d=True):
        model = cls(1, 3, final_activation=torch.nn.LogSoftmax(
            dim=1), is_pad=is_pad, is_3d=is_3d)
        if state_dict:
            model.load_state_dict(state_dict)
        if device:
            model.to(device)
        if is_eval:
            model.eval()
        else:
            model.train()
        if is_decoder_only:
            for param in model.encoder.parameters():
                param.requires_grad = False
        return model


class ResUNet(UNet):
    def _res_block(self, in_channels, out_channels,
                   activation=nn.LeakyReLU(0.1)):
        return ResBlock(in_channels, out_channels, activation=activation,
                        is_3d=self.is_3d)

    def _encoder_block(self, in_channels, out_channels):
        return self._res_block(in_channels, out_channels)

    @ classmethod
    def three_class_segmentation(cls, is_eval=False, device=None,
                                 state_dict=None, is_decoder_only=False,
                                 is_pad=False, is_3d=True):
        return super().three_class_segmentation(is_eval,
                                                device,
                                                state_dict,
                                                is_decoder_only,
                                                is_pad,
                                                is_3d)


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1,
                 activation=nn.ReLU(), is_3d=True):
        super().__init__()
        n_groups = min(32, out_channels)
        self.conv = nn.Conv3d if is_3d else nn.Conv2d
        self.res = self.conv(in_channels, out_channels,
                             kernel_size=1, bias=False, stride=stride)
        self.conv1 = self.conv(in_channels, out_channels,
                               kernel_size=3, padding=1, stride=stride)
        self.relu = nn.ReLU()
        self.norm1 = GroupNorm(n_groups, out_channels)
        self.conv2 = self.conv(out_channels, out_channels,
                               kernel_size=3, padding=1)
        self.activation = activation
        self.norm2 = GroupNorm(n_groups, out_channels)

    def forward(self, x):
        return self.norm2(self.activation(
            (self.res(x) + self.conv2(self.norm1(self.relu(self.conv1(x)))))
        ))


class ResBlockFlow(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1,
                 activation=nn.LeakyReLU(0.1), is_3d=True):
        super().__init__()
        self.conv = nn.Conv3d if is_3d else nn.Conv2d
        self.res = self.conv(in_channels, out_channels,
                             kernel_size=1, bias=False, stride=stride)
        self.conv1 = self.conv(in_channels, out_channels,
                               kernel_size=3, padding=1, stride=stride)
        self.relu = nn.LeakyReLU(0.1)
        self.conv2 = self.conv(out_channels, out_channels,
                               kernel_size=3, padding=1)
        self.activation = activation

    def forward(self, x):
        # TODO: check if division by 2 is required
        return self.activation(
            (self.res(x) + self.conv2(self.relu(self.conv1(x)))) / 2
        )


class FlowResNet(UNet):
    def _res_block(self, in_channels, out_channels,
                   activation=nn.LeakyReLU(0.1)):
        return ResBlockFlow(in_channels, out_channels, activation=activation,
                            is_3d=self.is_3d)

    def _conv_block(self, in_channels, out_channels,
                    activation=nn.LeakyReLU(0.1)):
        return nn.Sequential(
            self.conv(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            self.conv(out_channels, out_channels, kernel_size=3, padding=1),
            activation
        )

    def _encoder_block(self, in_channels, out_channels):
        return self._res_block(in_channels, out_channels)

    @ classmethod
    def three_dimensional_flow(cls, is_eval=False, device=None, state_dict=None,
                               is_decoder_only=False, is_pad=False, is_3d=True):
        model = cls(2, 2 + is_3d, final_activation=nn.Tanh(),
                    is_pad=is_pad, is_3d=is_3d)
        if state_dict:
            model.load_state_dict(state_dict)
        if device:
            model.to(device)
        if is_eval:
            model.eval()
        else:
            model.train()
        if is_decoder_only:
            for param in model.encoder.parameters():
                param.requires_grad = False
        return model
