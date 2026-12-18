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
"""Exposing utility functions."""

from collections import OrderedDict
import os
import sys

import numpy as np
import torch

RUN_ON_FLASK = "RUN_ON_FLASK" in os.environ


def to_fancy_index(*data):
    """Build fancy index with broadcast.

    Parameters
    ----------
    *data : int, ndarray
        Indices to be used for building fancy index.

    Example
    -------
    >>> to_fancy_index(0, np.array([1, 1]), np.array([2, 2]), 3)
    (array([0, 0]), array([1, 1]), array([2, 2]), array([3, 3]))

    """
    return tuple(np.array(tuple(np.broadcast(*data))).T)


def get_next_multiple(value, base):
    """Calculate the next multiple of a number.

    Args:
        value (int): a number to be evaluated.
        base (int): a base number for this calculation.
    """
    return ((value - 1) // base + 1) * base


def get_pad_size(size, base):
    assert float(size).is_integer(), 'size should be integer value'
    pad_total = get_next_multiple(size, base) - size
    return pad_total // 2, pad_total - (pad_total // 2)


def normalize_zero_one(data):
    data -= data.min()
    data_max = data.max()
    if 0 < data_max:
        data /= data_max
    return data


def reflect_pad(data, margins, out=None):
    """Pad `data` by mirroring it at its edges, like np.pad(mode='reflect').

    Unlike np.pad, the result can be written into a preallocated array (for
    example a np.memmap), so a large volume need not be held twice in memory.
    A margin longer than the axis is filled by mirroring repeatedly, as
    np.pad does.

    Parameters
    ----------
    data : ndarray
        Array to pad.
    margins : sequence of int
        Margin added on both sides of each axis.
    out : ndarray, optional
        Array of the padded shape to write into. Allocated if not given.

    Returns
    -------
    out : ndarray
        The padded array.
    """
    margins = tuple(int(m) for m in margins)
    if len(margins) != data.ndim:
        raise ValueError(f'{len(margins)} margins for {data.ndim} axes')
    if any(m < 0 for m in margins):
        raise ValueError(f'negative margin in {margins}')
    shape = tuple(n + 2 * m for m, n in zip(margins, data.shape))
    if out is None:
        out = np.empty(shape, dtype=data.dtype)
    elif out.shape != shape:
        raise ValueError(f'out has shape {out.shape}, expected {shape}')
    center = tuple(slice(m, m + n) for m, n in zip(margins, data.shape))
    out[center] = data
    # Pad one axis at a time. Along the axes padded already, whole lines are
    # mirrored (so the corners get filled); along the others, only the data.
    for axis, (m, n) in enumerate(zip(margins, data.shape)):
        if m == 0:
            continue

        def at(s):
            return tuple(
                s if a == axis else (slice(None) if a < axis else center[a])
                for a in range(data.ndim)
            )
        if n == 1:
            out[at(slice(None))] = out[at(slice(m, m + 1))]
            continue
        # [lo, hi) is filled so far; mirror it at both ends, excluding the
        # end voxel: out[lo - k] = out[lo + k], out[hi - 1 + k] = out[hi - 1 - k]
        lo, hi, size = m, m + n, n + 2 * m
        while 0 < lo or hi < size:
            k_lo = min(lo, hi - lo - 1)
            k_hi = min(size - hi, hi - lo - 1)
            if k_lo:
                out[at(slice(lo - k_lo, lo))] = out[at(slice(lo + k_lo, lo, -1))]
            if k_hi:
                stop = hi - 2 - k_hi
                out[at(slice(hi, hi + k_hi))] = out[
                    at(slice(hi - 2, stop if 0 <= stop else None, -1))
                ]
            lo, hi = lo - k_lo, hi + k_hi
    return out


def fill_zero_background(data, quantile=0.25, max_samples=1_000_000, seed=0):
    """Replace zero-valued voxels with background noise, in place.

    Fused or registered stacks are often padded with exact zeros outside the
    imaged region. That padding is unlike anything the model sees in
    training: it is never labelled, training crops are centred on annotated
    spots, and it has no variance at all. On a mostly padded patch the
    GroupNorm layers, whose statistics are taken over the whole patch, then
    divide by a near-zero standard deviation and turn tiny differences (the
    edge of the data, zero padding of the convolutions) into activations of
    order one, which come out as spurious detections in the black region and
    along its border.

    The zeros are replaced with values drawn from the darkest `quantile` of
    the non-zero voxels, so the padding looks like empty background with
    noise instead of a flat black area with a sharp edge. The draw uses a
    fixed seed, so the same image gives the same result every time.

    Nothing is changed when there are no zeros, when every voxel is zero,
    when the image holds negative values (a zero is then not the floor of
    the data and need not be padding), or when the darkest `quantile` of the
    non-zero voxels is not below their median (no noisy background to draw
    from, as in a noise-free image of objects on a true zero background).

    Parameters
    ----------
    data : ndarray
        Raw (not normalised) float image. Modified in place.
    quantile : float
        Fraction of the darkest non-zero voxels to draw the fill values from.
    max_samples : int
        At most this many voxels are read to estimate the background.
    seed : int
        Seed of the random draw.
    """
    mask = data == 0
    n_fill = int(np.count_nonzero(mask))
    if n_fill == 0 or n_fill == data.size:
        return data
    if data.min() < 0:
        return data
    rng = np.random.default_rng(seed)
    flat = data.reshape(-1)
    if max_samples < flat.size:
        flat = flat[rng.integers(0, flat.size, max_samples)]
    values = flat[flat != 0]
    if values.size < 1000:
        # almost everything is zero: the subsample holds too few data voxels
        values = data[~mask]
    level = np.quantile(values, quantile)
    if np.median(values) <= level:
        # The non-zero voxels have no dark tail to call background, e.g. a
        # noise-free image of objects on a true zero background. Filling would
        # paint the background at object intensity.
        return data
    data[mask] = rng.choice(values[values <= level], n_fill)
    return data


def get_device():
    """check if we have a gpu"""
    if torch.cuda.is_available():
        print("GPU is available")
        device = torch.device("cuda")
    else:
        print("GPU is not available")
        device = torch.device("cpu")
    return device


class LRUCacheDict:

    def __init__(self, maxbytes=1024*1024):
        """ Construct a LRUCacheDict with the cache size.

        Args:
            maxbytes (int): size of the memory capacity for cache in byte.
        """
        self.cache = OrderedDict()
        self.maxbytes = maxbytes

    def clear(self):
        self.cache = OrderedDict()

    def get(self, key, default=None):
        if key not in self.cache:
            if default is None:
                return None
            self.cache[key] = default
        self.cache.move_to_end(key)
        item = self.cache[key]
        while self.maxbytes < self.size():
            self.cache.popitem(0)
        return item

    def size(self):
        return sum(sys.getsizeof(v) for v in self.cache.values())
