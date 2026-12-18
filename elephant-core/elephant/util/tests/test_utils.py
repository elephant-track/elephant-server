# Copyright (c) 2021, Ko Sugawara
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
"""Test utility functions."""

import numpy as np
import torch

from elephant.util import fill_zero_background
from elephant.util import get_device
from elephant.util import get_next_multiple
from elephant.util import get_pad_size
from elephant.util import normalize_zero_one


def test_get_next_multiple():
    assert get_next_multiple(120, 16) == 128


def test_get_pad_size():
    pad_size = get_pad_size(21, 16)
    assert pad_size == (5, 6)


def test_normalize_zero_one():
    data = np.array(range(5)).astype(float)
    data = normalize_zero_one(data)
    assert data.min() == 0 and data.max() == 1


def test_get_device():
    assert get_device() in (torch.device("cpu"), torch.device("cuda"))


def _padded_image():
    rng = np.random.default_rng(1)
    data = rng.normal(100, 5, (8, 64, 64)).astype("float32")
    data[:, :, 40:] = 0  # zero padding outside the imaged region
    return data


def test_fill_zero_background_fills_padding_with_background():
    data = _padded_image()
    background = data[:, :, :40].copy()
    fill_zero_background(data)
    assert not (data == 0).any()
    filled = data[:, :, 40:]
    # at the level of the background, not of the black padding ...
    assert background.min() <= filled.min()
    assert filled.max() <= np.quantile(background, 0.25)
    # ... and not flat
    assert 0 < filled.std()
    # the imaged region is untouched
    np.testing.assert_array_equal(data[:, :, :40], background)


def test_fill_zero_background_is_deterministic():
    a = fill_zero_background(_padded_image())
    b = fill_zero_background(_padded_image())
    np.testing.assert_array_equal(a, b)


def test_fill_zero_background_subsamples_large_images():
    data = _padded_image()
    fill_zero_background(data, max_samples=2000)
    assert not (data == 0).any()


def test_fill_zero_background_leaves_other_images_alone():
    no_zero = np.arange(1, 11, dtype="float32")
    np.testing.assert_array_equal(
        fill_zero_background(no_zero.copy()), no_zero)
    all_zero = np.zeros(10, dtype="float32")
    np.testing.assert_array_equal(
        fill_zero_background(all_zero.copy()), all_zero)
    # zero is not the floor of the data, so it need not be padding
    signed = np.array([-2, -1, 0, 1, 2], dtype="float32")
    np.testing.assert_array_equal(
        fill_zero_background(signed.copy()), signed)


def test_fill_zero_background_keeps_a_true_zero_background():
    # objects of one intensity on zero: no background to draw from
    data = np.zeros((64, 64), dtype="float32")
    data[10:20, 10:20] = 1000
    data[40:50, 30:40] = 1000
    np.testing.assert_array_equal(fill_zero_background(data.copy()), data)
