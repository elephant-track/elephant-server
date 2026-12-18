"""Tests for the mirrored margin around the image in detect_spots."""

from pathlib import Path

import numpy as np
import pytest
import skimage.io
import torch

from elephant.common import _pad_for_prediction
from elephant.common import detect_spots
from elephant.models import UNet


def test_pad_for_prediction_mirrors_and_unpads():
    img = np.random.default_rng(0).random((6, 20, 30)).astype('float32')
    padded, unpad = _pad_for_prediction(img, (2, 4, 4))
    assert padded.shape == (10, 28, 38)
    np.testing.assert_array_equal(
        padded, np.pad(img, ((2, 2), (4, 4), (4, 4)), mode='reflect'))
    np.testing.assert_array_equal(padded[unpad], img)


def test_pad_for_prediction_mirrors_past_a_short_axis():
    img = np.random.default_rng(3).random((3, 20, 20)).astype('float32')
    padded, unpad = _pad_for_prediction(img, (8, 32, 4))
    np.testing.assert_array_equal(
        padded, np.pad(img, ((8, 8), (32, 32), (4, 4)), mode='reflect'))
    np.testing.assert_array_equal(padded[unpad], img)


def test_pad_for_prediction_off():
    img = np.zeros((4, 8, 8), dtype='float32')
    for pad_margin in (None, (0, 0, 0)):
        padded, unpad = _pad_for_prediction(img, pad_margin)
        assert padded is img
        assert padded[unpad].shape == img.shape


def test_pad_for_prediction_use_2d_leaves_z_alone():
    img = np.zeros((4, 8, 8), dtype='float32')
    padded, _ = _pad_for_prediction(img, (2, 2, 2), use_2d=True)
    assert padded.shape == (4, 12, 12)


def test_pad_for_prediction_rejects_a_margin_of_the_wrong_length():
    with pytest.raises(ValueError):
        _pad_for_prediction(np.zeros((4, 8, 8)), (2, 2))


def test_pad_for_prediction_writes_into_memmap_dir(tmp_path):
    img = np.random.default_rng(1).random((4, 8, 8)).astype('float32')
    padded, unpad = _pad_for_prediction(img, (1, 2, 2), memmap_dir=tmp_path)
    assert isinstance(padded, np.memmap)
    assert Path(padded.filename).name.startswith('_prediction')
    np.testing.assert_array_equal(padded[unpad], img)


@pytest.fixture
def model_path(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / 'seg.pth'
    torch.save(UNet.three_class_segmentation().state_dict(), path)
    return str(path)


@pytest.fixture
def tiff_input(tmp_path):
    rng = np.random.default_rng(2)
    img = rng.normal(100, 5, (8, 32, 32)).astype('float32')
    zz, yy, xx = np.mgrid[:8, :32, :32]
    img += 400 * np.exp(-((zz - 4) ** 2 + (yy - 16) ** 2 + (xx - 16) ** 2)
                        / (2 * 3 ** 2))
    path = tmp_path / 'img.tif'
    skimage.io.imsave(path, img, check_contrast=False)
    return str(path)


# 'auto': the receptive field of the model, (18, 107, 107) here
@pytest.mark.parametrize('pad_margin, conv_padding', [
    (None, 'zeros'),
    ((4, 16, 16), 'zeros'),
    ('auto', 'zeros'),
    (None, 'reflect'),
    (None, 'replicate'),
])
def test_detect_spots_with_and_without_margin(model_path, tiff_input,
                                              tmp_path, pad_margin,
                                              conv_padding):
    memmap_dir = tmp_path / 'memmap'
    memmap_dir.mkdir()
    spots = detect_spots(
        'cpu', model_path, scales=[1., 1., 1.], tiff_input=tiff_input,
        timepoint=0, p_thresh=0.0, memmap_dir=str(memmap_dir),
        pad_margin=pad_margin, conv_padding=conv_padding,
    )
    # an untrained model: the count means nothing, the positions must lie in
    # the image (not in the mirrored margin)
    for spot in spots:
        x, y, z = spot['pos']
        assert 0 <= z < 8 and 0 <= y < 32 and 0 <= x < 32
    assert not list(memmap_dir.glob('_prediction*'))


def test_prediction_reflects_at_the_edges_by_default():
    from elephant.config import SegmentationEvalConfig
    assert SegmentationEvalConfig({}).conv_padding == 'reflect'
    assert SegmentationEvalConfig(
        {'conv_padding': 'zeros'}).conv_padding == 'zeros'


def test_prediction_floors_the_group_norm_variance_by_default():
    from elephant.config import SegmentationEvalConfig
    assert SegmentationEvalConfig({}).variance_floor == 1.0
    assert SegmentationEvalConfig({'variance_floor': 0}).variance_floor == 0


def test_detect_spots_with_the_variance_floor(model_path, tiff_input,
                                              tmp_path):
    # the fixture model was never trained: no statistics, no floor applied
    spots = detect_spots(
        'cpu', model_path, scales=[1., 1., 1.], tiff_input=tiff_input,
        timepoint=0, p_thresh=0.0, variance_floor=1.0,
    )
    assert isinstance(spots, list)
