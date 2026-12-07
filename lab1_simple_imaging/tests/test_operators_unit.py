"""Unit tests for the pure functions behind the Lab 1 operators (slide 16: normal + edge inputs, dtype/shape)."""
import numpy as np
import pytest
from clip_operator import clip_and_rescale
from median_operator import median_per_channel
from stage_writer_operator import to_uint8


def test_clip_output_range_and_shape():
    rng = np.random.default_rng(0)
    x = rng.random((32, 24, 3)) * 0.35
    y = clip_and_rescale(x, 1.0, 99.5)
    assert y.shape == x.shape and y.dtype == np.float64
    assert y.min() == pytest.approx(0.0) and y.max() == pytest.approx(1.0)


def test_clip_ignores_outliers():
    x = np.zeros((100, 100))
    x[:50] = 0.2
    x[0, 0] = 1000.0  # one hot pixel must not compress everything else to ~0
    y = clip_and_rescale(x, 0.0, 99.0)
    assert y[60, 60] == pytest.approx(0.0) and y[10, 10] == pytest.approx(1.0)


def test_clip_constant_image_returns_zeros():
    y = clip_and_rescale(np.full((8, 8), 0.7))
    assert np.all(y == 0)


@pytest.mark.parametrize("lo,hi", [(50, 50), (-1, 99), (10, 101), (60, 40)])
def test_clip_rejects_bad_window(lo, hi):
    with pytest.raises(ValueError):
        clip_and_rescale(np.ones((4, 4)), lo, hi)


def test_median_keeps_channels_independent():
    x = np.zeros((20, 20, 3))
    x[..., 0] = 1.0  # only the red channel is bright
    y = median_per_channel(x, radius=1)
    assert y.shape == x.shape
    assert np.allclose(y[..., 0], 1.0) and np.allclose(y[..., 1:], 0.0)


def test_median_removes_salt_noise():
    x = np.zeros((21, 21))
    x[10, 10] = 1.0
    assert median_per_channel(x, radius=2).max() == 0.0


def test_median_rejects_bad_input():
    with pytest.raises(ValueError):
        median_per_channel(np.zeros((4, 4, 3)), radius=0)
    with pytest.raises(ValueError):
        median_per_channel(np.zeros((2, 4, 4, 3)), radius=1)


def test_to_uint8():
    assert to_uint8(np.array([[0.0, 0.5, 1.0]])).tolist() == [[0, 128, 255]]
    u = np.array([[3, 200]], dtype=np.uint8)
    assert to_uint8(u) is u
