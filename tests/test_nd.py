"""np.fft functions on N-D arrays, along any axis, against NumPy itself."""

import numba
import numpy as np
import pytest

RTOL = {np.complex128: 1e-12, np.float64: 1e-12, np.complex64: 1e-5, np.float32: 1e-5}


def random_array(shape, dtype):
    rng = np.random.default_rng(42)
    if np.issubdtype(dtype, np.complexfloating):
        return (rng.random(shape) + 1j * rng.random(shape)).astype(dtype)
    return rng.random(shape).astype(dtype)


def assert_matches(nb_values, np_values, dtype):
    assert nb_values.shape == np_values.shape
    np.testing.assert_allclose(nb_values, np_values, rtol=RTOL[dtype], atol=RTOL[dtype])


@numba.njit
def fft_axis(a, axis):
    return np.fft.fft(a, axis=axis)


@numba.njit
def ifft_axis(a, axis):
    return np.fft.ifft(a, axis=axis)


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
@pytest.mark.parametrize("axis", [0, 1, -1, -2])
@pytest.mark.parametrize(
    "np_fn, nb_fn", [(np.fft.fft, fft_axis), (np.fft.ifft, ifft_axis)]
)
def test_complex_2d(np_fn, nb_fn, axis, dtype):
    a = random_array((4, 6), dtype)
    assert_matches(nb_fn(a, axis), np_fn(a, axis=axis), dtype)


@pytest.mark.parametrize(
    "shape, axis",
    [((3, 4, 5), ax) for ax in (0, 1, 2, -1)] + [((2, 3, 4, 5), ax) for ax in range(4)],
)
@pytest.mark.parametrize(
    "np_fn, nb_fn", [(np.fft.fft, fft_axis), (np.fft.ifft, ifft_axis)]
)
def test_complex_nd(np_fn, nb_fn, shape, axis):
    a = random_array(shape, np.complex128)
    assert_matches(nb_fn(a, axis), np_fn(a, axis=axis), np.complex128)


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_non_contiguous_views(axis):
    base = random_array((9, 14), np.complex128)
    for a in (base[::2, 1::3], base.T, base[::-1, ::2]):
        assert not a.flags.c_contiguous
        assert_matches(fft_axis(a, axis), np.fft.fft(a, axis=axis), np.complex128)


@numba.njit
def fft_in_place(a, axis):
    return np.fft.fft(a, axis=axis, out=a)


@numba.njit
def ifft_in_place(a, axis):
    return np.fft.ifft(a, axis=axis, out=a)


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
@pytest.mark.parametrize(
    "shape, axis", [((7,), 0), ((5, 6), 0), ((5, 6), 1), ((3, 4, 5), 1)]
)
@pytest.mark.parametrize(
    "np_fn, nb_fn", [(np.fft.fft, fft_in_place), (np.fft.ifft, ifft_in_place)]
)
def test_in_place(np_fn, nb_fn, shape, axis, dtype):
    a = random_array(shape, dtype)
    expected = np_fn(a, axis=axis)
    result = nb_fn(a, axis)
    assert np.shares_memory(result, a)
    assert_matches(a, expected, dtype)


def test_in_place_strided_view():
    base = random_array((8, 10), np.complex128)
    view = base[::2, ::3]
    expected = np.fft.fft(view, axis=0)
    untouched = base[1::2].copy()
    fft_in_place(view, 0)
    assert_matches(view, expected, np.complex128)
    np.testing.assert_array_equal(base[1::2], untouched)


@numba.njit
def rfft_axis(a, n, axis):
    return np.fft.rfft(a, n=n, axis=axis)


@numba.njit
def irfft_axis(a, n, axis):
    return np.fft.irfft(a, n=n, axis=axis)


REAL_SHAPES_AXES = [
    ((7,), 0),
    ((5, 6), 0),
    ((5, 6), 1),
    ((5, 7), -1),
    ((3, 4, 5), 0),
    ((3, 4, 5), 1),
    ((3, 4, 6), 2),
]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("n", [None, 8, 9])
@pytest.mark.parametrize("shape, axis", REAL_SHAPES_AXES)
def test_rfft(shape, axis, n, dtype):
    a = random_array(shape, dtype)
    assert_matches(rfft_axis(a, n, axis), np.fft.rfft(a, n=n, axis=axis), dtype)


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
@pytest.mark.parametrize("n", [None, 8, 9])
@pytest.mark.parametrize("shape, axis", REAL_SHAPES_AXES)
def test_irfft(shape, axis, n, dtype):
    a = random_array(shape, dtype)
    real = np.finfo(dtype).dtype.type
    assert_matches(irfft_axis(a, n, axis), np.fft.irfft(a, n=n, axis=axis), real)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_real_transforms_of_strided_views(axis):
    base = random_array((6, 8, 10), np.float64)
    a = base[::2, :, ::-1].transpose(2, 0, 1)
    assert_matches(rfft_axis(a, None, axis), np.fft.rfft(a, axis=axis), np.float64)
    c = np.fft.rfft(base, axis=axis)[:, ::2]
    expected = np.fft.irfft(c, axis=axis)
    assert_matches(irfft_axis(c, None, axis), expected, np.float64)


@numba.njit
def fft_n(a, n, axis):
    return np.fft.fft(a, n=n, axis=axis)


@pytest.mark.parametrize("n", [3, 6, 11])
@pytest.mark.parametrize("axis", [0, 1])
def test_fft_pads_and_truncates(axis, n):
    a = random_array((5, 6), np.complex128)
    assert_matches(fft_n(a, n, axis), np.fft.fft(a, n=n, axis=axis), np.complex128)


def test_out_of_wrong_shape_raises():
    a = random_array((5, 6), np.complex128)

    @numba.njit
    def fn(a, out):
        return np.fft.fft(a, axis=1, out=out)

    with pytest.raises(ValueError, match="incorrect shape"):
        fn(a, np.empty((4, 6), np.complex128))
