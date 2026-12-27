"""Tests of orb.utils.fft, orb.utils.vector and orb.utils.stats."""
import numpy as np
import pytest

import orb.utils.fft as ufft
import orb.utils.vector as uvec
import orb.utils.stats as ustats
import orb.utils.sim as usim


def _signal(rng, n=256):
    x = np.arange(n, dtype=float)
    return (np.cos(2 * np.pi * x * 0.11) + 0.5 * np.cos(2 * np.pi * x * 0.23)
            + rng.standard_normal(n) * 0.05)


# ---------------------------------------------------------------- fft
def test_phase_tools(ref):
    a = np.linspace(-12., 12., 25)
    ref.check('mod2pi', ufft.mod2pi(a))
    ph = np.linspace(0., 20., 50) % (2 * np.pi)
    ref.check('clean_phase', ufft.clean_phase(ph))
    assert ufft.next_power_of_two(1000) == 1024
    assert ufft.next_power_of_two(1024) == 1024
    ref.check('phase_model', ufft.phase_model(
        np.linspace(14500., 15500., 20), 15000., [0.3, 1e-3, 2e-7]))


def test_raw_fft(ref, rng):
    sig = _signal(rng)
    ref.check('abs', ufft.raw_fft(sig))
    ref.check('complex', ufft.raw_fft(sig, return_complex=True))
    ref.check('phase', ufft.raw_fft(sig, return_phase=True), atol=1e-6)
    ref.check('inverse', ufft.raw_fft(sig, inverse=True))
    ref.check('apod', ufft.raw_fft(sig, apod='2.0'))
    ref.check('stack', ufft.cube_raw_fft(np.array([sig, sig * 2., -sig])))


@pytest.mark.parametrize('fwhm', ['1.1', '1.5', '2.0'])
def test_norton_beer(ref, fwhm):
    ref.check('window', ufft.norton_beer_window(fwhm=fwhm, n=101))


def test_windows(ref):
    x = np.linspace(-1., 1., 101)
    ref.check('gaussian', ufft.gaussian_window(1.5, x))
    ref.check('learner95', ufft.learner95_window(x))
    ref.check('border_cut', ufft.border_cut_window(100, coeff=0.2))


def test_apodization_conversions(ref):
    apods = np.linspace(1.1, 2.5, 6)
    widths = [float(ufft.apod2width(apod)) for apod in apods]
    sigmas = [float(ufft.apod2sigma(apod, 1.2)) for apod in apods]
    ref.check('apod2width', widths)
    ref.check('apod2sigma', sigmas)
    np.testing.assert_allclose(
        [ufft.width2apod(width) for width in widths], apods, rtol=1e-5)
    np.testing.assert_allclose(
        [ufft.sigma2apod(sigma, 1.2) for sigma in sigmas], apods, rtol=1e-5)


def test_energy(ref, rng):
    sig = _signal(rng)
    ref.check('interf', ufft.interf_mean_energy(sig))
    ref.check('spectrum', ufft.spectrum_mean_energy(np.fft.fft(sig)))


def test_ndft(ref, rng):
    sig = _signal(rng, 64)
    xk = np.arange(64, dtype=float)
    ref.check('ndft', ufft.ndft(sig, xk, np.linspace(0., 30., 16)))
    ref.check('indft', ufft.indft(sig, np.linspace(0., 30., 16)))


def test_sim_utils(ref):
    ref.check('line_interf', usim.line_interf(31.3, 128))
    ref.check('line_interf_phi', usim.line_interf(31.3, 128, phi=0.4, symm=True))


# ---------------------------------------------------------------- vector
def test_smooth(ref, rng):
    a = _signal(rng, 100)
    for kind in ('gaussian', 'median', 'mean', 'gaussian_conv', 'cos_conv'):
        ref.check(kind, uvec.smooth(a, deg=3, kind=kind))
    ref.check('nosides', uvec.smooth(a, deg=3, keep_sides=False))


def test_correct_vector(ref, rng):
    a = np.linspace(0., 10., 60) ** 2 + rng.standard_normal(60) * 0.1
    a[[5, 20, 21, 40]] = np.nan
    out = uvec.correct_vector(a)
    assert not np.any(np.isnan(out))
    ref.check('interp', out)
    ref.check('polyfit', uvec.correct_vector(a, polyfit=True, deg=2), rtol=1e-6)
    ref.check('basic', uvec.correct_vector_basic(a))


def test_fft_filter(ref, rng):
    a = _signal(rng)
    for filter_type in ('high_pass', 'low_pass'):
        ref.check(filter_type, uvec.fft_filter(a, 0.3, filter_type=filter_type))


def test_polyfit1d(ref, rng):
    x = np.arange(50, dtype=float)
    a = 1. + 0.2 * x - 3e-3 * x ** 2 + rng.standard_normal(50) * 0.01
    a[10] = np.nan
    ref.check('fit', uvec.polyfit1d(a, 2), rtol=1e-6)
    fit, coeffs = uvec.polyfit1d(a, 2, return_coeffs=True)
    ref.check('coeffs', np.array(coeffs[0], dtype=float), rtol=1e-5)
    ref.check('weighted', uvec.polyfit1d(a, 2, w=np.linspace(1., 2., 50)),
              rtol=1e-6)


def test_interpolations(ref, rng):
    a = _signal(rng, 40)
    for deg in (1, 3):
        ref.check('size{}'.format(deg), uvec.interpolate_size(a, 73, deg))
    old_axis = np.linspace(0., 10., 40)
    new_axis = np.linspace(-1., 11., 55)
    ref.check('axis', uvec.interpolate_axis(a, new_axis, 3, old_axis=old_axis))
    ref.check('axis_fill', uvec.interpolate_axis(
        a, new_axis, 1, old_axis=old_axis, fill_value=0.))


def test_unwrap_and_complex(ref):
    ph = np.linspace(0., 25., 80)
    wrapped = ph % np.pi
    ref.check('unwrap', uvec.robust_unwrap(wrapped, np.pi))
    # a "complex" vector is stored as the concatenation (real, imag)
    re, im = np.cos(ph), np.sin(ph)
    f = uvec.complex2float((re, im))
    assert f.shape == (160,)
    np.testing.assert_array_equal(uvec.float2complex(f)[0], re)
    np.testing.assert_array_equal(uvec.float2complex(f)[1], im)


# ---------------------------------------------------------------- stats
def test_robust_stats(ref, rng):
    a = rng.standard_normal(500) * 2. + 10.
    a[::50] = np.nan
    a[7] = 300.
    ref.check('mean', ustats.robust_mean(a))
    ref.check('wmean', ustats.robust_mean(a, weights=np.linspace(0.5, 1.5, 500)))
    ref.check('std', ustats.robust_std(a))
    ref.check('sum', ustats.robust_sum(a))
    ref.check('median', ustats.robust_median(a))
    ref.check('unbiased_std', ustats.unbiased_std(a))
    ref.check('unbiased_mean', ustats.unbiased_mean(a))
    ref.check('modulo', ustats.robust_modulo(a, 3.))
    # 2D
    a2 = a.reshape((20, 25))
    ref.check('mean2d', ustats.robust_mean(a2))
    ref.check('median2d', ustats.robust_median(a2))


def test_sigmacut(ref, rng):
    a = rng.standard_normal(300)
    a[[3, 77, 150]] = [40., -35., 60.]
    out = ustats.sigmacut(a, sigma=3.)
    assert out.size < a.size
    assert np.max(np.abs(out)) < 10.
    ref.check('cut', out)
    ref.check('cut_central', ustats.sigmacut(a, sigma=2.5, central_value=0.1))
    ref.check('index', np.array(ustats.sigmacut(
        a, sigma=3., return_index_list=True)).astype(float).flatten())
