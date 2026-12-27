"""Tests of orb.utils.image."""
import numpy as np
import pytest

import orb.utils.image as uim


def _frame(rng, nx=48, ny=40):
    x, y = np.mgrid[0:nx, 0:ny].astype(float)
    return (10. + 0.05 * x - 0.02 * y
            + 30. * np.exp(-((x - 17.3) ** 2 + (y - 20.1) ** 2) / 8.)
            + rng.standard_normal((nx, ny)))


def test_binning(ref, rng):
    frame = _frame(rng)
    np.testing.assert_array_equal(
        uim.compute_binning((512, 516), (2048, 2064)), [4, 4])
    binned = uim.bin_image(frame, 4)
    assert binned.shape == (12, 10)
    ref.check('bin', binned)
    frame[5, 5] = np.nan
    ref.check('nanbin', uim.nanbin_image(frame, 4))
    ref.check('pure_unbin', uim.pure_unbin_image(binned, 48, 40))
    ref.check('nn', uim.nn_interpolate(binned, (48, 40)))
    ref.check('interpolate_map', uim.interpolate_map(binned, 48, 40))


def test_cosmic_rays_and_hot_pixels(ref, rng):
    frame = _frame(rng)
    cr_map = np.zeros(frame.shape, dtype=bool)
    for ix, iy in ((10, 10), (30, 22), (31, 22)):
        frame[ix, iy] += 500.
        cr_map[ix, iy] = True
    out = uim.correct_cosmic_rays(frame, cr_map)
    assert np.max(out) < 100.
    ref.check('cr', out)
    out = uim.correct_hot_pixels(frame, cr_map.astype(float))
    ref.check('hp', out)


@pytest.mark.parametrize('combine', ['average', 'median'])
@pytest.mark.parametrize('reject', ['avsigclip', 'sigclip', 'minmax'])
def test_master_frame(ref, rng, combine, reject):
    frames = rng.standard_normal((16, 14, 9)) * 2. + 100.
    frames[3, 4, 2] = 5000.
    master = uim.create_master_frame(frames, combine=combine, reject=reject,
                                     silent=True)
    assert master.shape == (16, 14)
    assert abs(master[3, 4] - 100.) < 5.
    ref.check('master', master)


def test_filters(ref, rng):
    frame = _frame(rng)
    ref.check('high_pass', uim.high_pass_image_filter(frame))
    ref.check('high_pass_diff', uim.high_pass_diff_image_filter(frame, deg=1))
    ref.check('low_pass', uim.low_pass_image_filter(frame, 2))
    ref.check('background', uim.filter_background(frame))


def test_map_corrections(ref, rng):
    frame = _frame(rng)
    frame[10:13, 5:9] = np.nan
    out = uim.correct_map2d(frame)
    assert not np.any(np.isnan(out))
    ref.check('correct_map2d', out)
    ref.check('gradient', uim.gradient_map(10, 8, 1., 0.1, -0.2))


def test_transform_and_shift(ref, rng):
    frame = _frame(rng)
    shifted = uim.shift_frame(frame, 1.5, -2.25, 0, 48, 0, 40, 1)
    assert shifted.shape == frame.shape
    ref.check('shift', shifted)
    transformed = uim.transform_frame(
        frame, 0, 48, 0, 40, [1.5, -2.25, 0.5, 0., 0.], [24., 20.],
        [1.01, 1.01], 1)
    ref.check('transform', transformed)


def test_fit_maps(ref, rng):
    nx, ny = 40, 36
    truth = uim.gradient_map(nx, ny, 2., 0.05, -0.03)
    data = truth + rng.standard_normal((nx, ny)) * 0.01
    err = np.full((nx, ny), 0.01)
    mod, res = uim.fit_map_gradient(data, err)[:2]
    np.testing.assert_allclose(mod, truth, atol=0.02)
    ref.check('gradient_fit', mod, rtol=1e-4)

    zern = uim.fit_map_zernike(data, np.ones_like(data), 6)
    ref.check('zernike', zern[0], rtol=1e-5)


SIM_ARGS = (2.3e5, 0.1, 15.5, 0.2, -0.1, 0.)  # SITELLE-like geometry


def test_calibration_laser_map(ref):
    nx, ny = 64, 66
    pixel_size = 15. * 2048 / nx
    cmap = uim.simulate_calibration_laser_map(
        nx, ny, pixel_size, *SIM_ARGS, 543.5)
    assert cmap.shape == (nx, ny)
    assert np.all(cmap > 543.5)
    ref.check('simulated', cmap)
    ref.check('theta', uim.simulate_theta_map(nx, ny, pixel_size, *SIM_ARGS))


def test_fit_calibration_laser_map(ref):
    nx, ny = 200, 206
    pixel_size = 15. * 2048 / nx
    cmap = uim.simulate_calibration_laser_map(
        nx, ny, pixel_size, *SIM_ARGS, 543.5)
    # note: the input map is modified in place (borders and out of range
    # values are set to NaN)
    params, fit, model = uim.fit_calibration_laser_map(
        np.copy(cmap), 543.5, pixel_size=pixel_size, binning=2,
        return_model_fit=True)
    # the opto-mechanical model is recovered
    assert np.nanmax(np.abs(model - cmap)) < 0.05
    np.testing.assert_allclose(params[[0, 2]], [2.3e5, 15.5], rtol=1e-3)
    ref.check('params', params, rtol=1e-3, atol=1e-3)
    ref.check('model', model[::10, ::10], rtol=1e-6)
    ref.check('fit', fit[::10, ::10], rtol=1e-6)


def test_geometry(ref, rng):
    frame = _frame(rng)
    assert uim.in_ellipse(10., 10., 10., 10., 5., 3., 0.)
    assert not uim.in_ellipse(16., 10., 10., 10., 5., 3., 0.)
    ref.check('quad', np.array([uim.get_quadrant_dims(i, 48, 40, 3)
                                for i in range(9)], dtype=float))
    pixs = (np.array([1, 5, 20, 47]), np.array([2, 30, 10, 39]))
    cropped = uim.crop_pixel_positions(pixs, 2, 30, 5, 35)
    ref.check('crop', np.array(cropped, dtype=float))
    cube = np.arange(24, dtype=float).reshape((2, 2, 6)) ** 1.5
    ref.check('bilinear', uim.bilinear_interpolation(cube, 0.3, 0.6))


def test_unwrap_phase_map0(ref):
    x, y = np.mgrid[0:80, 0:80].astype(float)
    phase = 0.08 * x + 0.03 * y
    wrapped = np.mod(phase, np.pi)
    out = uim.unwrap_phase_map0(wrapped, bin_size=10, line_size=10)
    ref.check('unwrapped', out, rtol=1e-6)


def test_extract_elliptical_profile():
    """The profile of a source with elliptical isophotes is recovered."""
    x, y = np.mgrid[:101, :101]
    radius = np.sqrt((x - 50.) ** 2 + (2. * (y - 50.)) ** 2)
    r, lum, lum_err = uim.extract_elliptical_profile(
        100. - radius, 50, 50, 40, 20, 0., n=10)
    np.testing.assert_allclose(r, np.arange(10) * 4. + 2.)
    np.testing.assert_allclose(lum, 100. - r, atol=1.5)
    assert np.all(lum_err > 0) and np.all(lum_err < 2.)
