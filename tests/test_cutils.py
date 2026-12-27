"""Tests of the functions which were formerly compiled with Cython.

The reference values come from the Cython version. orb.cutils and orb.cgvar
only give access to these functions with their former names.
"""
import numpy as np
import pytest
import gvar

import orb.cutils as cutils
import orb.cgvar as cgvar


def _frame(rng, nx=40, ny=36):
    x, y = np.mgrid[0:nx, 0:ny].astype(float)
    return (10. + 0.05 * x - 0.02 * y
            + 30. * np.exp(-((x - 17.3) ** 2 + (y - 20.1) ** 2) / 8.)
            + rng.standard_normal((nx, ny)))


# ----------------------------------------------------------- geometry
def test_transform(ref):
    args = (2.5, -1.3, 0.8, 0.1, -0.05, 500., 520., 1.02, 0.99)
    b = cutils.transform_A_to_B(100., 250., *args)
    ref.check('A_to_B', np.array(b, dtype=float).flatten())
    a = cutils.transform_B_to_A(100., 250., *args)
    ref.check('B_to_A', np.array(a, dtype=float).flatten())
    with_err = cutils.transform_A_to_B(
        100., 250., *args, x1_err=0.1, y1_err=0.2, dx_err=0.05, dy_err=0.05,
        dr_err=0.01, zx_err=1e-3)
    ref.check('A_to_B_err', np.array(with_err, dtype=float).flatten())


def test_create_transform_maps(ref):
    outx, outy = cutils.create_transform_maps(
        20, 18, 2.5, -1.3, 0.8, 0.1, -0.05, 10., 9., 1.02, 0.99, None, None)
    assert outx.shape == (20, 18)
    ref.check('x', outx)
    ref.check('y', outy)


def test_box_and_polygon(ref):
    ref.check('box', np.array(cutils.get_box_coords(5, 30, 11, 0, 40, 0, 36), dtype=float))
    ref.check('box_edge', np.array(cutils.get_box_coords(1, 35, 11, 0, 40, 0, 36), dtype=float))
    poly = [(0., 0.), (10., 0.), (10., 10.), (5., 15.), (0., 10.)]
    assert cutils.point_inside_polygon(5., 5., poly)
    assert cutils.point_inside_polygon(5., 14., poly)
    assert not cutils.point_inside_polygon(11., 5., poly)
    assert not cutils.point_inside_polygon(1., 14., poly)


# ----------------------------------------------------------- 2D models
def test_array2d_models(ref):
    gauss = cutils.gaussian_array2d(1., 5., 10.3, 8.7, 3.2, 20, 18)
    assert gauss.shape == (20, 18)
    ref.check('gaussian', gauss)
    ref.check('moffat', cutils.moffat_array2d(1., 5., 10.3, 8.7, 3.2, 3.5, 20, 18))
    ref.check('surface', cutils.surface_value(21, 21, 10., 10., 3., 6., 10))


# ----------------------------------------------------------- statistics
def test_sigma_rejection(ref, rng):
    a = rng.standard_normal(200)
    a[[3, 50]] = [30., -40.]
    ref.check('sigmacut', cutils.sigmacut(a, 0., 0, 3., 3))
    ref.check('sigmacut_central', cutils.sigmacut(a, 0.2, 1, 2.5, 3))
    ref.check('sigmaclip', cutils.sigmaclip(a, 3., 3))
    a2 = a.reshape((20, 10))
    ref.check('meansigcut2d_0', cutils.meansigcut2d(a2, sigma=3., min_values=3, axis=0))
    ref.check('meansigcut2d_1', cutils.meansigcut2d(a2, sigma=3., min_values=3, axis=1))
    ref.check('part_value', [cutils.part_value(a, c) for c in (0., 0.25, 0.5, 0.9, 1.)])


@pytest.mark.parametrize('combine_mode', [0, 1])
@pytest.mark.parametrize('reject_mode', [0, 1, 2])
def test_master_combine(ref, rng, combine_mode, reject_mode):
    frames = rng.standard_normal((12, 10, 7)) * 2. + 100.
    frames[3, 4, 2] = 5000.
    frames[7, 1, 5] = np.nan
    out = cutils.master_combine(frames, 3., 2, combine_mode, reject_mode)
    for i, iout in enumerate(out):
        ref.check('out{}'.format(i), np.asarray(iout, dtype=float))
    master = np.asarray(out[0])
    assert master.shape == (12, 10)
    assert abs(master[3, 4] - 100.) < 5.
    out = cutils.master_combine(
        frames, 3., 2, combine_mode, reject_mode, return_std_frame=True)
    for i, iout in enumerate(out):
        ref.check('std_out{}'.format(i), np.asarray(iout, dtype=float))


def test_robust_functions(ref, rng):
    a = rng.standard_normal((15, 12)) + 5.
    a[2, 3] = np.nan
    a[5, 5] = np.inf
    ref.check('mean', cutils.robust_mean(a))
    ref.check('median', cutils.robust_median(a))
    ref.check('sum', cutils.robust_sum(a))
    ref.check('std', cutils.robust_std(a))
    w = np.ones_like(a)
    w[:5] = 2.
    w /= np.mean(w)
    ref.check('average', cutils.robust_average(a, w))
    box = np.ascontiguousarray(a[6:12, 6:12])
    ref.check('mean2d', cutils.mean2d(box))
    ref.check('median2d', cutils.median2d(box))


# ----------------------------------------------------------- 1D models
def test_line_models(ref):
    x = np.arange(100, dtype=float)
    ref.check('gaussian1d', cutils.gaussian1d(x, 0.5, 3., 51.3, 4.2))
    ref.check('sinc1d', cutils.sinc1d(x, 0.5, 3., 51.3, 4.2))


def test_axis_functions(ref):
    args = (400, 2943., 8, 1.0375)
    ref.check('cm1', [cutils.get_cm1_axis_min(*args),
                      cutils.get_cm1_axis_max(*args),
                      cutils.get_cm1_axis_step(400, 2943., 1.0375)])
    ref.check('nm', [cutils.get_nm_axis_min(*args),
                     cutils.get_nm_axis_max(*args),
                     cutils.get_nm_axis_step(*args)])
    ref.check('cm1_odd', [cutils.get_cm1_axis_min(400, 2943., 7, 1.0375),
                          cutils.get_cm1_axis_max(400, 2943., 7, 1.0375)])
    w = np.linspace(14600., 15400., 9)
    pix = cutils.fast_w2pix(w, 14500., 2.5)
    ref.check('w2pix', pix)
    np.testing.assert_allclose(cutils.fast_pix2w(pix, 14500., 2.5), w)


# ----------------------------------------------------------- fourier
def test_fourier(ref, rng):
    a = np.cos(np.arange(64) * 0.7) + rng.standard_normal(64) * 0.1
    x = np.linspace(0., 31., 40)
    ref.check('dft', cutils.dft(a, x))
    ref.check('indft', cutils.indft(a, x))
    ref.check('complex_dft', cutils.complex_dft(a.astype(complex) * (1 + 0.5j), x))
    ref.check('interf_energy', cutils.interf_mean_energy(a))
    ref.check('spectrum_energy', cutils.spectrum_mean_energy(np.fft.fft(a)))
    ref.check('fft_filter_low', cutils.fft_filter(a, 0.3, 0.1, True))
    ref.check('fft_filter_high', cutils.fft_filter(a, 0.3, 0.1, False))


# ----------------------------------------------------------- images
def test_image_filters(ref, rng):
    frame = _frame(rng)
    ref.check('low_pass', cutils.low_pass_image_filter(frame, 2))
    ref.check('fast_kernel', cutils.fast_gaussian_kernel(2))
    ref.check('kernel', cutils.gaussian_kernel(1.5))
    ref.check('filter_background', cutils.filter_background(frame, 5, 3))
    ref.check('map_me', cutils.map_me(np.abs(frame)))


def test_binning(ref, rng):
    frame = _frame(rng)
    frame[3, 3] = np.nan
    binned = cutils.nanbin_image(frame, 4)
    assert binned.shape == (10, 9)
    ref.check('nanbin', binned)
    ref.check('unbin', cutils.unbin_image(binned, 40, 36))


def test_multi_fit_stars(ref, rng):
    nx, ny = 60, 60
    pos = np.array([[15.3, 14.8], [40.6, 20.2], [28.1, 44.9]])
    amps = [300., 150., 500.]
    frame = np.full((nx, ny), 20.)
    for (ix, iy), amp in zip(pos, amps):
        frame += cutils.gaussian_array2d(0., amp, ix, iy, 3.5, nx, ny)
    frame += rng.standard_normal((nx, ny)) * 2.
    guess = pos + np.array([0.4, -0.3])  # common shift (cov_pos)
    fit = cutils.multi_fit_stars(
        frame, guess, 15, height_guess=20.,
        fwhm_guess=np.array([3.], dtype=float), cov_height=True, cov_pos=True,
        cov_fwhm=True, fit_tol=1e-4, ron=2., dcl=0.)
    assert isinstance(fit, dict) and len(fit) > 0
    params = np.array(fit['stars-params'], dtype=float)
    # x, y positions are recovered
    np.testing.assert_allclose(params[:, 2:4], pos, atol=0.15)
    ref.check('stars_params', params, rtol=1e-3, atol=1e-3)


def test_brute_photometry(ref, rng):
    frame = _frame(rng)
    star_list = np.array([[17.3, 20.1], [5., 5.]])
    kernel = cutils.gaussian_array2d(0., 1., 3., 3., 2.5, 7, 7)
    ref.check('flux', cutils.brute_photometry(frame, star_list, kernel, 7))


def test_cosmic_rays(ref, rng):
    frame = (rng.standard_normal((30, 30)) * 3. + 100.).astype(np.float32)
    frame[10, 12] = 1000.
    frame[20, 5] = 800.
    crs = (np.array([10, 20, 15]), np.array([12, 5, 15]))  # like np.nonzero
    cr_map = np.asarray(cutils.detect_cosmic_rays(frame, crs, 7, 5.))
    assert cr_map[10, 12] and cr_map[20, 5] and not cr_map[15, 15]
    ref.check('cr_map', cr_map.astype(float))
    neigh = cutils.check_cosmic_rays_neighbourhood(
        frame, cr_map.astype(np.uint8), 7, 3.)
    ref.check('neighbourhood', np.asarray(neigh, dtype=float))


# ----------------------------------------------------------- cgvar
def test_cgvar_sinc(ref):
    x = np.linspace(-6., 6., 25)
    ref.check('sinc1d', cgvar.sinc1d(x))
    xg = gvar.gvar(x, np.full(x.size, 0.1))
    out = cgvar.sinc1d(xg)
    ref.check('sinc1d_gvar_mean', gvar.mean(out))
    ref.check('sinc1d_gvar_sdev', gvar.sdev(out), rtol=1e-6)


def test_cgvar_dawsni(ref):
    vals = [0.05, 0.5, 2., 7.]
    out = [cgvar.dawsni(gvar.gvar(v, 0.01)) for v in vals]
    ref.check('mean', gvar.mean(out))
    ref.check('sdev', gvar.sdev(out), rtol=1e-6)


@pytest.mark.parametrize('erf', [False, True])
def test_cgvar_sincgauss(ref, erf):
    """sincgauss1d(a, b): a is a scalar (broadening ratio), b a vector."""
    b = np.linspace(-8., 8., 33)
    for a in (0.3, 1.5, 4.):
        out = cgvar.sincgauss1d(a, b, erf=erf)
        ref.check('float_a{}'.format(a), np.array(out, dtype=float),
                  rtol=1e-6, atol=1e-10)
        re, im = cgvar.sincgauss1d_complex(a, b, erf=erf)
        ref.check('complex_re_a{}'.format(a), np.array(re, dtype=float),
                  rtol=1e-6, atol=1e-10)
        ref.check('complex_im_a{}'.format(a), np.array(im, dtype=float),
                  rtol=1e-6, atol=1e-10)
    # gvar inputs: errors are propagated
    bg = gvar.gvar(b, np.full(b.size, 0.05))
    ag = gvar.gvar(1.5, 0.1)
    for key, ia, ib in (('gg', ag, bg), ('fg', 1.5, bg)):
        out = cgvar.sincgauss1d(ia, ib, erf=erf)
        ref.check(key + '_mean', gvar.mean(out), rtol=1e-6, atol=1e-10)
        ref.check(key + '_sdev', gvar.sdev(out), rtol=1e-5, atol=1e-10)
        re, im = cgvar.sincgauss1d_complex(ia, ib, erf=erf)
        ref.check(key + '_re_mean', gvar.mean(re), rtol=1e-6, atol=1e-10)
        ref.check(key + '_re_sdev', gvar.sdev(re), rtol=1e-5, atol=1e-10)
        ref.check(key + '_im_mean', gvar.mean(im), rtol=1e-6, atol=1e-10)
        ref.check(key + '_im_sdev', gvar.sdev(im), rtol=1e-5, atol=1e-10)


def test_im2rgba():
    """All the pixels, then only the pixels which are not computed yet."""
    import matplotlib.cm
    mapper = matplotlib.cm.ScalarMappable(cmap='gray')
    im = np.array([[0., 1., 2.], [3., np.nan, -1.]])
    done = np.zeros(im.shape, dtype=np.uint8)
    rgba = cutils.im2rgba(im, mapper, 0., 2., 0, 2, 0, 3, done, None)
    assert rgba.shape == (3, 2, 4)
    np.testing.assert_array_equal(
        rgba[:, :, 0].T, [[0, 127, 255], [255, 255, 0]])
    done[:] = 1
    done[0, 0] = 0
    rgba = cutils.im2rgba(im + 2., mapper, 0., 2., 0, 2, 0, 3, done, rgba)
    np.testing.assert_array_equal(
        rgba[:, :, 0].T, [[255, 127, 255], [255, 255, 0]])
