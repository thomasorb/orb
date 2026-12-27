"""Tests of orb.utils.astrometry: PSF models, star fitting, photometry, WCS."""
import numpy as np
import pytest
import astropy.wcs

import orb.utils.astrometry as uast
import orb.cutils


def _star_box(rng, n=25, amp=500., fwhm=3.5, pos=(12.3, 11.6), noise=2.):
    box = orb.cutils.gaussian_array2d(20., amp, pos[0], pos[1], fwhm, n, n)
    return box + rng.standard_normal((n, n)) * noise


def _star_field(rng, nx=120, ny=110, nstars=12, fwhm=3.2, noise=2.):
    frame = np.full((nx, ny), 50.)
    # well separated stars: jittered grid
    gx, gy = np.meshgrid(np.linspace(16, nx - 16, 4), np.linspace(16, ny - 16, 3))
    xs = gx.flatten()[:nstars] + rng.uniform(-3, 3, nstars)
    ys = gy.flatten()[:nstars] + rng.uniform(-3, 3, nstars)
    amps = rng.uniform(300., 2000., nstars)
    for ix, iy, iamp in zip(xs, ys, amps):
        frame += orb.cutils.gaussian_array2d(0., iamp, ix, iy, fwhm, nx, ny)
    frame += rng.standard_normal((nx, ny)) * noise
    return frame, np.array([xs, ys]).T, amps


def test_mag(ref):
    ref.check('mag', uast.mag(np.array([1., 10., 1234.5])))


def test_psf_models(ref):
    gauss = uast.get_profile('gaussian')([10., 100., 12.3, 11.6, 3.5])
    ref.check('gaussian', gauss.array2d(25, 25))
    ref.check('gaussian_flux', gauss.flux())
    ref.check('gaussian_flux_err', gauss.flux_error(2., 0.1))
    moffat = uast.get_profile('moffat')([10., 100., 12.3, 11.6, 3.5, 3.])
    ref.check('moffat', moffat.array2d(25, 25))
    ref.check('moffat_flux', moffat.flux())
    ref.check('moffat_flux_err', moffat.flux_error(2., 0.1))
    # the flux of the model is the integral of the model
    np.testing.assert_allclose(
        gauss.flux(), np.sum(gauss.array2d(25, 25) - 10.), rtol=1e-3)


def test_guess(ref, rng):
    box = _star_box(rng)
    ref.check('guess', np.array(uast.guess(box), dtype=float), rtol=1e-6)
    ref.check('guess_precise', np.array(
        uast.guess(box, precise_pos=True), dtype=float), rtol=1e-6)


@pytest.mark.parametrize('profile_name', ['gaussian', 'moffat'])
def test_fit_star(ref, rng, profile_name):
    box = _star_box(rng)
    fit = uast.fit_star(box, profile_name=profile_name, fwhm_pix=3.,
                        estimate_local_noise=False, ron=2., dcl=0.)
    assert len(fit) > 0
    np.testing.assert_allclose([fit['x'], fit['y']], [12.3, 11.6], atol=0.05)
    if profile_name == 'gaussian':
        np.testing.assert_allclose(fit['fwhm'], 3.5, atol=0.05)
        np.testing.assert_allclose(fit['amplitude'], 500., rtol=0.02)
    for key in ('height', 'amplitude', 'x', 'y', 'fwhm', 'flux'):
        ref.check(key, fit[key], rtol=1e-4)
    for key in ('x_err', 'y_err', 'fwhm_err', 'flux_err', 'snr', 'chi-square'):
        ref.check(key, fit[key], rtol=1e-3)


def test_aperture_photometry(ref, rng):
    box = _star_box(rng, n=41, pos=(20.2, 19.7))
    # (flux, flux error, aperture surface, bad flag, background, error)
    phot = np.array(uast.aperture_photometry(box, 3.5), dtype=float)
    true_flux = uast.get_profile('gaussian')([0., 500., 20., 20., 3.5]).flux()
    np.testing.assert_allclose(phot[0], true_flux, rtol=0.03)
    ref.check('photometry', phot, rtol=1e-6)


def test_multi_aperture_photometry(ref, rng):
    # isolated stars on a grid
    nx = ny = 240
    pos = np.array([[60., 60.], [60., 180.], [180., 60.], [180., 180.]]) + 0.3
    amps = np.array([300., 800., 1500., 600.])
    frame = np.full((nx, ny), 50.) + rng.standard_normal((nx, ny)) * 2.
    for (ix, iy), iamp in zip(pos, amps):
        frame += orb.cutils.gaussian_array2d(0., iamp, ix, iy, 3.2, nx, ny)
    phot = uast.multi_aperture_photometry(frame, pos, 3.2, silent=True)
    assert len(phot) == len(pos)
    fluxes = np.array([iphot['aperture_flux'] for iphot in phot])
    true_fluxes = np.array([uast.get_profile('gaussian')(
        [0., iamp, 0., 0., 3.2]).flux() for iamp in amps])
    np.testing.assert_allclose(fluxes, true_fluxes, rtol=0.05)
    ref.check('fluxes', fluxes, rtol=1e-5)


def test_radial_profile_and_background(ref, rng):
    box = _star_box(rng, n=41, pos=(20.2, 19.7))
    ref.check('profile', np.array(uast.radial_profile(box, 20.2, 19.7, 10),
                                  dtype=float), rtol=1e-6)
    frame, pos, amps = _star_field(rng)
    level = uast.sky_background_level(frame)
    assert abs(level - 50.) < 2.
    ref.check('sky', level, rtol=1e-5)


def test_fit_stars_in_frame(ref, rng):
    frame, pos, amps = _star_field(rng)
    star_list = pos + 0.3
    # a list of dict (one per star) is returned
    fit = uast.fit_stars_in_frame(
        frame, star_list, 15, profile_name='gaussian', fwhm_pix=3.,
        readout_noise=2., dark_current_level=0., local_background=True,
        no_aperture_photometry=True, multi_fit=False)
    fit = uast.fit2df(fit)
    xy = np.array([fit['x'].values, fit['y'].values]).T
    np.testing.assert_allclose(xy, pos, atol=0.1)
    np.testing.assert_allclose(np.nanmedian(fit['fwhm'].values), 3.2, atol=0.05)
    ref.check('xy', xy, rtol=1e-5)
    ref.check('flux', fit['flux'].values, rtol=1e-4)
    ref.check('fwhm', fit['fwhm'].values, rtol=1e-4)

    # multi fit: a common shift is fitted for all the stars
    fit = uast.fit_stars_in_frame(
        frame, star_list, 15, profile_name='gaussian', fwhm_pix=3.,
        readout_noise=2., dark_current_level=0., local_background=True,
        no_aperture_photometry=True, multi_fit=True)
    fit = uast.fit2df(fit)
    xy = np.array([fit['x'].values, fit['y'].values]).T
    np.testing.assert_allclose(xy, pos, atol=0.1)
    ref.check('multi_xy', xy, rtol=1e-4)
    ref.check('multi_flux', fit['flux'].values, rtol=1e-3)


def test_coordinates(ref):
    np.testing.assert_allclose(uast.ra2deg('10:30:00'), 157.5)
    np.testing.assert_allclose(uast.ra2deg([10., 30., 0.]), 157.5)
    np.testing.assert_allclose(uast.dec2deg('-20:30:00'), -20.5)
    np.testing.assert_allclose(uast.dec2deg([41., 16., 9.]), 41.2691666666)
    ref.check('deg2ra', np.array(uast.deg2ra(157.512345), dtype=float))
    ref.check('deg2dec', np.array(uast.deg2dec(-20.512345), dtype=float))
    assert isinstance(uast.deg2ra(157.5, string=True), str)
    ref.check('deg2ra_str', uast.deg2ra(157.512345, string=True))
    ref.check('deg2dec_str', uast.deg2dec(-20.512345, string=True))
    ref.check('pm', np.array(uast.compute_radec_pm(
        157.5, -20.5, 120., -35., 12.5), dtype=float), rtol=1e-12)


def _wcs():
    return uast.create_wcs(1024., 1032., 8.9e-5, 8.9e-5, 157.5, -20.5, 12.3)


def test_wcs(ref):
    wcs = _wcs()
    assert isinstance(wcs, astropy.wcs.WCS)
    pix = np.array([[10., 20.], [1024., 1032.], [2000., 150.]])
    world = wcs.all_pix2world(pix, 0)
    np.testing.assert_allclose(  # CRPIX is 1-based
        wcs.all_pix2world([[1024., 1032.]], 1)[0], [157.5, -20.5], atol=1e-9)
    ref.check('world', world, rtol=1e-12)
    ref.check('cd', uast.get_cd(wcs), rtol=1e-10)
    params = np.array(uast.get_wcs_parameters(wcs), dtype=float)
    np.testing.assert_allclose(
        params, [1024., 1032., 8.9e-5, 8.9e-5, 157.5, -20.5, 12.3], rtol=1e-5)
    ref.check('params', params, rtol=1e-6)
    binned = uast.bin_wcs(wcs, 2)
    ref.check('binned_world', binned.all_pix2world(pix / 2., 0), rtol=1e-10)
    hdr = uast.bin_header(wcs.to_header(), 2)
    ref.check('binned_crpix', [hdr['CRPIX1'], hdr['CRPIX2']])


def test_transform_wcs(ref):
    wcs = _wcs()
    pix = np.array([[10., 20.], [1024., 1032.], [2000., 150.]])
    new = uast.transform_wcs(wcs, [3.5, -2.1, 0.4, 0., 0.], [1024., 1032.],
                             [1., 1.])
    ref.check('world', new.all_pix2world(pix, 0), rtol=1e-10)


def test_transform_star_positions(ref):
    star_list = np.array([[10., 20.], [1024., 1032.], [2000., 150.]])
    out = uast.transform_star_position_A_to_B(
        star_list, [3.5, -2.1, 0.4, 0.1, -0.1], [1024., 1032.], [1.01, 0.99])
    ref.check('B', np.array(out, dtype=float))


def test_world2pix_pix2world(ref):
    wcs = _wcs()
    hdr = wcs.to_header()
    dimx, dimy = 2048, 2064
    pix = np.array([[10., 20.], [1024., 1032.], [2000., 150.]])
    dxmap = np.full((dimx, dimy), 0.5)
    dymap = np.full((dimx, dimy), -0.25)
    world = uast.pix2world(hdr, dimx, dimy, pix, dxmap, dymap)
    back = uast.world2pix(hdr, dimx, dimy, world, dxmap, dymap)
    np.testing.assert_allclose(back, pix, atol=1e-5)
    ref.check('world', world, rtol=1e-12)


def test_fit_wcs(ref, rng):
    wcs = _wcs()
    pix = rng.uniform(100, 1900, (50, 2))
    truth = uast.create_wcs(1024., 1032., 8.9e-5, 8.9e-5, 157.5005, -20.5004, 12.45)
    deg = truth.all_pix2world(pix, 0)
    fitted = uast.fit_wcs(pix, deg, wcs)
    np.testing.assert_allclose(
        fitted.all_pix2world(pix, 0), deg, atol=2e-6)
    ref.check('params', np.array(uast.get_wcs_parameters(fitted), dtype=float),
              rtol=1e-6)


def test_star_lists(ref, rng, tmp_path):
    frame, pos, amps = _star_field(rng)
    fit = uast.fit_stars_in_frame(
        frame, pos, 15, profile_name='gaussian', fwhm_pix=3.,
        readout_noise=2., dark_current_level=0., local_background=True,
        no_aperture_photometry=True, multi_fit=False)
    fit = uast.fit2df(fit)
    star_list = uast.df2list(fit)
    assert np.array(star_list).shape == (len(pos), 2)
    np.testing.assert_allclose(uast.load_star_list(star_list), star_list)
    np.testing.assert_allclose(uast.load_star_list(fit), star_list)
    np.testing.assert_allclose(uast.dflist2arr([fit, fit], 'x')[:, 0], fit['x'].values)


def test_histogram_registration():
    stars = np.random.RandomState(0).uniform(30, 170, (60, 2))
    corr0, dx0, dy0 = uast.histogram_registration(
        stars, stars, 200, 200, 51)
    corr, dx, dy = uast.histogram_registration(
        stars + [8., -12.], stars, 200, 200, 51)
    assert corr == corr0
    np.testing.assert_allclose([dx - dx0, dy - dy0], [8., -12.])
