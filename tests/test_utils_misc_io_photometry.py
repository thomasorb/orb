"""Tests of orb.utils.io, orb.utils.misc, orb.utils.validate,
orb.utils.photometry, orb.utils.parallel and orb.utils.fit."""
import os

import numpy as np
import pytest
import gvar
import astropy.io.fits as pyfits

import orb.utils.io as uio
import orb.utils.misc as umisc
import orb.utils.validate as uval
import orb.utils.photometry as uphot
import orb.utils.fit as ufit
import orb.utils.spectrum as us
import orb.utils.parallel as upar


# ---------------------------------------------------------------- io
def test_fits_roundtrip(tmp_path, rng):
    data = rng.standard_normal((12, 9))
    path = str(tmp_path / 'sub' / 'data.fits')
    hdr = pyfits.Header()
    hdr['OBJECT'] = 'M31'
    hdr['EXPTIME'] = 13.5
    uio.write_fits(path, data, fits_header=hdr, silent=True)
    assert os.path.exists(path)
    back, back_hdr = uio.read_fits(path, return_header=True)
    np.testing.assert_allclose(back, data)
    assert back_hdr['OBJECT'] == 'M31'
    assert back_hdr['EXPTIME'] == 13.5
    # 3d data, mask
    cube = rng.standard_normal((6, 5, 4))
    path3d = str(tmp_path / 'cube.fits')
    uio.write_fits(path3d, cube, silent=True)
    np.testing.assert_allclose(uio.read_fits(path3d), cube)
    # without overwriting, a new indexed file is created
    new_path = uio.write_fits(path, data, overwrite=False, silent=True)
    assert new_path != path and os.path.exists(new_path)
    # nan filter
    data[2, 3] = np.nan
    uio.write_fits(path, data, silent=True, overwrite=True)
    assert np.isnan(uio.read_fits(path)[2, 3])


def test_fits_mask(tmp_path, rng):
    data = rng.standard_normal((12, 9))
    mask = data > 0
    path = str(tmp_path / 'data.fits')
    uio.write_fits(path, data, mask=mask, silent=True)
    # the mask is written in a separate file
    mask_path = str(tmp_path / 'data_mask.fits')
    assert os.path.exists(mask_path)
    np.testing.assert_array_equal(uio.read_fits(mask_path).astype(bool), mask)
    np.testing.assert_allclose(uio.read_fits(path), data)


def test_hdf5_roundtrip(tmp_path, rng):
    data = rng.standard_normal((12, 9))
    path = str(tmp_path / 'data.hdf5')
    hdr = pyfits.Header()
    hdr['OBJECT'] = 'M31'
    hdr['EXPTIME'] = 13.5
    uio.write_hdf5(path, data, header=hdr, silent=True)
    back, back_hdr = uio.read_hdf5(path, return_header=True)
    np.testing.assert_allclose(back, data)
    assert back_hdr['OBJECT'] == 'M31'
    with uio.open_hdf5(path, 'r') as f:
        assert 'hdu0' in f


def test_header_conversions():
    hdr = pyfits.Header()
    hdr['OBJECT'] = ('M31', 'target')
    hdr['EXPTIME'] = (13.5, 'exposure time')
    hdr['STEPNB'] = 400
    hdr['FLAG'] = True
    h5 = uio.header_fits2hdf5(hdr)
    assert h5.shape == (4, 4)  # (key, value, comment, type)
    back_hdr = uio.header_hdf52fits(h5)
    assert isinstance(back_hdr, pyfits.Header)
    assert back_hdr.comments['OBJECT'] == 'target'
    for key in hdr:
        assert back_hdr[key] == hdr[key]
    hdr2 = uio.dict2header(dict(step=2943., order=8, name='SN3'))
    assert hdr2['STEP'] == 2943.
    assert hdr2['ORDER'] == 8
    assert hdr2['NAME'] == 'SN3'


def test_casting(ref, rng):
    a = rng.standard_normal(20)
    stored = uio.cast_storing_dtype(a)
    assert stored.dtype == np.float32
    c = (a + 1j * a)
    assert uio.cast_storing_dtype(c).dtype == np.complex64
    assert uio.get_storing_dtype(np.arange(3)) == np.arange(3).dtype
    assert uio.cast('12', "<class 'int'>") == 12
    assert uio.cast('1.5', "<type 'float'>") == 1.5
    assert uio.cast('True', "<class 'bool'>") is True


def test_sitelle_slice():
    slices = uio.get_sitelle_slice('[1:2048,1:2064]')
    assert slices == (slice(0, 2048, 1), slice(0, 2064, 1))


def test_dflist(tmp_path, rng):
    import pandas
    dflist = [pandas.DataFrame(dict(x=rng.standard_normal(5),
                                    y=rng.standard_normal(5))),
              None,
              pandas.DataFrame(dict(x=rng.standard_normal(5),
                                    y=rng.standard_normal(5)))]
    path = str(tmp_path / 'dflist.hdf5')
    uio.save_dflist(dflist, path)
    back = uio.load_dflist(path)
    assert len(back) == 3
    assert back[1] is None
    np.testing.assert_allclose(back[0]['x'].values, dflist[0]['x'].values)
    np.testing.assert_allclose(back[2]['y'].values, dflist[2]['y'].values)


# ---------------------------------------------------------------- misc
def test_aggregate_pixels():
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:4, 2:4] = True
    mask[10, 10:13] = True
    mask[17, 3] = True
    sources = umisc.aggregate_pixels(np.nonzero(mask))
    # note: isolated pixels are not returned
    assert sorted([len(isource) for isource in sources]) == [3, 4]


def test_region_mask(ref, tmp_path):
    region = 'image;circle(20,15,6)'
    pixels = umisc.get_mask_from_ds9_region_file(region, (0, 40), (0, 30))
    mask = np.zeros((40, 30), dtype=bool)
    mask[pixels] = True
    # ds9 coordinates are 1-based: center is at (19, 14)
    assert mask[19, 14]
    assert abs(mask.sum() - np.pi * 36) < 8
    ref.check('circle', mask)
    path = str(tmp_path / 'regions.reg')
    with open(path, 'w') as f:
        f.write('# Region file format: DS9 version 4.1\nimage\n'
                'circle(20,15,6)\nbox(8,8,6,4,0)\n'
                'polygon(30,3,36,3,36,10,30,10)\n')
    pixels = umisc.get_mask_from_ds9_region_file(path, (0, 40), (0, 30))
    mask = np.zeros((40, 30), dtype=bool)
    mask[pixels] = True
    ref.check('file', mask)
    separated = umisc.get_mask_from_ds9_region_file(
        path, (0, 40), (0, 30), integrate=False)
    assert len(separated) == 3


def test_misc(ref):
    ref.check('obs_params', np.array(
        umisc.compute_obs_params(647., 685.), dtype=float))
    hdr = dict(NAXIS1=10, CRPIX1=1., CRVAL1=650., CDELT1=0.5)
    np.testing.assert_allclose(umisc.get_axis_from_hdr(hdr),
                               650. + np.arange(10) * 0.5)
    assert umisc.get_cfht_odometer('/data/2307000o.fits') == 2307000
    assert umisc.convert_camera_parameter('MERGED_DATA') == 0
    assert umisc.convert_camera_parameter('CAM1') == 1
    assert umisc.convert_camera_parameter(2) == 2
    np.testing.assert_array_equal(
        umisc.correct_bad_frames_vector([-3, 2, 5, 400, 12], 100), [2, 5, 12])


def test_validate():
    a = np.zeros((3, 4))
    assert uval.is_ndarray(a)
    assert uval.is_2darray(a)
    assert not uval.is_1darray(a, raise_exception=False)
    with pytest.raises(Exception):
        uval.is_3darray(a)
    with pytest.raises(Exception):
        uval.is_ndarray([1, 2])
    assert uval.have_same_shape((a, np.ones((3, 4))))
    with pytest.raises(Exception):
        uval.have_same_shape((a, np.ones((3, 5))))
    assert uval.index(5, 0, 10) == 5
    assert uval.index(15, 0, 10) == 10  # clipped to the max value
    assert uval.index(-3, 0, 10) == 0
    with pytest.raises(Exception):
        uval.index(15, 0, 10, clip=False)
    assert uval.has_len([1, 2, 3], 3)
    with pytest.raises(Exception):
        uval.has_len([1, 2, 3], 2)
    assert uval.is_iterable((1, 2))


def test_parallel_helpers():
    assert upar.get_ncpus(2) == 2
    job_server, ncpus = upar.init_pp_server(ncpus=2, silent=True)
    try:
        jobs = [job_server.submit(pow, args=(i, 2)) for i in range(4)]
        assert [job() for job in jobs] == [0, 1, 4, 9]
    finally:
        upar.close_pp_server(job_server, silent=True)


def test_parallel_closures():
    """Nested functions can be submitted, and workers can be used again."""
    offset = 10
    def add(x):
        return x + offset
    for _ in range(2):
        job_server, _ncpus = upar.init_pp_server(ncpus=2, silent=True)
        try:
            jobs = [job_server.submit(add, args=(i,)) for i in range(3)]
            assert [job() for job in jobs] == [10, 11, 12]
        finally:
            upar.close_pp_server(job_server, silent=True)


# ---------------------------------------------------------------- photometry
def test_magnitudes(ref):
    lam = np.array([4000., 5500., 6563., 8000.])
    flam = uphot.ABmag2flambda(15., lam)
    np.testing.assert_allclose(uphot.flambda2ABmag(flam, lam), 15., rtol=1e-10)
    ref.check('flambda', flam)
    ref.check('fnu', uphot.ABmag2fnu(np.array([0., 15., 20.])))
    ref.check('nu', uphot.lambda2nu(lam))
    ref.check('trans', uphot.ext2trans(np.array([0.1, 0.25]), 1.3))


def test_filter_photometry(ref):
    nm_axis = np.linspace(640., 690., 200)
    trans = np.exp(-((nm_axis - 665.) / 12.) ** 8) * 0.9
    star = 1e-15 * (nm_axis / 665.) ** -2
    ref.check('mean_flux', uphot.compute_mean_star_flux(star, trans))
    ref.check('mean_energy', uphot.compute_mean_photon_energy(nm_axis, trans))
    ref.check('energy', uphot.compute_photon_energy(nm_axis[::40]))
    ref.check('bandwidth', uphot.compute_equivalent_bandwidth(nm_axis, trans))
    ref.check('central_pixel', uphot.compute_star_central_pixel_value(1., 0.32))
    ref.check('texp', uphot.compute_optimal_texp(1e5, 1., 0.32))
    cm1_axis = us.create_cm1_axis(100, 2943., 8)
    ref.check('fluxdensity', uphot.convert_cm1_flux2fluxdensity(
        np.ones(100), cm1_axis))
    ref.check('me_jitter', uphot.modulation_efficiency_opd_jitter(
        cm1_axis[::20], 10.))
    ref.check('me_wf', uphot.modulation_efficiency_wavefront_error(
        cm1_axis[::20], 20.))


def test_fit_std_spectrum(ref, rng):
    x = np.linspace(-1., 1., 150)
    std = 1. + 0.3 * x + 0.5 * np.exp(-x ** 2 / 0.02)
    real = std / (2. + 0.5 * x + 0.1 * x ** 2) + rng.standard_normal(150) * 1e-3
    poly = uphot.fit_std_spectrum(real, std, polydeg=2)
    np.testing.assert_allclose(real * poly, std, atol=0.02)
    ref.check('poly', poly, rtol=1e-4)


# ---------------------------------------------------------------- fit
def test_fit_utils(ref):
    lines = np.array([15237., 15145.])
    sigma = ufit.vel2sigma(30., lines, 2.3)
    np.testing.assert_allclose(ufit.sigma2vel(sigma, lines, 2.3), 30.)
    ref.check('sigma', sigma)
    resid = np.linspace(-1., 1., 50)
    ref.check('BIC', ufit.BIC(resid, 4))


def test_gvar_pickling():
    d = dict(a=gvar.gvar(1.5, 0.2), b=gvar.gvar([1., 2.], [0.1, 0.3]),
             c=3., d='text')
    pick = ufit.gvardict2pickdict(d)
    assert all(not isinstance(v, gvar.GVar) for v in pick.values())
    back = ufit.pickdict2gvardict(pick)
    assert set(back) == set(d)
    assert gvar.mean(back['a']) == 1.5 and gvar.sdev(back['a']) == 0.2
    np.testing.assert_allclose(gvar.mean(back['b']), [1., 2.])
    np.testing.assert_allclose(gvar.sdev(back['b']), [0.1, 0.3])
    assert back['c'] == 3. and back['d'] == 'text'
    plist = ufit.pick2paramslist(ufit.paramslist2pick([d, d]))
    assert len(plist) == 2 and gvar.mean(plist[1]['a']) == 1.5


def test_velocity_estimation(ref, rng):
    step_nb, step, order, corr = 400, 2943., 8, 1.0375
    axis = us.create_cm1_axis(step_nb, step, order, corr=corr)
    lines = np.array([15237.1, 15145.0])
    fwhm = us.compute_line_fwhm(step_nb * 0.8, step, order, corr=corr,
                                wavenumber=True)
    vel_in = 320.
    spectrum = rng.standard_normal(step_nb) * 0.02
    for iline, iamp in zip(lines, (1., 0.4)):
        spectrum += us.sinc1d(axis, 0., iamp, iline + us.line_shift(
            vel_in, iline, wavenumber=True), fwhm)
    comb = ufit.get_comb(lines, vel_in, axis, 1.25)
    ref.check('comb', comb[0])
    ref.check('comb_lines', np.array(comb[1]))
    combs, vels = ufit.prepare_combs(lines, axis, [-1000., 1000.], 1.25, 10)
    ref.check('vels', vels)
    out = ufit.estimate_velocity_prepared(
        spectrum, vels, combs, 10, [50, 350], 1, lines, axis, 1.25)
    vel = float(out[0])
    assert abs(vel - vel_in) < 30.
    ref.check('velocity', vel, rtol=1e-5)
    flux = ufit.estimate_flux(spectrum, axis, lines, vel, [50, 350], 1.25)
    ref.check('flux', np.array(flux, dtype=float), rtol=1e-5)
