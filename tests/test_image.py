"""Tests of orb.image (detection and photometry of the stars, registration,
alignment) and of the import and export of the cubes.

They run on a simulated field of stars. The results are compared with the
simulated values.
"""
import os

import numpy as np
import pandas
import pytest
import astropy.io.fits as pyfits

import orb.cube
import orb.image
import orb.utils.astrometry

SIZE = 300
SIGMA = 1.5
FWHM = SIGMA * 2 * np.sqrt(2 * np.log(2))
SCALE = 0.32 # arcsec
BACKGROUND = 100.


def _simulate(stars, noise=3., dx=0., dy=0.):
    X, Y = np.mgrid[:SIZE, :SIZE]
    data = np.random.RandomState(0).normal(BACKGROUND, noise, (SIZE, SIZE))
    for x, y, height in stars:
        data += height * np.exp(-((X - x - dx)**2 + (Y - y - dy)**2)
                                / (2 * SIGMA**2))
    return data


def _image(stars, **kwargs):
    image = orb.image.Image(
        _simulate(stars, **kwargs), instrument='sitelle',
        params={'camera': 1, 'target_ra': 83.8, 'target_dec': -5.4,
                'target_x': SIZE / 2., 'target_y': SIZE / 2.,
                'wcs_rotation': 0., 'EXPTIME': 10., 'filter_name': 'SN3',
                'DATE-OBS': '2020-01-01'})
    image.reset_wcs(83.8, -5.4, fov=SIZE * SCALE / 60., wcs_rotation=0.)
    image.reset_fwhm_arc(image.pix2arc(FWHM))
    return image


@pytest.fixture(scope='module')
def stars():
    """Array of (x, y, height). The stars are on a distorted grid so that
    they are not blended."""
    rng = np.random.RandomState(1)
    grid = np.arange(35, SIZE - 30, 38.)
    pos = np.array([(x, y) for x in grid for y in grid])
    pos += rng.uniform(-8, 8, pos.shape)
    return np.column_stack((pos, rng.uniform(500, 5000, len(pos))))


@pytest.fixture(scope='module')
def image(stars):
    return _image(stars)


def _distance(found, stars):
    """Distance between each star found and the closest simulated star"""
    return np.min(np.hypot(found[:, 0][:, None] - stars[:, 0],
                           found[:, 1][:, None] - stars[:, 1]), axis=1)


@pytest.mark.parametrize('filter_background', [False, True])
def test_detect_stars(image, stars, tmp_path, filter_background):
    path = str(tmp_path / 'stars.hdf5')
    found, fwhm = image.detect_stars(
        min_star_number=20, saturation_threshold=False, path=path,
        filter_background=filter_background)
    assert len(found) == 20
    assert np.max(_distance(found[['x', 'y']].values, stars)) < 0.05
    np.testing.assert_allclose(fwhm, FWHM, rtol=0.02)
    # the brightest stars are kept, the brightest one is over the threshold
    assert np.min(found['amplitude']) > 0.95 * np.median(stars[:, 2])
    np.testing.assert_allclose(
        orb.utils.astrometry.load_star_list(path), found[['x', 'y']].values)


def test_detect_blended_stars():
    """A star with a brighter neighbour is detected with all the versions
    of photutils."""
    stars = np.array([(100., 100., 3000.), (107., 100., 2000.),
                      (200., 200., 2500.)])
    found, _ = _image(stars).detect_stars(saturation_threshold=1e9)
    assert len(found) == 3


def test_detect_stars_in_empty_image():
    image = _image(np.empty((0, 3)))
    image.data[:] = 1.
    with pytest.raises(Exception, match='no star detected'):
        image.detect_stars()


def test_aperture_photometry(image, stars):
    result = image.aperture_photometry(stars[:, :2])
    for key in ('xcenter', 'ycenter', 'aperture_sum', 'background',
                'photometry', 'photometry_err', 'flux', 'flux_err'):
        assert key in result.colnames
    np.testing.assert_allclose(np.array(result['xcenter']), stars[:, 0])
    flux = stars[:, 2] * 2 * np.pi * SIGMA**2
    np.testing.assert_allclose(
        np.array(result['photometry']), flux, rtol=0.01, atol=200.)
    np.testing.assert_allclose(
        np.array(result['flux']), np.array(result['photometry']) / 10.)


@pytest.mark.parametrize('fast, precision', [(False, 0.05), (True, 1.)])
def test_photutils_fit_stars(image, stars, fast, precision):
    """Centroids. Stars near the border are not fitted."""
    fit = orb.utils.astrometry.photutils_fit_stars(
        image, image.pix2world(stars[:, :2]), fwhm=image.pix2arc(FWHM),
        fast=fast)
    dist = np.hypot(fit.x - stars[:, 0], fit.y - stars[:, 1])
    assert np.sum(~np.isnan(dist)) > 15
    assert np.nanmax(dist) < precision


@pytest.mark.parametrize('compute_distortion', [False, True])
def test_register(image, stars, compute_distortion):
    """The shift of the image is recovered"""
    shifted = _image(stars, dx=3., dy=-2.)
    radec = image.pix2world(stars[:, :2])
    shifted.query_gaia = lambda **kwargs: pandas.DataFrame({
        'Epoch': 2016., 'ra': radec[:, 0], 'dec': radec[:, 1],
        'pmRA': 0., 'pmDE': 0.})
    shifted.register(max_stars_detect=30, xyrange=(8, 2), rrange=(0.5, 0.1),
                     nsteps=3, compute_distortion=compute_distortion,
                     sip_order=2)
    np.testing.assert_allclose(
        shifted.world2pix(radec), stars[:, :2] + [3., -2.], atol=0.1)


def test_alignment(image, stars):
    """The alignment parameters are recovered and the transformed image is
    aligned with the second one."""
    shifted = _image(stars, dx=2., dy=-3.)
    params = image.compute_alignment_parameters(
        shifted, np.linspace(-4, 4, 9), np.linspace(-0.2, 0.2, 5))
    np.testing.assert_allclose(params['coeffs'][:3], [2., -3., 0.], atol=0.02)
    difference = image.transform(params).data - shifted.data
    assert np.nanstd(difference[20:-20, 20:-20]) < 6. # noise of 2 images


def test_panstarrs_photometry(image, stars):
    """Stars are associated with those of the catalogue"""
    radec = image.pix2world(stars[::-1, :2])
    catalogue = {'{}mag'.format(band): np.arange(len(stars), dtype=float)
                 for band in 'grizy'}
    catalogue.update(ra=radec[:, 0], dec=radec[:, 1])
    image = image.copy()
    image.params.reset('step_nb', 100)
    image.query_vizier = lambda **kwargs: pandas.DataFrame(catalogue)
    result = image.compute_panstarrs_photometry(
        star_number=20, calibrated=True)
    assert len(result) == 20
    assert np.max(result['xmatch_radius']) < 0.1
    index = result['PS1_g'].values.astype(int)
    np.testing.assert_allclose(
        result['x'].values, stars[::-1, 0][index], atol=0.1)


# ------------------------------------------------- import and export of cubes
CUBE_PARAMS = dict(
    step=2943., order=8, filter_name='SN3', exposure_time=10., step_nb=4,
    zpd_index=1, camera=1, binning=1, target_ra=10., target_dec=41.,
    target_x=15., target_y=15., object_name='SIMU')


def _export(tmp_path, images, first_line=None, header=None):
    paths = list()
    for i, image in enumerate(images):
        paths.append(str(tmp_path / 'image{}.fits'.format(i)))
        pyfits.writeto(paths[-1], image.T.astype(np.float32), header)
    list_path = tmp_path / 'images.list'
    list_path.write_text('\n'.join(
        ([first_line] if first_line is not None else []) + paths))
    cube = orb.cube.FDCube(str(list_path), instrument='sitelle')
    path = str(tmp_path / 'cube.hdf5')
    cube.export(path, params=dict(CUBE_PARAMS))
    return cube, path


def test_image_list(tmp_path, rng):
    """List of FITS images to HDF5 cube, then to a FITS cube"""
    images = rng.normal(100., 5., (4, 30, 30))
    cube, path = _export(tmp_path, images)
    np.testing.assert_allclose(
        cube[2:9, 5:8, 0:3], np.moveaxis(images, 0, 2)[2:9, 5:8, 0:3],
        rtol=1e-6)
    exported = orb.cube.HDFCube(path)
    np.testing.assert_allclose(
        exported[:, :, :], np.moveaxis(images, 0, 2), rtol=1e-6)
    assert exported.get_resized_data(15, 15).shape == (15, 15, 4)

    fits_path = str(tmp_path / 'cube.fits')
    exported.to_fits(fits_path)
    data = pyfits.getdata(fits_path)
    assert data.dtype.kind == 'f' and data.dtype.itemsize == 4
    np.testing.assert_allclose(data.transpose((2, 1, 0)), exported[:, :, :])


def test_sitelle_image_list(tmp_path, rng):
    """The bias of each amplifier of a SITELLE image is removed"""
    signal = rng.uniform(10., 20., (4, 100, 100))
    images = np.full((4, 120, 100), 1000.)
    header = pyfits.Header()
    header['DSEC1'] = '[11:110,1:100]'
    sections = {'A': ('11:60', '1:10', '1:50'), 'B': ('61:110', '111:120', '1:50'),
                'C': ('11:60', '1:10', '51:100'), 'D': ('61:110', '111:120', '51:100')}
    for amp, (data_x, bias_x, y) in sections.items():
        header['DSEC' + amp] = '[{},{}]'.format(data_x, y)
        header['BSEC' + amp] = '[{},{}]'.format(bias_x, y)
    images[:, :, 50:] += 100.
    images[:, 10:110, :] += signal
    _, path = _export(tmp_path, images, first_line='# sitelle 1', header=header)
    np.testing.assert_allclose(
        orb.cube.HDFCube(path)[:, :, :], np.moveaxis(signal, 0, 2), atol=1e-3)
