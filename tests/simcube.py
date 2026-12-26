"""Synthetic SITELLE cubes used by the tests and the benchmarks.

The real cubes are much too large to be shipped with the code (a few
tens of Gb each). These small cubes are built with the modelling
functions of ORB itself so that they can be opened, like any real
cube, with orb.cube.SpectralCube and orcs.process.SpectralCube.

The random numbers are drawn with the legacy numpy generator
(np.random.RandomState), the stream of which is guaranteed to be the
same for all the versions of numpy.

This file is shared, as is, by the tests of orb, orbs and orcs.
"""
import numpy as np

import orb.core
import orb.cube
import orb.fft
import orb.fit
import orb.utils.astrometry
import orb.utils.spectrum

#: Emission lines of the synthetic spectral cube (SN3 filter)
LINES = ('[NII]6548', 'Halpha', '[NII]6584', '[SII]6717', '[SII]6731')

#: Relative amplitude of the lines
AMPS = (0.1, 1., 0.3, 0.12, 0.09)

#: Broadening of the lines in km/s
SIGMA = 15.

#: Standard deviation of the noise on the real and the imaginary
#: parts of the spectra
NOISE = 1.


def get_truth(nx=24, ny=20):
    """Return the maps used to build the synthetic spectral cube.

    :return: a dict of maps: velocity (vel, km/s), amplitude of Halpha
      (flux), incident angle (theta, degrees) and calibration
      coefficient (corr).
    """
    X, Y = np.mgrid[0:nx, 0:ny].astype(float)
    theta = 15.5 + 0.02 * (X - nx / 2.) + 0.01 * (Y - ny / 2.)
    return dict(
        vel=50. + 4. * (X - nx / 2.) - 2. * (Y - ny / 2.),
        flux=100. * np.exp(-((X - nx / 2.)**2 + (Y - ny / 2.)**2)
                           / (2 * 6.**2)) + 20.,
        theta=theta,
        corr=orb.utils.spectrum.theta2corr(theta))


def make_spectral_cube(path, nx=24, ny=20, step_nb=400, seed=0,
                       filter_name='SN3', calibrated=True):
    """Write a small synthetic spectral cube (level 3 HDF5 cube).

    Each pixel contains the same five emission lines (sincgauss
    profile) with a velocity gradient along x and y, a gaussian blob
    of flux, a realistic gradient of the incident angle (i.e. of the
    wavenumber calibration) and a gaussian noise.

    The cube is built the way ORBS builds its output: the spectrum of
    each pixel is first computed on its own axis (which depends on
    the incident angle) and then, if calibrated is True, interpolated
    on the axis of the center of the field.

    :param path: Path to the output HDF5 file.

    :param nx: Size along x.

    :param ny: Size along y.

    :param step_nb: Number of steps (size along z).

    :param seed: Seed of the random generator.

    :param filter_name: Name of the filter.

    :param calibrated: If True the cube is calibrated in wavenumber
      like the cubes produced by ORBS. If False each pixel keeps its
      own axis.

    :return: the truth maps (see get_truth()).
    """
    rng = np.random.RandomState(seed)
    tools = orb.core.Tools(instrument='sitelle')
    ff = orb.core.FilterFile(filter_name)
    step, order = float(ff.params.step), int(ff.params.order)
    zpd = step_nb // 5
    nm_laser = float(tools.config['CALIB_NM_LASER'])

    truth = get_truth(nx, ny)
    lines_cm1 = orb.core.Lines().get_line_cm1(list(LINES))
    amps = np.array(AMPS)

    params = dict(step=step, order=order, filter_name=filter_name,
                  exposure_time=10., step_nb=step_nb, zpd_index=zpd,
                  object_name='SIMU', project_name='SIMU_' + filter_name,
                  nm_laser=nm_laser, apodization=1.,
                  target_ra=10.68, target_dec=41.27,
                  target_x=nx / 2., target_y=ny / 2.,
                  wcs_rotation=12., camera=0, binning=1)

    axis_corr = float(truth['corr'][nx // 2, ny // 2])
    base_axis = orb.core.Axis(orb.utils.spectrum.create_cm1_axis(
        step_nb, step, order, corr=axis_corr).astype(float))

    # the noise is added before the interpolation on the base axis:
    # complex data is interpolated by zero-padding in the Fourier
    # space (pure real data would be linearly interpolated).
    noise = (rng.standard_normal((nx, ny, step_nb)) * NOISE
             + 1j * rng.standard_normal((nx, ny, step_nb)) * NOISE)

    data = np.empty((nx, ny, step_nb), dtype=np.complex64)
    for i in range(nx):
        for j in range(ny):
            iaxis, sp = orb.fit.create_cm1_lines_model_raw(
                lines_cm1, amps * truth['flux'][i, j], step, order,
                step_nb, truth['corr'][i, j], zpd,
                vel=truth['vel'][i, j], sigma=SIGMA, fmodel='sincgauss')
            sp = sp.astype(complex) + noise[i, j, :]
            if calibrated:
                sp = orb.fft.Spectrum(
                    sp, axis=iaxis.astype(float), params=params).interpolate(
                        base_axis, quality=30).data
            data[i, j, :] = sp

    cube = orb.cube.RWHDFCube(
        path, shape=(nx, ny, step_nb), instrument='sitelle', reset=True,
        dtype=np.complex64, params=params)
    cube[:, :, :] = data
    cube.set_calibration_laser_map(nm_laser * truth['corr'])
    cube.set_deep_frame(truth['flux'] * step_nb * 5.)
    # WCS keywords, as written by ORBS after the registration
    scale = (float(tools.config['FIELD_OF_VIEW_1']) * 60.
             / max(float(tools.config['CAM1_DETECTOR_SIZE_X']),
                   float(tools.config['CAM1_DETECTOR_SIZE_Y'])) / 3600.)
    wcs = orb.utils.astrometry.create_wcs(
        params['target_x'], params['target_y'], scale, scale,
        params['target_ra'], params['target_dec'], params['wcs_rotation'])
    cube.set_params(dict(wcs.to_header(relax=True)))
    if calibrated:
        cube.set_param('wavenumber_calibration', True)
        cube.set_param('wavetype', 'WAVENUMBER')
        cube.set_param('axis_corr', axis_corr)
    del cube
    return truth
