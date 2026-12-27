"""Tests of orb.fft (interferogram, spectrum and phase classes), orb.sim and
orb.photometry."""
import os

import numpy as np
import pytest
import gvar

import orb.core
import orb.fft
import orb.sim
import orb.photometry
import orb.utils.spectrum as us


def _sim_interferogram(step_nb=400, background=True):
    """Noiseless simulated SN3 interferogram (see docs: clean example)."""
    sim = orb.sim.Interferogram(step_nb, params='SN3')
    sim.add_line('Halpha', flux=2)
    sim.add_line('[NII]6584', flux=0.6, vel=100, sigma=20)
    sim.add_line('[NII]6548', flux=0.2, vel=100)
    if background:
        sim.add_background(level=0.5)
    return sim.get_interferogram()


# ------------------------------------------------------------ Interferogram
def test_sim_interferogram(ref):
    interf = _sim_interferogram()
    assert isinstance(interf, orb.fft.Interferogram)
    assert interf.dimx == 400 and interf.params.zpd_index == 80
    ref.check('data', interf.data, rtol=1e-6)
    ref.check('opd_axis', interf.axis.data)
    assert interf.is_right_sided()  # the ZPD is on the left side


def test_sim_interferogram_jitter(ref):
    sim = orb.sim.Interferogram(200, params='SN3')
    sim.add_line('Halpha', flux=1, jitter=20.)
    ref.check('data', sim.get_interferogram().data, rtol=1e-6)


def test_interferogram_operations(ref):
    interf = _sim_interferogram()
    sub = interf.copy()
    sub.subtract_mean()
    np.testing.assert_allclose(float(np.mean(sub.data)), 0., atol=1e-5)
    for window in ('1.5', '2.0', 'learner95'):
        apod = interf.copy()
        apod.apodize(window, inplace=True)
        ref.check('apodize_' + window, apod.data, rtol=1e-6)
    symm = interf.symmetric()
    assert symm.dimx == 2 * interf.params.zpd_index - 1
    ref.check('symmetric', symm.data, rtol=1e-6)
    ramp = interf.multiply_by_mertz_ramp()
    ref.check('mertz_ramp', ramp.data, rtol=1e-6)
    cropped = interf.crop(10, 390)
    assert cropped.dimx == 380 and cropped.params.zpd_index == 70
    with pytest.raises(Exception):
        interf.crop(100, 390)  # ZPD not in the interferogram anymore


def test_interferogram_transform(ref):
    interf = _sim_interferogram()
    spectrum = interf.transform()
    assert isinstance(spectrum, orb.fft.Spectrum)
    assert spectrum.dimx == interf.dimx
    assert np.iscomplexobj(spectrum.data)
    ref.check('transform', spectrum.data, rtol=1e-6)
    ref.check('axis', spectrum.axis.data)
    spectrum = interf.get_spectrum()
    ref.check('spectrum', spectrum.data, rtol=1e-6)
    ref.check('spectrum_nomertz', interf.get_spectrum(mertz=False).data,
              rtol=1e-6)
    # the brightest line is Halpha
    halpha = orb.core.Lines().get_line_cm1('Halpha')
    peak = spectrum.axis.data[np.argmax(np.abs(spectrum.data))]
    assert abs(peak - halpha) < 3.


def test_interferogram_degenerate():
    interf = _sim_interferogram()
    zeros = interf.copy()
    zeros.data = np.zeros_like(zeros.data)
    out = zeros.transform()
    assert np.all(out.data == 0)
    nans = interf.copy()
    nans.data[10] = np.nan
    assert np.all(np.isnan(nans.transform().data))


def test_interferogram_phase(ref):
    interf = _sim_interferogram()
    phase = interf.get_phase()
    assert isinstance(phase, orb.fft.Phase)
    ref.check('phase', phase.data, rtol=1e-5, atol=1e-6)
    fit = phase.polyfit(1)
    ref.check('polyfit', fit.data, rtol=1e-5, atol=1e-6)
    coeffs, errs = phase.polyfit(1, return_coeffs=True)
    ref.check('coeffs', np.array(coeffs, dtype=float), rtol=1e-4, atol=1e-6)
    sub = phase.subtract_low_order_poly(1)
    ref.check('subtracted', sub.data, rtol=1e-4, atol=1e-6)


# ------------------------------------------------------------ Spectrum
def test_spectrum_methods(ref):
    interf = _sim_interferogram()
    spectrum = interf.get_spectrum()
    ref.check('phase', spectrum.get_phase().data, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(spectrum.get_amplitude(), np.abs(spectrum.data))
    np.testing.assert_allclose(spectrum.get_real(), spectrum.data.real)
    np.testing.assert_allclose(spectrum.get_imag(), spectrum.data.imag)
    ref.check('fwhm', spectrum.get_fwhm())
    ref.check('apodized', spectrum.apodize(2.).data, rtol=1e-6)
    new_axis = orb.core.Axis(np.linspace(14700., 15300., 200))
    interp = spectrum.interpolate(new_axis)
    assert interp.dimx == 200
    ref.check('interpolated', interp.data, rtol=1e-6)
    shifted = spectrum.copy()
    shifted.zpd_shift(0.3)
    ref.check('zpd_shift', shifted.data, rtol=1e-6)
    corrected = spectrum.copy()
    corrected.correct_phase(interf.get_phase().polyfit(1))
    ref.check('phase_corrected', corrected.data, rtol=1e-5)


def test_spectrum_io(tmp_path):
    spectrum = _sim_interferogram().get_spectrum()
    path = str(tmp_path / 'spectrum.hdf5')
    spectrum.writeto(path)
    back = orb.fft.Spectrum(path)
    np.testing.assert_allclose(back.data, spectrum.data)
    np.testing.assert_allclose(back.axis.data, spectrum.axis.data)
    for key in ('step', 'order', 'zpd_index', 'calib_coeff'):
        assert back.params[key] == spectrum.params[key]


def test_real_spectrum_file(ref, docs_examples):
    """Spectra extracted from real SITELLE cubes (docs/examples)."""
    for name in ('m57_spectrum0.hdf5', 'm31_spectrum0.hdf5'):
        spectrum = orb.fft.Spectrum(os.path.join(docs_examples, name),
                                    filter_name='SN3')
        ref.check(name + '_data', spectrum.data[::10], rtol=1e-6)
        ref.check(name + '_axis', spectrum.axis.data[::10])
        ref.check(name + '_params', [
            spectrum.params.step, spectrum.params.order,
            spectrum.params.zpd_index, spectrum.params.calib_coeff])


# ------------------------------------------------------------ real interferogram
def _real_interferogram():
    interf = _sim_interferogram()
    data = np.array(interf.data, dtype=float) * 1e3 + 5e3
    return orb.fft.RealInterferogram(data, params=dict(interf.params))


def test_real_interferogram(ref):
    interf = _real_interferogram()
    assert interf.has_err()
    np.testing.assert_allclose(interf.err, np.sqrt(np.abs(interf.data)))
    ref.check('source_counts', interf.params.source_counts)
    spectrum = interf.get_spectrum()
    assert isinstance(spectrum, orb.fft.RealSpectrum)
    ref.check('spectrum', spectrum.data, rtol=1e-6)
    ref.check('spectrum_err', spectrum.err, rtol=1e-6)
    counts = spectrum.compute_counts_in_spectrum()  # gvar
    ref.check('counts', [gvar.mean(counts), gvar.sdev(counts)], rtol=1e-6)
    me = spectrum.compute_me()
    ref.check('me', [gvar.mean(me), gvar.sdev(me)], rtol=1e-6)
    combined = interf.combine(_real_interferogram())
    ref.check('combined', combined.data, rtol=1e-6)
    ref.check('combined_err', combined.err, rtol=1e-6)
    sky = _real_interferogram()
    sub = interf.subtract_sky(sky)
    np.testing.assert_allclose(np.array(sub.data, dtype=float), 0., atol=1e-6)
    ref.check('transmission', interf.compute_transmission(sky).data, rtol=1e-6)


def test_real_spectrum_subtract_sky(ref):
    spectrum = _real_interferogram().get_spectrum()
    sky = _real_interferogram().get_spectrum()
    sub = spectrum.subtract_sky(sky)
    np.testing.assert_allclose(np.abs(sub.data), 0., atol=1e-6)
    ref.check('err', sub.err, rtol=1e-6)


# ------------------------------------------------------------ orb.sim
SIM_LINES = ['Halpha', '[NII]6548', '[NII]6584', '[SII]6717', '[SII]6731']
SIM_FLUXES = np.array([1, 1.2 / 3., 1.2, 0.1, 0.1]) * 7e-16


def _source_spectrum():
    """Adapted from docs/examples/simu.ipynb (the axis of SourceSpectrum
    is now in cm-1)."""
    axis = np.linspace(14000., 16000., 30000)
    sim = orb.sim.SourceSpectrum(np.full_like(axis, 1e-19), axis)
    sim.add_line(SIM_LINES, SIM_FLUXES)
    return sim


def test_source_spectrum(ref, check_fit):
    """docs/examples/simu.ipynb: simulation of an observation and fit."""
    params = {'instrument': 'sitelle', 'filter_name': 'SN3',
              'exposure_time': 15, 'step_nb': 593, 'airmass': 1}
    sim = _source_spectrum()
    ref.check('source', sim.data[::50], rtol=1e-6)
    interf = sim.get_interferogram(dict(params), theta=12)
    assert isinstance(interf, orb.fft.Interferogram)
    assert interf.dimx == 593
    assert np.count_nonzero(interf.data) > 0
    ref.check('interferogram', interf.data, rtol=1e-6)
    spectrum = interf.get_spectrum()
    ref.check('spectrum', spectrum.data, rtol=1e-6)
    # calibration (counts -> erg/cm2/s/A)
    photom = orb.photometry.Photometry('SN3', 0, airmass=1)
    flambda = photom.compute_flambda(spectrum.axis, modulated=True)
    ref.check('flambda', flambda.data, rtol=1e-6)
    calibrated = spectrum.copy()
    calibrated.data /= params['step_nb'] * params['exposure_time']
    calibrated = calibrated.math('multiply', flambda)
    fit = calibrated.fit(SIM_LINES, fmodel='sinc', pos_def=('1',) * 5)
    check_fit(fit)
    # the flux ratios are recovered (the absolute flux is not: to be checked)
    np.testing.assert_allclose(fit['flux'] / fit['flux'][0],
                               SIM_FLUXES / SIM_FLUXES[0], rtol=0.05)


def test_source_spectrum_noise(ref):
    params = {'instrument': 'sitelle', 'filter_name': 'SN3',
              'exposure_time': 15, 'step_nb': 200, 'airmass': 1}
    sim = _source_spectrum()
    np.random.seed(3)
    interf = sim.get_interferogram(dict(params), noiseless=False)
    noiseless = sim.get_interferogram(dict(params))
    resid = np.array(interf.data - noiseless.data, dtype=float)
    # poisson noise
    np.testing.assert_allclose(
        np.std(resid), np.sqrt(np.mean(np.array(noiseless.data, dtype=float))),
        rtol=0.2)
    ref.check('noiseless', noiseless.data, rtol=1e-6)


def test_source_spectrum_options(ref):
    params = {'instrument': 'sitelle', 'filter_name': 'SN3',
              'exposure_time': 15, 'step_nb': 200, 'airmass': 1.3}
    sim = _source_spectrum()
    sim.add_line('Halpha', 1e-15, vel=[300.], sigma=[40.])
    for key, kwargs in (('jitter', dict(opd_jitter=10., wf_error=1 / 30.)),
                        ('me_factor', dict(me_factor=1.5)),
                        ('binning', dict(binning=2, camera=1))):
        interf = sim.get_interferogram(dict(params), **kwargs)
        ref.check(key, interf.data, rtol=1e-6)


def test_simulate_instrument(ref):
    np.random.seed(5)
    out = orb.sim.simulate_instrument(
        ['Halpha', '[NII]6584'], np.array([1e-15, 3e-16]), 'sitelle', 'SN3',
        3600. * 2, 300)
    fit_pure, fit_instrum, spec_pure, spec_instrum, int_pure, int_instrum = out
    ref.check('pure_flux', fit_pure['flux'], rtol=1e-4)
    ref.check('pure_velocity', fit_pure['velocity'], rtol=1e-4, atol=1e-3)
    ref.check('interf_pure', int_pure.data, rtol=1e-6)
    ref.check('spectrum_pure', spec_pure.data, rtol=1e-6)
    # noisy simulation: the fitted flux is compatible with the pure one
    np.testing.assert_allclose(fit_instrum['flux'], fit_pure['flux'], rtol=0.2)


def test_sim_spectrum(ref):
    sim = orb.sim.Spectrum(300, 'SN3')
    sim.add_component(['Halpha', '[NII]6584'], [1., 0.3], sigma=30, vel=50)
    spectrum = sim.get_spectrum()
    assert isinstance(spectrum, orb.fft.Spectrum)
    ref.check('data', spectrum.data, rtol=1e-6)
    ref.check('axis', spectrum.axis.data)


def test_sky_model(ref):
    sky = orb.sim.SkyModel()
    cm1_axis = us.create_cm1_axis(300, 2943., 8, corr=1.0375).astype(float)
    spectrum = sky.get_spectrum(cm1_axis)
    ref.check('sky', np.array(getattr(spectrum, 'data', spectrum), dtype=float),
              rtol=1e-6)


# ------------------------------------------------------------ orb.photometry
@pytest.mark.parametrize('filter_name', ['SN1', 'SN2', 'SN3', 'C1', 'C2', 'C3', 'C4'])
def test_photometry(ref, filter_name):
    photom = orb.photometry.Photometry(filter_name, 1, airmass=1.2)
    for tterm in photom.transmission_terms:
        ref.check('trans_' + tterm, photom.get_transmission(tterm).data[::20],
                  rtol=1e-6)
    ref.check('unmodulated', photom.get_unmodulated_transmission().data[::20],
              rtol=1e-6)
    ref.check('modulated', photom.get_modulated_transmission().data[::20],
              rtol=1e-6)
    ref.check('qe', photom.get_qe().data[::20], rtol=1e-6)
    ref.check('gain', photom.get_ccd_gain())
    ref.check('me', photom.get_modulation_efficiency().data[::20], rtol=1e-6)
    ref.check('me_jitter', photom.get_modulation_efficiency(
        opd_jitter=10., wf_error=1 / 30.).data[::20], rtol=1e-6)
    axis = photom.cm1_axis
    ref.check('flambda', photom.compute_flambda(axis).data[::20], rtol=1e-6)
    ref.check('flambda_modulated', photom.compute_flambda(
        axis, modulated=True).data[::20], rtol=1e-6)
    flux = orb.core.Cm1Vector1d(
        np.full(axis.dimx, 1e-16), axis=axis.data,
        params=dict(filter_name=filter_name))
    ref.check('counts', photom.flux2counts(flux).data[::20], rtol=1e-6)


@pytest.mark.parametrize('camera', [0, 1, 2])
def test_photometry_cameras(ref, camera):
    photom = orb.photometry.Photometry('SN3', camera, airmass=1.)
    ref.check('qe', photom.get_qe().data[::20], rtol=1e-6)
    ref.check('flambda', photom.compute_flambda(photom.cm1_axis).data[::20],
              rtol=1e-6)


@pytest.mark.parametrize('name', ['GD71', 'HZ21', 'BD+284211', 'FEIGE34'])
def test_standard(ref, name):
    std = orb.photometry.Standard(name, instrument='sitelle')
    cm1_axis = orb.core.Axis(us.create_cm1_axis(300, 2943., 8, corr=1.0375))
    spectrum = std.get_spectrum('SN3', cm1_axis)
    ref.check('spectrum', spectrum.data[::10], rtol=1e-6)
    flux = std.simulate_measured_flux('SN3', cm1_axis)
    ref.check('measured_flux', np.array(getattr(flux, 'data', flux), dtype=float),
              rtol=1e-6)


def test_inverse_transform():
    """The lines of a real spectrum are cosines centered on the ZPD."""
    step_nb, zpd_index, channel = 200, 50, 80
    params = dict(step=2943, order=8, filter_name='SN3', calib_coeff=1.03,
                  calib_coeff_orig=1.03, zpd_index=zpd_index, nm_laser=543.5,
                  instrument='sitelle', wavenumber=True, exposure_time=10.,
                  step_nb=step_nb, apodization=1.)
    data = np.zeros(step_nb, dtype=complex)
    data[channel] = 1.
    axis = orb.utils.spectrum.create_cm1_axis(step_nb, 2943, 8, corr=1.03)
    spectrum = orb.fft.Spectrum(data, axis=axis.astype(float), params=params)
    interf = spectrum.inverse_transform().data
    opd = np.arange(step_nb) - zpd_index
    np.testing.assert_allclose(
        interf, np.cos(np.pi * channel * opd / step_nb) / step_nb, atol=1e-12)
    spectrum.data[channel] = 1j
    with pytest.raises(NotImplementedError):
        spectrum.inverse_transform()
