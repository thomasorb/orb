"""Tests of the fitting engine (orb.fit) and of the fit methods of
orb.fft.Spectrum.

The fit of emission lines is the heart of ORCS: these tests fix the results
of the fits (parameters, uncertainties, chi2) for all the models and all the
ways to constrain the parameters. Most of the cases come from the examples of
the documentation of ORCS (docs/*.ipynb).

.. note:: The reference values fix the *present* behaviour of the code. They
  are not a statement on the correctness of the uncertainties.
"""
import os

import numpy as np
import pytest
import gvar

import orb.core
import orb.fit
import orb.fft
import orb.sim
import orb.utils.fitmodel
import orb.utils.spectrum as us

LINES = ['Halpha', '[NII]6548', '[NII]6584', '[SII]6717', '[SII]6731']
AMP = np.array([1., 0.1, 0.3, 0.1, 0.1])

# raw observation parameters (docs: model + fit examples)
STEP = 2943
ORDER = 8
STEP_NB = 840
AXIS_CORR = 1.0374712062298759
ZPD_INDEX = 168
NM_LASER = 543.5


def _sim_spectrum(step_nb=500, vel=50., sigma=20., noise=0.02, seed=1,
                  lines=LINES, amp=AMP, components=None):
    """Simulated SN3 spectrum (as in docs/fitting_notes.ipynb)."""
    rng = np.random.RandomState(seed)
    ss = orb.sim.Spectrum(step_nb, 'SN3')
    if components is None:
        components = [(1., vel, sigma)]
    for ratio, ivel, isigma in components:
        ss.add_component(lines, np.array(amp) * ratio, sigma=isigma, vel=ivel)
    spectrum = ss.get_spectrum()
    spectrum.data += rng.standard_normal(size=spectrum.data.size) * noise
    return spectrum


def _raw_model(vels, sigmas, noise=0.02, seed=1):
    """Raw model of Halpha components (docs: model+fit examples)."""
    rng = np.random.RandomState(seed)
    halpha_cm1 = orb.core.Lines().get_line_cm1('Halpha')
    spectrum = None
    for ivel, isigma in zip(vels, sigmas):
        axis, ispec = orb.fit.create_cm1_lines_model_raw(
            [halpha_cm1], [1], STEP, ORDER, STEP_NB, AXIS_CORR,
            zpd_index=ZPD_INDEX, fmodel='sincgauss', sigma=isigma, vel=ivel)
        spectrum = ispec if spectrum is None else spectrum + ispec
    spectrum = spectrum + rng.standard_normal(spectrum.shape) * noise
    return halpha_cm1, axis, spectrum


# ------------------------------------------------------------ models
@pytest.mark.parametrize('fmodel', ['sinc', 'gaussian', 'sincgauss',
                                    'sincgaussphased'])
def test_create_cm1_lines_model_raw(ref, fmodel):
    lines_cm1 = orb.core.Lines().get_line_cm1(LINES[:3])
    axis, spectrum = orb.fit.create_cm1_lines_model_raw(
        lines_cm1, AMP[:3], STEP, ORDER, 300, AXIS_CORR, 60,
        vel=120., sigma=35., alpha=0.2, fmodel=fmodel)
    np.testing.assert_allclose(
        axis, us.create_cm1_axis(300, STEP, ORDER, corr=AXIS_CORR))
    ref.check('spectrum', spectrum, rtol=1e-6)


def test_create_cm1_lines_model(ref):
    lines_cm1 = orb.core.Lines().get_line_cm1(LINES[:3])
    spectrum = orb.fit.create_cm1_lines_model(
        lines_cm1, AMP[:3], STEP, ORDER, 3000., 15.5, vel=120., sigma=35.)
    ref.check('spectrum', spectrum, rtol=1e-6)


# ------------------------------------------------------------ Spectrum.fit
@pytest.mark.parametrize('fmodel', ['sinc', 'gaussian', 'sincgauss'])
def test_fit_models(check_fit, fmodel):
    """One velocity group, the 5 lines of SN3."""
    spectrum = _sim_spectrum()
    kwargs = dict()
    if fmodel == 'sincgauss':
        kwargs = dict(sigma_def='1', sigma_cov=15.)
    fit = spectrum.fit(LINES, fmodel=fmodel, pos_def='1', pos_cov=40., **kwargs)
    # the input velocity is recovered
    np.testing.assert_allclose(fit['velocity'], 50., atol=3.)
    if fmodel == 'sincgauss':
        np.testing.assert_allclose(fit['broadening'], 20., atol=4.)
    check_fit(fit)


def test_fit_recovers_parameters():
    """With a very low noise the input parameters are recovered."""
    spectrum = _sim_spectrum(noise=1e-4)
    fit = spectrum.fit(LINES, fmodel='sincgauss', pos_def='1', pos_cov=40.,
                       sigma_def='1', sigma_cov=15.)
    amp = fit['lines_params'][:, 1]
    np.testing.assert_allclose(amp / amp[0], AMP, rtol=0.01)
    np.testing.assert_allclose(fit['velocity'], 50., atol=0.2)
    np.testing.assert_allclose(fit['broadening'], 20., atol=0.5)


@pytest.mark.parametrize('case', [
    dict(pos_def='1', pos_cov=40.),
    dict(pos_def=['1', '2', '1', '3', '3'], pos_cov=[40., 45., 55.]),
    dict(pos_def='free'),
    dict(pos_def='fixed'),
    dict(pos_def='1', pos_cov=40., fwhm_def='1'),
    dict(pos_def='1', pos_cov=40., fwhm_def='free'),
    dict(pos_def='1', pos_cov=40., amp_def=['1', '2', '2', '3', '4'],
         amp_guess=[1, 1, 2.985, 1, 1]),
    dict(pos_def='1', pos_cov=40., poly_order=2),
    dict(pos_def='1', pos_cov=40., nofilter=False),
    dict(pos_def='1', pos_cov=40., signal_range=[14800., 15350.]),
    dict(pos_def='1', pos_cov=40., nogvar=True),
], ids=['pos_cov', 'pos_groups', 'pos_free', 'pos_fixed', 'fwhm_cov',
        'fwhm_free', 'amp_ratio', 'poly2', 'filter', 'signal_range',
        'nogvar'])
def test_fit_constraints(check_fit, case):
    spectrum = _sim_spectrum()
    fit = spectrum.fit(LINES, fmodel='sinc', **case)
    # The filter function is interpolated linearly between the
    # channels and the best shift falls here exactly on a channel,
    # where its derivative is not continuous: the uncertainties depend
    # on the side on which the fit has converged.
    err_rtol = 0.5 if case.get('nofilter') is False else 2e-2
    check_fit(fit, err_rtol=err_rtol)


def test_fit_max_iter():
    """A fit which has not converged after max_iter iterations fails: an
    empty list is returned."""
    spectrum = _sim_spectrum()
    assert spectrum.fit(LINES, fmodel='sinc', pos_def='1', pos_cov=40.,
                        max_iter=3) == []
    fit = spectrum.fit(LINES, fmodel='sinc', pos_def='1', pos_cov=40.,
                       max_iter=100)
    assert fit['iter_nb'] <= 100


@pytest.mark.parametrize('case', [
    dict(sigma_def='1', sigma_cov=15.),
    dict(sigma_def=['1', '2', '1', '3', '3'], sigma_cov=[15., 15., 15.]),
    dict(sigma_def='free', sigma_guess=[15.] * 5),
    dict(sigma_def='fixed', sigma_guess=[20.] * 5),
    dict(sigma_def='1', sigma_cov=15., amp_def=['1', '2', '2', '3', '4'],
         amp_guess=[1, 1, 2.985, 1, 1]),
], ids=['sigma_cov', 'sigma_groups', 'sigma_free', 'sigma_fixed', 'amp_ratio'])
def test_fit_sincgauss_constraints(check_fit, case):
    # low noise: the broadening of the faint lines must be well constrained
    # (near sigma=0 the minimum is degenerate and not reproducible)
    spectrum = _sim_spectrum(noise=0.004)
    fit = spectrum.fit(LINES, fmodel='sincgauss', pos_def='1', pos_cov=40.,
                       **case)
    check_fit(fit)


def test_fit_two_components(check_fit, ref):
    """docs/fitting_notes.ipynb: one versus two components, BIC."""
    sigma, vel_diff = 100., 275.
    spectrum = _sim_spectrum(
        step_nb=850, noise=0.1, components=[(1., 0., sigma), (0.5, vel_diff, sigma)])
    fit1 = spectrum.fit(
        LINES, fmodel='sincgauss', pos_def='1', pos_cov=0, sigma_def='1',
        sigma_cov=sigma, amp_def=['1', '2', '2', '3', '4'],
        amp_guess=[1, 1, 2.985, 1, 1])
    check_fit(fit1, prefix='1comp_')
    fit2 = spectrum.fit(
        LINES + LINES, fmodel='sincgauss',
        pos_def=['1'] * 5 + ['2'] * 5, pos_cov=[0, vel_diff],
        sigma_def=['1'] * 5 + ['2'] * 5, sigma_cov=[sigma, sigma],
        amp_def=['1', '2', '2', '3', '4', '5', '6', '6', '7', '8'],
        amp_guess=[1, 1, 2.985, 1, 1, 1, 1, 2.985, 1, 1])
    check_fit(fit2, prefix='2comp_')
    np.testing.assert_allclose(
        [fit2['velocity'][0], fit2['velocity'][5]], [0., vel_diff], atol=25.)


def test_fit_bayesian(check_fit):
    """docs/script_example_model+fit_2_lines_bayes.ipynb: gvar priors."""
    vels, sigmas, snr = (50., 10.), (15., 30.), 22.
    halpha_cm1, axis, spectrum = _raw_model(vels, sigmas, noise=1. / snr)
    theta = us.corr2theta(AXIS_CORR)
    fit = orb.fit.fit_lines_in_spectrum(
        spectrum, [halpha_cm1, halpha_cm1], STEP, ORDER, NM_LASER, theta,
        ZPD_INDEX, wavenumber=True, apodization=1, fmodel='sincgauss',
        pos_def=['1', '2'],
        pos_cov=[gvar.gvar(vels[0] + 3, 10), gvar.gvar(vels[1] - 3, 10)],
        sigma_def='free',
        sigma_guess=[gvar.gvar(sigmas[0] + 3, 10), gvar.gvar(sigmas[1] - 3, 10)])
    check_fit(fit)
    assert np.all(np.isfinite(fit['velocity_err']))
    np.testing.assert_allclose(fit['velocity'], vels, atol=15.)


def test_fit_lines_in_spectrum_one_line(check_fit):
    """docs/script_example_model+fit_1_line.ipynb"""
    halpha_cm1, axis, spectrum = _raw_model((250.,), (15.,), noise=0.02)
    theta = us.corr2theta(AXIS_CORR)
    fit = orb.fit.fit_lines_in_spectrum(
        spectrum, [halpha_cm1], STEP, ORDER, NM_LASER, theta, ZPD_INDEX,
        wavenumber=True, apodization=1, fmodel='sincgauss', pos_def=['1'],
        pos_cov=250., sigma_guess=15.)
    np.testing.assert_allclose(fit['velocity'], 250., atol=2.)
    np.testing.assert_allclose(fit['broadening'], 15., atol=4.)
    check_fit(fit)


def test_fit_lines_in_spectrum_two_lines(check_fit):
    """docs/script_example_model+fit_2_lines.ipynb"""
    vels, sigmas = (250., 10.), (15., 30.)
    halpha_cm1, axis, spectrum = _raw_model(vels, sigmas, noise=0.02)
    theta = us.corr2theta(AXIS_CORR)
    fit = orb.fit.fit_lines_in_spectrum(
        spectrum, [halpha_cm1, halpha_cm1], STEP, ORDER, NM_LASER, theta,
        ZPD_INDEX, wavenumber=True, apodization=1, fmodel='sincgauss',
        pos_def=['1', '2'], pos_cov=list(vels), sigma_guess=list(sigmas))
    np.testing.assert_allclose(fit['velocity'], vels, atol=3.)
    check_fit(fit)


@pytest.mark.parametrize('ratio', [0.1, 0.3, 0.5])
def test_fit_lines_in_vector(check_fit, ratio):
    """docs/script_example_sincgauss_vs_2_sinc.ipynb"""
    x = np.arange(1000, dtype=float)
    dx, fwhm = 500., 60.
    sigma = ratio * fwhm
    data = (us.sinc1d(x, 0, 0.5, dx + sigma, fwhm)
            + us.sinc1d(x, 0, 0.5, dx - sigma, fwhm))
    fit = orb.fit.fit_lines_in_vector(
        data, [dx], fwhm, fmodel='sincgauss', sigma_guess=sigma, ratio=0.25)
    check_fit(fit)


@pytest.mark.parametrize('fmodel', ['sinc', 'gaussian'])
def test_fit_lines_in_vector_noisy(check_fit, rng, fmodel):
    x = np.arange(300, dtype=float)
    func = us.sinc1d if fmodel == 'sinc' else us.gaussian1d
    data = (func(x, 1., 5., 100.3, 6.) + func(x, 0., 2., 180.6, 6.)
            + rng.standard_normal(300) * 0.05)
    fit = orb.fit.fit_lines_in_vector(
        data, [100., 181.], 6., fmodel=fmodel, pos_def='free',
        fwhm_def='1', poly_order=0, ratio=0.25)
    np.testing.assert_allclose(fit['lines_params'][:, 2], [100.3, 180.6],
                               atol=0.15)
    np.testing.assert_allclose(fit['lines_params'][:, 1], [5., 2.], rtol=0.03)
    check_fit(fit)


# ------------------------------------------------------------ real spectra
@pytest.mark.parametrize('name,kwargs', [
    ('m57_spectrum0.hdf5', dict()),
    ('m31_spectrum0.hdf5', dict(nofilter=False, pos_cov=(-500,))),
])
def test_fit_real_spectrum(check_fit, docs_examples, name, kwargs):
    """docs/examples/simu.ipynb (ORB): fit of real SITELLE spectra."""
    # the filter name stored in the file is an absolute path
    spectrum = orb.fft.Spectrum(os.path.join(docs_examples, name),
                                filter_name='SN3')
    fit = spectrum.fit(LINES, fmodel='sinc', pos_def=('1',) * 5, **kwargs)
    check_fit(fit)


def test_fit_real_spectrum_sincgauss(check_fit, docs_examples):
    spectrum = orb.fft.Spectrum(os.path.join(docs_examples, 'm57_spectrum0.hdf5'))
    fit = spectrum.fit(LINES, fmodel='sincgauss', pos_def=('1',) * 5,
                       sigma_def='1', sigma_cov=20.)
    check_fit(fit)


# ------------------------------------------------------------ helpers
def test_prepared_fit(check_fit):
    """prepare_fit + prepared_fit (used by ORCS to fit many spectra) gives
    the same result as fit."""
    spectrum = _sim_spectrum()
    fit = spectrum.fit(LINES, fmodel='sinc', pos_def='1', pos_cov=40.)
    inputparams, kwargs = spectrum.prepare_fit(
        LINES, fmodel='sinc', pos_def='1', pos_cov=40.)
    fit2 = spectrum.prepared_fit(inputparams, **kwargs)
    np.testing.assert_allclose(fit2['lines_params'], fit['lines_params'],
                               rtol=1e-8)
    check_fit(fit2)


@pytest.mark.parametrize('fmodel', ['sinc', 'gaussian', 'sincgauss'])
def test_compiled_jacobian(monkeypatch, fmodel):
    """The derivatives given to the fitting algorithm by the compiled models
    are the derivatives of the model."""
    differences = list()
    original = orb.utils.fitmodel.CompiledModel.get_jacobian

    def checked_jacobian(self, p, xrange):
        jac = original(self, p, xrange)
        for i in range(p.size):
            step = 1e-6 * max(abs(p[i]), 1e-2)
            p_low, p_high = np.copy(p), np.copy(p)
            p_low[i] -= step
            p_high[i] += step
            numeric = (self.get_model(p_high, xrange)
                       - self.get_model(p_low, xrange)) / (2 * step)
            differences.append(np.max(np.abs(numeric - jac[:, i]))
                               / np.max(np.abs(numeric)))
        return jac

    monkeypatch.setattr(orb.utils.fitmodel.CompiledModel, 'get_jacobian',
                        checked_jacobian)
    kwargs = dict()
    if fmodel == 'sincgauss':
        kwargs = dict(sigma_def=['1'], sigma_cov=[15.])
    _sim_spectrum().fit(LINES, fmodel=fmodel, pos_def=['1'], pos_cov=[40.],
                        **kwargs)
    assert len(differences) > 0
    assert np.max(differences) < 1e-4


def test_output_params(ref):
    spectrum = _sim_spectrum()
    fit = spectrum.fit(LINES, fmodel='sinc', pos_def='1', pos_cov=40.)
    assert isinstance(fit, orb.fit.OutputParams)
    assert 'Velocity' in repr(fit)
    model = fit.get_spectrum()
    np.testing.assert_allclose(model.data, fit['fitted_vector'])
    ref.check('residual', fit.get_residual().data, rtol=1e-4)
    components = fit.get_components()
    assert isinstance(components[0], orb.core.Cm1Vector1d)
    ref.check('components', np.array([comp.data for comp in components]),
              rtol=1e-4)
    assert fit['fitted_models']['Cm1LinesModel'].shape[0] == len(LINES)
    converted = fit.convert()
    assert isinstance(converted, dict)


def test_estimate_parameters(ref, docs_examples):
    """docs/script_example_fit_region.ipynb: velocity and flux estimate."""
    spectrum = orb.fft.Spectrum(
        os.path.join(docs_examples, 'm57_spectrum0.hdf5'), filter_name='SN3')
    vels, fluxes = spectrum.estimate_parameters(LINES, [-500, 500])
    fit = spectrum.fit(LINES, fmodel='sinc', pos_def=('1',) * 5)
    assert abs(float(np.atleast_1d(vels)[0]) - fit['velocity'][0]) < 30.
    ref.check('vels', np.array(vels, dtype=float), rtol=1e-5)
    ref.check('fluxes', np.array(fluxes, dtype=float), rtol=1e-5)


def test_autofit(check_fit, docs_examples):
    """docs/script_example_estimate_parameters.ipynb"""
    spectrum = orb.fft.Spectrum(
        os.path.join(docs_examples, 'm57_spectrum0.hdf5'), filter_name='SN3')
    fit = spectrum.autofit(LINES, vel_range=[-500, 500], max_comps=1,
                           threshold=1, prod=True)
    check_fit(fit)


def test_clean(ref, check_fit):
    """docs/script_example_clean.ipynb"""
    interf = orb.sim.Interferogram(500, params='SN3')
    interf.add_line('Halpha', flux=2)
    interf.add_line('Halpha', flux=2, vel=140)
    interf.add_line('[NII]6548', flux=0.5)
    interf.add_line('[NII]6584', flux=0.3)
    spectrum = interf.get_interferogram().get_spectrum()
    ref.check('spectrum', spectrum.data, rtol=1e-6)
    cleaned = spectrum.clean(threshold=0.1, oversampling=1)
    ref.check('cleaned', cleaned.data, rtol=1e-5)
    fit = cleaned.fit(['Halpha', 'Halpha', '[NII]6548', '[NII]6584'],
                      fmodel='gaussian', fwhm_def='1',
                      pos_def=['1', '2', '3', '4'], pos_cov=[0, 170, 0, 0])
    check_fit(fit)
