"""Tests of orb.utils.spectrum: axes, unit conversions, line shapes."""
import numpy as np
import pytest

import orb.utils.spectrum as us

STEP = 2943.
ORDER = 8
STEP_NB = 400
CORR = 1.0375


def test_axes(ref):
    ref.check('cm1', us.create_cm1_axis(STEP_NB, STEP, ORDER, corr=CORR))
    ref.check('nm', us.create_nm_axis(STEP_NB, STEP, ORDER, corr=CORR))
    ref.check('nm_ireg', us.create_nm_axis_ireg(STEP_NB, STEP, ORDER, corr=CORR))
    # odd order
    ref.check('cm1_odd', us.create_cm1_axis(STEP_NB, STEP, 7, corr=CORR))
    ref.check('nm_odd', us.create_nm_axis(STEP_NB, STEP, 7, corr=CORR))


def test_axis_is_regular():
    axis = us.create_cm1_axis(STEP_NB, STEP, ORDER, corr=CORR)
    assert axis.shape == (STEP_NB,)
    np.testing.assert_allclose(np.diff(axis), axis[1] - axis[0], rtol=1e-9)
    assert np.all(np.diff(axis) > 0)


def test_unit_conversions(ref):
    nm = np.linspace(350., 900., 12)
    np.testing.assert_allclose(us.cm12nm(us.nm2cm1(nm)), nm, rtol=1e-12)
    ref.check('nm2cm1', us.nm2cm1(nm))
    ref.check('fwhm_nm2cm1', us.fwhm_nm2cm1(0.5, nm))
    ref.check('fwhm_cm12nm', us.fwhm_cm12nm(11., us.nm2cm1(nm)))
    np.testing.assert_allclose(
        us.fwhm_cm12nm(us.fwhm_nm2cm1(0.5, nm), us.nm2cm1(nm)), 0.5, rtol=1e-6)


def test_pix_conversions(ref):
    cm1_axis = us.create_cm1_axis(STEP_NB, STEP, ORDER, corr=CORR)
    nm_axis = us.create_nm_axis(STEP_NB, STEP, ORDER, corr=CORR)
    pix = np.array([0., 10.5, 133.3, 399.])
    np.testing.assert_allclose(
        us.cm12pix(cm1_axis, us.pix2cm1(cm1_axis, pix)), pix, atol=1e-7)
    np.testing.assert_allclose(
        us.nm2pix(nm_axis, us.pix2nm(nm_axis, pix)), pix, atol=1e-7)
    ref.check('pix2cm1', us.pix2cm1(cm1_axis, pix))
    ref.check('pix2nm', us.pix2nm(nm_axis, pix))
    ref.check('fast_w2pix', us.fast_w2pix(
        us.pix2cm1(cm1_axis, pix), cm1_axis[0], cm1_axis[1] - cm1_axis[0]))
    ref.check('fast_pix2w', us.fast_pix2w(
        pix, cm1_axis[0], cm1_axis[1] - cm1_axis[0]))


def test_velocities(ref):
    vel = np.array([-3000., -150., 0., 12.5, 800., 30000.])
    np.testing.assert_allclose(
        us.velocity_relativistic2classic(
            us.velocity_classic2relativistic(vel)), vel, atol=1e-6)
    for wavenumber in (True, False):
        for relativistic in (True, False):
            line = 15237. if wavenumber else 656.28
            shift = us.line_shift(vel, line, wavenumber=wavenumber,
                                  relativistic=relativistic)
            key = 'w{}r{}'.format(int(wavenumber), int(relativistic))
            ref.check('line_shift_' + key, shift)
            back = us.compute_radial_velocity(
                line + shift, line, wavenumber=wavenumber,
                relativistic=relativistic)
            np.testing.assert_allclose(back, vel, atol=1e-6)


def test_resolution_and_fwhm(ref):
    ref.check('fwhm_nm', us.compute_line_fwhm(STEP_NB, STEP, ORDER, corr=CORR))
    ref.check('fwhm_cm1', us.compute_line_fwhm(
        STEP_NB, STEP, ORDER, corr=CORR, wavenumber=True))
    ref.check('fwhm_cm1_apod', us.compute_line_fwhm(
        STEP_NB, STEP, ORDER, apod_coeff=2., corr=CORR, wavenumber=True))
    ref.check('fwhm_pix', [us.compute_line_fwhm_pix(oversampling_ratio=r)
                           for r in (1., 1.25, 2.)])
    ref.check('resolution', us.compute_resolution(STEP_NB, STEP, ORDER, corr=CORR))
    ref.check('step_nb', us.compute_step_nb(5000., STEP, ORDER))
    ref.check('mean_shift', [
        us.compute_mean_shift(100., STEP_NB, STEP, ORDER, wavenumber=w)
        for w in (True, False)])
    ref.check('thermal', us.thermal_broadening_kms(656.28, 1.008, 1e4))


def test_theta_corr(ref):
    theta = np.linspace(0., 20., 9)
    np.testing.assert_allclose(us.corr2theta(us.theta2corr(theta)), theta,
                               atol=1e-6)
    ref.check('theta2corr', us.theta2corr(theta))


@pytest.mark.parametrize('name,extra', [
    ('lorentzian1d', ()),
    ('gaussian1d', ()),
    ('gaussian1d_complex', ()),
    ('sinc1d', ()),
    ('sincabs1d', ()),
    ('sinc1d_complex', ()),
    ('mertz1d', (0.25,)),
    ('sinc1d_phased', (0.3,)),
    ('dsinc1d', (1.7,)),
    ('sincgauss1d', (1.7,)),
    ('sincgauss1d', (0.,)),
    ('sincgauss1d', (1e-3,)),
    ('sincgauss1d', (30.,)),
    ('sincgauss1d_complex', (1.7,)),
    ('sincgauss1d_complex_erf', (1.7,)),
    ('sincgauss1d_phased', (1.7, 0.3)),
])
def test_line_shapes(ref, name, extra):
    x = np.arange(120, dtype=float)
    out = getattr(us, name)(x, 0.5, 3., 61.3, 4.2, *extra)
    if isinstance(out, tuple):
        out = np.array(out)
    ref.check('model', out, rtol=1e-6, atol=1e-10)


def test_line_shapes_properties():
    x = np.arange(200, dtype=float)
    h, a, dx, fwhm = 0.2, 3., 100., 6.
    for func in (us.gaussian1d, us.sinc1d, us.lorentzian1d):
        model = func(x, h, a, dx, fwhm)
        assert np.argmax(model) == 100
        np.testing.assert_allclose(model[100], h + a, rtol=1e-9)
    # a sincgauss tends to a sinc when sigma -> 0 and to a gaussian when
    # sigma is large
    np.testing.assert_allclose(
        us.sincgauss1d(x, h, a, dx, fwhm, 1e-6), us.sinc1d(x, h, a, dx, fwhm),
        atol=1e-5)
    # half maximum of the gaussian
    gauss = us.gaussian1d(np.array([dx - fwhm / 2., dx + fwhm / 2.]),
                          0., a, dx, fwhm)
    np.testing.assert_allclose(gauss, a / 2., rtol=1e-9)


def test_line_fluxes(ref):
    x = np.arange(4000, dtype=float)
    a, fwhm, sigma = 2.5, 5., 2.
    # analytical fluxes versus numerical integration
    np.testing.assert_allclose(
        us.gaussian1d_flux(a, fwhm),
        np.sum(us.gaussian1d(x, 0., a, 2000., fwhm)), rtol=1e-6)
    np.testing.assert_allclose(
        us.sinc1d_flux(a, fwhm),
        np.sum(us.sinc1d(x, 0., a, 2000., fwhm)), rtol=2e-3)
    np.testing.assert_allclose(
        us.sincgauss1d_flux(a, fwhm, sigma),
        np.sum(us.sincgauss1d(x, 0., a, 2000., fwhm, sigma)), rtol=2e-3)
    ref.check('gaussian', us.gaussian1d_flux(a, fwhm))
    ref.check('sinc', us.sinc1d_flux(a, fwhm))
    ref.check('sincgauss', us.sincgauss1d_flux(a, fwhm, sigma))


def test_misc(ref):
    ref.check('amp_ratio', us.amp_ratio_from_flux_ratio(15183., 15266., 3.))
    ref.check('phase_shift', us.phase_shift_cm1_axis(
        STEP_NB, STEP, ORDER, 564., 543.5))


def test_project(ref, rng):
    old_axis = np.linspace(14500., 15500., 200)
    new_axis = np.linspace(14600., 15400., 150)
    data = us.gaussian1d(old_axis, 1., 5., 15000., 40.) + rng.standard_normal(200) * 0.1
    for quality in (1, 10):
        out = us.project(data, old_axis, new_axis, quality)
        assert out.shape == new_axis.shape
        ref.check('q{}'.format(quality), out, rtol=1e-6)
