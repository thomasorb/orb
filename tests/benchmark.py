"""Benchmark of the core functions of ORB: line models, fit engine,
Fourier transform, interpolation of spectra and star fitting.

Usage::

    python tests/benchmark.py --output bench.json
    python tests/benchmark.py --compare tests/reference/benchmark_master.json bench.json

The reference timings obtained with the code as it was before the
modernization are in tests/reference/benchmark_master.json (they
depend on the machine: run the benchmark on your own machine with
the original code to get a meaningful comparison).
"""
import logging
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchtools  # noqa: E402

LINES = ['Halpha', '[NII]6548', '[NII]6584', '[SII]6717', '[SII]6731']
AMP = np.array([1., 0.1, 0.3, 0.1, 0.1])


def run_all(bench):
    import orb.core
    import orb.cutils
    import orb.fft
    import orb.fit
    import orb.sim
    import orb.utils.astrometry
    import orb.utils.fft
    import orb.utils.spectrum
    import orb.utils.vector

    rng = np.random.RandomState(0)

    # ---- line models (called a huge number of times during a fit)
    x = np.arange(1000, dtype=float)
    n = 2000

    def loop(func, *args):
        for _ in range(n):
            func(*args)
    bench.run('cutils.gaussian1d', lambda: loop(
        orb.cutils.gaussian1d, x, 0.5, 3., 501.3, 4.2), items=n)
    bench.run('cutils.sinc1d', lambda: loop(
        orb.cutils.sinc1d, x, 0.5, 3., 501.3, 4.2), items=n)
    bench.run('utils.spectrum.sincgauss1d', lambda: loop(
        orb.utils.spectrum.sincgauss1d, x, 0.5, 3., 501.3, 4.2, 2.1),
        items=n)
    bench.run('utils.spectrum.sincgauss1d_complex', lambda: loop(
        orb.utils.spectrum.sincgauss1d_complex, x, 0.5, 3., 501.3, 4.2, 2.1),
        items=n)

    # ---- fit engine on a simulated SN3 spectrum
    def sim_spectrum(step_nb):
        ss = orb.sim.Spectrum(step_nb, 'SN3')
        ss.add_component(LINES, AMP, sigma=20., vel=50.)
        spectrum = ss.get_spectrum()
        spectrum.data += rng.standard_normal(spectrum.data.size) * 0.02
        return spectrum

    for step_nb in (400, 840):
        spectrum = sim_spectrum(step_nb)
        bench.run('fit_sinc_{}_steps'.format(step_nb), lambda: spectrum.fit(
            LINES, fmodel='sinc', pos_def='1', pos_cov=40.),
            repeat=7, unit='fit')
        bench.run('fit_sincgauss_{}_steps'.format(step_nb),
                  lambda: spectrum.fit(
                      LINES, fmodel='sincgauss', pos_def='1', pos_cov=40.,
                      sigma_def='1', sigma_cov=15.),
                  repeat=7, unit='fit')
    bench.run('fit_gaussian_840_steps', lambda: spectrum.fit(
        LINES, fmodel='gaussian', pos_def='1', pos_cov=40.,
        fwhm_def='1'), repeat=7, unit='fit')
    bench.run('fit_sinc_no_gvar_840_steps', lambda: spectrum.fit(
        LINES, fmodel='sinc', pos_def='1', pos_cov=40., nogvar=True),
        repeat=7, unit='fit')

    # ---- Fourier transform and interpolation
    sim = orb.sim.Interferogram(840, params='SN3')
    sim.add_line('Halpha', flux=2)
    sim.add_line('[NII]6584', flux=0.6, vel=100, sigma=20)
    interf = sim.get_interferogram()
    n = 50
    bench.run('interferogram.transform',
              lambda: [interf.transform() for _ in range(n)], items=n)
    bench.run('interferogram.get_phase',
              lambda: [interf.get_phase() for _ in range(n)], items=n)
    spec = interf.get_spectrum()
    new_axis = orb.core.Axis(spec.axis.data[10:-10] + 0.37)
    bench.run('spectrum.interpolate_quality_10',
              lambda: [spec.interpolate(new_axis, quality=10)
                       for _ in range(n)], items=n)
    bench.run('spectrum.interpolate_quality_30',
              lambda: [spec.interpolate(new_axis, quality=30)
                       for _ in range(n)], items=n)
    # ---- star fitting (alignment and photometry in ORBS)
    nx, ny, nstars = 400, 400, 60
    frame = np.full((nx, ny), 50.)
    gx, gy = np.meshgrid(np.linspace(20, nx - 20, 10),
                         np.linspace(20, ny - 20, 6))
    pos = np.array([gx.flatten() + rng.uniform(-3, 3, nstars),
                    gy.flatten() + rng.uniform(-3, 3, nstars)]).T
    for (ix, iy), iamp in zip(pos, rng.uniform(300., 2000., nstars)):
        frame += orb.cutils.gaussian_array2d(0., iamp, ix, iy, 3.2, nx, ny)
    frame += rng.standard_normal((nx, ny)) * 2.

    def fit_stars(multi_fit):
        return orb.utils.astrometry.fit_stars_in_frame(
            frame, pos + 0.3, 15, profile_name='gaussian', fwhm_pix=3.,
            readout_noise=2., dark_current_level=0., local_background=True,
            no_aperture_photometry=True, multi_fit=multi_fit)
    bench.run('fit_stars_in_frame', lambda: fit_stars(False),
              repeat=3, items=nstars, unit='star')
    bench.run('fit_stars_in_frame_multi_fit', lambda: fit_stars(True),
              repeat=3, items=nstars, unit='star')


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    logging.getLogger().setLevel(logging.ERROR)
    benchtools.main(run_all, __doc__)
