Simulations
===========

:py:mod:`orb.sim` contains several tools. Choose the one which fits your need:

================================================ ===============================
Tool                                             Use it to
================================================ ===============================
:py:class:`orb.sim.Spectrum`                     get at once the spectrum of a few
                                                 lines, computed with the models of
                                                 the fits
:py:class:`orb.sim.Interferogram`                study the effects which happen in the
                                                 interferogram: noise, OPD jitter,
                                                 lost samples...
:py:class:`orb.sim.SourceSpectrum`               simulate the counts measured by an
                                                 instrument for a source given in
                                                 erg/cm\ :sup:`2`/s/A
:py:func:`orb.sim.simulate_instrument`           estimate the precision obtained on some
                                                 lines with SITELLE, SpIOMM or THÉSÉE
:py:class:`orb.sim.SkyModel`                     get the spectrum of the sky
================================================ ===============================

Lines in the spectral domain
----------------------------

.. code-block:: python

   import numpy as np
   import pylab as pl
   import orb.core
   import orb.photometry
   import orb.sim
   import orb.utils.spectrum

   np.random.seed(0)

   sim = orb.sim.Spectrum(842, 'SN3')
   # the lines of a component share the same velocity and broadening
   sim.add_component(['Halpha', '[NII]6584'], [1., 0.3], vel=50, sigma=15)
   spectrum = sim.get_spectrum()

Lines in the interferogram
--------------------------

.. code-block:: python

   sim = orb.sim.Interferogram(842, 'SN3')
   sim.add_line('Halpha', vel=50, sigma=15, flux=1000)
   sim.add_line('[NII]6584', vel=50, sigma=15, flux=300)
   sim.add_background(level=1)  # continuum with the shape of the filter
   interf = sim.get_interferogram()

   # add some noise
   interf.data = interf.data + np.random.standard_normal(interf.dimx) * 0.05
   spectrum = interf.get_spectrum()

By default, the ZPD is at 1/5 of the interferogram and the incident angle is the one of
the center of the field. Both can be changed:

.. code-block:: python

   sim = orb.sim.Interferogram(
       842, 'SN3', zpd_index=200,
       calib_coeff=orb.utils.spectrum.theta2corr(12.))
   # variations of the optical path difference of 20 nm (std) during each step
   sim.add_line('Halpha', flux=1000, jitter=20)

Observation of a source
-----------------------

:py:class:`~orb.sim.SourceSpectrum` starts from a spectrum in erg/cm\ :sup:`2`/s/A with
a high resolution, and gives an interferogram in counts, with or without photon noise.

The axis of the source must cover exactly the range observed through the filter,
otherwise the number of counts is wrong:

.. code-block:: python

   ff = orb.core.FilterFile('SN3')
   sitelle = orb.core.Tools(instrument='sitelle')
   corr = orb.utils.spectrum.theta2corr(sitelle.config.OFF_AXIS_ANGLE_CENTER)

   axis = orb.utils.spectrum.create_cm1_axis(
       30000, ff.params.step, ff.params.order, corr=corr).astype(float)

   # Halpha line of 1e-14 erg/cm2/s with a width of 0.3 angstrom, on a continuum
   axis_ang = 1e8 / axis
   halpha_ang = orb.core.Lines().get_line_nm('Halpha') * 10
   line = np.exp(-(axis_ang - halpha_ang)**2 / (2 * 0.3**2))
   line *= 1e-14 / (0.3 * np.sqrt(2 * np.pi))

   source = orb.sim.SourceSpectrum(np.full_like(axis, 1e-17), axis)
   source.add_spectrum(line)

   params = {
       'instrument': 'sitelle',
       'filter_name': 'SN3',
       'exposure_time': 15.,  # exposure time of one step in s
       'step_nb': 593,
       'airmass': 1.}
   interf = source.get_interferogram(params, noiseless=False)

   pl.figure(figsize=(8, 4))
   interf.plot()
   pl.xlabel('Optical path difference (cm)')
   pl.ylabel('Counts')
   pl.savefig('simulated_interferogram.png', bbox_inches='tight')

The spectrum is in counts. It is calibrated with the function given by
:py:meth:`orb.photometry.Photometry.compute_flambda`:

.. code-block:: python

   spectrum = interf.get_spectrum()

   photom = orb.photometry.Photometry('SN3', 0, airmass=1.)  # 0: both cameras
   flambda = photom.compute_flambda(spectrum.axis)

   # counts to counts/s, then to erg/cm2/s/A
   spectrum.data /= params['step_nb'] * params['exposure_time']
   spectrum = spectrum.math('multiply', flambda)

   fit = spectrum.fit(['Halpha'], pos_def=['1'], pos_cov=[0.])
   print(fit['flux'], fit['flux_err'])  # erg/cm2/s

.. image:: images/simulated_interferogram.png
   :width: 90%
   :align: center

The sky can be added to the source with :py:class:`~orb.sim.SkyModel`. It is the flux
received by one pixel:

.. code-block:: python

   sky = orb.sim.SkyModel(airmass=1.2)
   source.add_spectrum(sky.get_spectrum(axis).data)

.. note:: :py:meth:`orb.sim.SourceSpectrum.add_line` adds a line from its name, but
   it is much broader than asked and its flux must be corrected. Read the documentation of
   the method before using it.

SITELLE or THÉSÉE?
------------------

:py:func:`~orb.sim.simulate_instrument` simulates the observation of some lines during a
given time, and fits the result. It returns the fit of a perfect observation, then the fit
of the noisy one, and the spectra and interferograms of both.

.. code-block:: python

   lines = ['Halpha', '[NII]6584']
   fluxes = np.array([1e-15, 3e-16])  # erg/cm2/s
   total_time = 4 * 3600.

   # SITELLE: photon noise, readout noise and 6 s of overhead by step
   out = orb.sim.simulate_instrument(
       lines, fluxes, 'sitelle', 'SN3', total_time, step_nb=500,
       return_calibrated=True)
   fit_ideal, fit_sitelle, spectrum_ideal, spectrum_sitelle = out[:4]
   print(fit_sitelle['flux'], fit_sitelle['flux_err'])

   # THESEE: EMCCD, no readout noise and no overhead. The step size must be given.
   out = orb.sim.simulate_instrument(
       lines, fluxes, 'thesee', 'TRIBAND', total_time, step_nb=500, step=200,
       return_calibrated=True)
   fit_ideal, fit_thesee, spectrum_ideal, spectrum_thesee = out[:4]
   print(fit_thesee['flux'], fit_thesee['flux_err'])

With THÉSÉE the folding order is 0: the spectrum starts at 0 cm\ :sup:`-1` and ends at
:math:`10^7 / (2 \times \text{step})`, with the step in nm. The whole bandpass of the
filter must be in this range.

The stochastic gain of an EMCCD is simulated by :py:func:`orb.utils.sim.emccd_gain`:

.. code-block:: python

   import orb.utils.sim

   photons = np.full(10000, 0.5)  # mean number of photons by reading
   counts = orb.utils.sim.emccd_gain(photons, 1000)
   print(np.mean(counts), np.std(counts))

Example of a complete comparison with real data
-----------------------------------------------

The notebook :file:`docs/examples/simu.ipynb` of the repository compares simulations
with real spectra of M57 and M31. It was written for an older version of
:py:class:`~orb.sim.SourceSpectrum` (the axis was in nm): use the examples of this page
to update it.
