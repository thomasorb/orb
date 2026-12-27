Interferograms, spectra and fits
================================

From an interferogram to a spectrum
-----------------------------------

Let us simulate an interferogram with three emission lines and some noise (see
:doc:`simulation`):

.. code-block:: python

   import numpy as np
   import pylab as pl
   import orb.fft
   import orb.sim

   np.random.seed(0)

   sim = orb.sim.Interferogram(842, 'SN3')
   sim.add_line('Halpha', vel=50, sigma=15, flux=1000)
   sim.add_line('[NII]6584', vel=50, sigma=15, flux=300)
   sim.add_line('[NII]6548', vel=50, sigma=15, flux=100)
   interf = sim.get_interferogram()

   noise = np.random.standard_normal(interf.dimx) * 0.05
   interf.data = interf.data + noise

``interf`` is an :py:class:`orb.fft.Interferogram`. Its spectrum is computed with
:py:meth:`~orb.fft.Interferogram.get_spectrum`, which does all the needed operations:
subtraction of the mean, zero-padding, correction of the asymmetry around the ZPD
(Mertz) and Fourier transform.

.. code-block:: python

   spectrum = interf.get_spectrum()

   pl.figure(figsize=(8, 4))
   spectrum.plot()
   pl.xlim(15100, 15350)
   pl.xlabel('Wavenumber (cm$^{-1}$)')
   pl.savefig('spectrum.png', bbox_inches='tight')

The spectrum is complex: the signal is in its real part if there is no phase error.
On real data the phase must be corrected first, with
:py:meth:`~orb.fft.Spectrum.correct_phase`. ORBS does it for the whole cube.

Read and write a spectrum
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   spectrum.writeto('spectrum.hdf5')
   spectrum = orb.fft.Spectrum('spectrum.hdf5')

The axis and the parameters are saved in the file. A spectrum can also be built from
arrays: ``orb.fft.Spectrum(data, axis=axis, params=params)``.

Fit emission lines
------------------

:py:meth:`orb.fft.Spectrum.fit` fits the lines and the continuum. The lines of an
unapodized spectrum are cardinal sines (``fmodel='sinc'``, the default). If the lines
are broadened, the model is the convolution of a sinc and a Gaussian
(``fmodel='sincgauss'``).

.. code-block:: python

   lines = ['Halpha', '[NII]6584', '[NII]6548']

   fit = spectrum.fit(
       lines,
       fmodel='sincgauss',
       pos_def=['1', '1', '1'],   # the three lines share the same velocity...
       pos_cov=[40.],             # ... and its initial guess is 40 km/s
       sigma_def=['1', '1', '1'], # they also share the same broadening...
       sigma_cov=[10.])           # ... and its initial guess is 10 km/s
   print(fit)

   pl.figure(figsize=(8, 4))
   spectrum.plot(label='data', c='0.7', lw=4)
   fit.get_spectrum().plot(label='fit', c='red', lw=1)
   pl.xlim(15100, 15350)
   pl.xlabel('Wavenumber (cm$^{-1}$)')
   pl.legend()
   pl.savefig('fit.png', bbox_inches='tight')

.. image:: images/fit.png
   :width: 90%
   :align: center

The initial velocity is the only guess which really matters. Its error must not be
larger than about one channel of the spectrum. If the velocity is unknown, use
:ref:`autofit <autofit>`.

.. _fit-definition:

Definition of the parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each line has four parameters: ``amp`` (amplitude), ``pos`` (position), ``fwhm``
(width of the sinc) and ``sigma`` (broadening, for a sincgauss only). Each of them has
three keywords:

* ``[param]_def`` says how the parameter behaves: ``'free'`` (one free parameter by
  line), ``'fixed'``, or a list with one symbol by line. The lines which have the
  same symbol share one free parameter.
* ``[param]_guess`` is the initial guess of each line. When lines are grouped it is not
  modified by the fit: for the amplitudes, it sets their ratio.
* ``[param]_cov`` is the initial value of the parameter shared by a group: a velocity
  or a broadening in km/s for ``pos`` and ``sigma``, a multiplicative factor for
  ``amp``. Give one value by group, in the order in which the symbols first appear.

By default, the width of the sinc is fixed because it is known: it only depends on the
number of steps, the step size and the incident angle.

For instance, to fix the ratio of the [NII] doublet to its theoretical value:

.. code-block:: python

   import orb.core
   import orb.utils.spectrum

   lines_cm1 = orb.core.Lines().get_line_cm1(lines)

   # the ratio of the amplitudes is slightly different from the ratio of the fluxes
   ratio = orb.utils.spectrum.amp_ratio_from_flux_ratio(
       lines_cm1[1], lines_cm1[2], 3.)

   fit = spectrum.fit(
       lines,
       fmodel='sincgauss',
       pos_def=['1', '1', '1'], pos_cov=[40.],
       sigma_def=['1', '1', '1'], sigma_cov=[10.],
       amp_def=['1', '2', '2'],     # Halpha alone, the two [NII] lines together
       amp_guess=[1., ratio, 1.])   # ratio between the lines of a group
   print(fit['flux'][1] / fit['flux'][2])

Results
~~~~~~~

The result is an :py:class:`orb.fit.OutputParams`, which is a dictionary. An empty list
is returned if the fit did not converge. The parameters of the lines are arrays with one
value by line, in the order of ``lines``:

============================== =================================================
Key                            Content
============================== =================================================
``velocity``                   Velocity in km/s
``broadening``                 Broadening in km/s (sincgauss)
``flux``                       Flux, in the unit of the spectrum multiplied by
                               angstroms
``snr``                        Ratio between the amplitude and its uncertainty
``lines_params``               Array (line, parameter): height, amplitude,
                               position (cm\ :sup:`-1`), FWHM (cm\ :sup:`-1`)
                               and sigma (km/s, NaN if the model has no
                               broadening)
``chi2``, ``rchi2``, ``BIC``   Quality of the fit
``residual``                   Difference between the data and the fit
============================== =================================================

``velocity``, ``broadening``, ``flux`` and ``lines_params`` have two companions: the
uncertainties (e.g. ``velocity_err``) and values which carry their uncertainty
(e.g. ``velocity_gvar``, `GVar <https://gvar.readthedocs.io>`_ instances). The
latter are not computed if ``nogvar=True``, which is faster.

.. code-block:: python

   print(fit['velocity'], fit['velocity_err'])
   print(fit['velocity_gvar'])

   # the uncertainty of a function of the parameters is propagated
   print(fit['flux_gvar'][0] / fit['flux_gvar'][1])

.. _autofit:

Automatic estimate of the velocity
----------------------------------

:py:meth:`~orb.fft.Spectrum.estimate_parameters` compares the spectrum with a comb made
of all the lines, for each velocity of a range (`Martin et al. 2021
<https://doi.org/10.1093/mnras/staa4046>`_). It is fast and it can detect several
components, i.e. several velocities along the same line of sight.
:py:meth:`~orb.fft.Spectrum.autofit` does the same thing, then uses the result as the
initial guess of a fit.

.. code-block:: python

   # the range of the filter is needed by the estimate
   ff = orb.core.FilterFile('SN3')
   nm_min, nm_max = ff.get_filter_bandpass()

   # two components at -100 and 120 km/s
   sim = orb.sim.Interferogram(
       842, 'SN3', filter_range=ff.get_filter_bandpass_cm1(),
       filter_nm_min=nm_min, filter_nm_max=nm_max)
   for vel in (-100, 120):
       sim.add_line('Halpha', vel=vel, flux=1000)
       sim.add_line('[NII]6584', vel=vel, flux=300)
       sim.add_line('[NII]6548', vel=vel, flux=100)
   interf = sim.get_interferogram()
   interf.data = interf.data + noise
   spectrum2 = interf.get_spectrum()

   lines = ['[NII]6548', 'Halpha', '[NII]6584']

   velocities, fluxes = spectrum2.estimate_parameters(
       lines=lines, vel_range=(-500, 500), max_comps=2, threshold=3)
   print(velocities)

   fit = spectrum2.autofit(
       lines=lines, vel_range=(-500, 500), max_comps=2, threshold=3)
   print(fit['velocity'].reshape((2, 3)))  # (component, line)

* ``max_comps`` is the maximum number of components: fewer components may be found.
* ``threshold`` is the detection threshold. Increase it if noise is detected.
* With ``prod=True`` (default) the score of a velocity is the product of the scores of
  the lines: all of them must be present. With ``prod=False`` it is their sum.
* ``autofit`` makes the lines of a component share the same velocity, and fixes the
  ratio of the doublets [NII]6548,6583 and [OIII]4959,5007. To change it, start from
  the output of :py:meth:`~orb.fft.Spectrum.get_autofit_parameters` and call
  :py:meth:`~orb.fft.Spectrum.fit`.

.. note:: ``lines`` can be omitted: the usual lines of the filter are then used. The
   range of the filter must be in the parameters of the spectrum: ``filter_range`` in
   cm\ :sup:`-1`, ``filter_nm_min`` and ``filter_nm_max`` in nm. It is the case for the
   spectra extracted from a cube.

Fit many similar spectra
------------------------

The first part of a fit (:py:meth:`~orb.fft.Spectrum.prepare_fit`) only depends on the
observation parameters and on the options. When many similar spectra are fitted it can
be done once:

.. code-block:: python

   inputparams, fit_kwargs = spectrum.prepare_fit(
       ['Halpha', '[NII]6584', '[NII]6548'], pos_def=['1', '1', '1'], pos_cov=[40.])

   for i in range(3):
       ispectrum = spectrum.copy()
       ispectrum.data = ispectrum.data + np.random.standard_normal(ispectrum.dimx)
       ifit = ispectrum.prepared_fit(inputparams, nogvar=True, **fit_kwargs)
       print(ifit['velocity'][0])

To fit the spectra of a cube, use ORCS, which does this in parallel.

.. note:: The first fit of a session may take a few seconds, because the models are
   compiled by `Numba <https://numba.pydata.org/>`_ the first time they are used.

CLEAN
-----

:py:meth:`~orb.fft.Spectrum.clean` replaces the sinc of each line by a Gaussian, with
the CLEAN algorithm. It helps to see several components by eye. It adds no
information, and it must not be used to measure parameters.

``threshold`` is the amplitude under which the remaining lines are ignored. If it is not
given, it is computed from the noise outside of the filter, which only works with real
spectra (as those extracted from a cube), not with complex ones.

.. code-block:: python

   cleaned = spectrum2.clean(threshold=100)

   pl.figure(figsize=(8, 4))
   spectrum2.plot(label='original')
   cleaned.plot(label='cleaned')
   pl.xlim(15150, 15300)
   pl.xlabel('Wavenumber (cm$^{-1}$)')
   pl.legend()
   pl.savefig('clean.png', bbox_inches='tight')

.. image:: images/clean.png
   :width: 90%
   :align: center

Plots with a wavelength axis
----------------------------

:py:mod:`orb.utils.graph` contains functions which plot spectra, interferograms and
images. :py:func:`~orb.utils.graph.plot_spectrum` adds an axis in wavelength and the
position of the lines, given in the unit of the axis:

.. code-block:: python

   import orb.utils.graph

   orb.utils.graph.plot_spectrum(
       spectrum, lines=orb.core.Lines().get_line_cm1(['Halpha', '[NII]6584']))
   pl.savefig('plot_spectrum.png', bbox_inches='tight')
