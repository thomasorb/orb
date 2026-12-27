Main concepts
=============

Where is what?
--------------

=========================== ====================================================
Module                      Content
=========================== ====================================================
:py:mod:`orb.core`          Base classes: data with an axis, an error and
                            parameters (:py:class:`~orb.core.Vector1d`), filters
                            (:py:class:`~orb.core.FilterFile`), emission lines
                            (:py:class:`~orb.core.Lines`), configuration
                            (:py:class:`~orb.core.Tools`)
:py:mod:`orb.fft`           Interferograms, phases and spectra. The methods
                            which fit a spectrum are here.
:py:mod:`orb.fit`           Fitting engine: models of the lines, of the continuum
                            and of the filter
:py:mod:`orb.cube`          Interferogram and spectral cubes (HDF5)
:py:mod:`orb.image`         Images: detection and fit of the stars, registration,
                            alignment
:py:mod:`orb.photometry`    Transmission of the instrument, conversion between
                            flux and counts, standard stars
:py:mod:`orb.sim`           Simulation of spectra, interferograms and
                            observations
:py:mod:`orb.utils`         Functions used by the classes above. They work on
                            numpy arrays.
=========================== ====================================================

Vectors, axes and parameters
----------------------------

Interferograms, phases, spectra and filters are all vectors
(:py:class:`orb.core.Vector1d`). They share the same attributes:

* ``data``: the samples;
* ``axis``: the axis, an :py:class:`orb.core.Axis` instance. ``axis.data`` is the
  array of its values;
* ``err``: the uncertainty of the samples, or None;
* ``params``: the observation parameters. They can be read as attributes
  (``spectrum.params.step``) or like a dictionary (``spectrum.params['step']``).

The most important parameters are:

==================== ===========================================================
Parameter            Meaning
==================== ===========================================================
``step``             Step size of the scan in nm (optical path difference between
                     two samples)
``order``            Folding (aliasing) order
``step_nb``          Number of steps
``zpd_index``        Index of the zero path difference (ZPD)
``filter_name``      Name of the filter (e.g. SN3)
``nm_laser``         Wavelength of the calibration laser in nm
``calib_coeff``      Calibration coefficient, i.e. the ratio between the measured
                     wavelength of the calibration laser and its real wavelength
                     (see below)
``calib_coeff_orig`` Calibration coefficient of the original interferogram. It
                     differs from ``calib_coeff`` when the spectrum has been
                     projected on another axis (as in a calibrated cube). It gives
                     the width of the lines.
``exposure_time``    Exposure time of one step in s
==================== ===========================================================

Wavenumber axis and calibration coefficient
-------------------------------------------

The Fourier transform of a regularly sampled interferogram gives a spectrum with a
regular axis in wavenumber (:math:`\sigma = 10^7 / \lambda`, in cm\ :sup:`-1` when
:math:`\lambda` is in nm). ORB works in wavenumber: projecting a spectrum on a
regular axis in wavelength implies an interpolation and gives asymmetric lines.

In an imaging Fourier transform spectrometer the light crosses the interferometer
with an angle :math:`\theta` which depends on the position in the field. The real
path difference is smaller by :math:`\cos\theta`. The axis of each pixel is thus
scaled by its **calibration coefficient**, which is measured with a laser:

.. math::

   \text{corr} = \frac{1}{\cos\theta} =
   \frac{\lambda_\text{measured}}{\lambda_\text{laser}}

.. code-block:: python

   import numpy as np
   import orb.core
   import orb.utils.spectrum

   sitelle = orb.core.Tools(instrument='sitelle')
   # incident angle at the center of the field, in degrees
   theta = sitelle.config.OFF_AXIS_ANGLE_CENTER
   corr = orb.utils.spectrum.theta2corr(theta)

   # parameters of the filter SN3
   ff = orb.core.FilterFile('SN3')
   print(ff.params.step, ff.params.order)

   # axis in cm-1 of a spectrum of 842 steps
   axis = orb.utils.spectrum.create_cm1_axis(
       842, ff.params.step, ff.params.order, corr=corr)
   print(axis[0], axis[-1])

Emission lines
--------------

:py:class:`orb.core.Lines` gives the wavelength in the air (nm) or the wavenumber
(cm\ :sup:`-1`) of the most common lines:

.. code-block:: python

   lines = orb.core.Lines()
   print(lines.get_line_nm('Halpha'))
   print(lines.get_line_cm1(['Halpha', '[NII]6584']))

   # all the usual lines in a range in nm
   print(lines.get_lines_in_filter(647, 685))

Useful conversions
------------------

.. code-block:: python

   halpha = lines.get_line_cm1('Halpha')

   # shift of a line in cm-1 for a velocity in km/s, and the contrary
   shift = orb.utils.spectrum.line_shift(100., halpha, wavenumber=True)
   velocity = orb.utils.spectrum.compute_radial_velocity(
       halpha + shift, halpha, wavenumber=True)
   print(shift, velocity)

   # width in cm-1 to width in nm
   print(orb.utils.spectrum.fwhm_cm12nm(1., halpha))
