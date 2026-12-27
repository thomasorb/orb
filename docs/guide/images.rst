Images, astrometry and photometry
=================================

Detect and fit stars
--------------------

:py:class:`orb.image.Image` handles an image with its parameters and its astrometry.

.. code-block:: python

   import numpy as np
   import pandas as pd
   import orb.image
   import orb.utils.astrometry

   # simulate an image with 3 stars (FWHM of 4 pixels)
   np.random.seed(0)
   x, y = np.mgrid[0:200, 0:200]
   data = np.random.standard_normal((200, 200)) * 5 + 100
   for ix, iy, iflux in ((50.3, 60.1, 1000), (120.7, 80.4, 800), (90.2, 150.8, 500)):
       data += iflux * np.exp(-((x - ix)**2 + (y - iy)**2) / (2 * (4 / 2.355)**2))

   # fit the stars from their approximate position
   stars = pd.DataFrame({'x': [50, 121, 90], 'y': [60, 80, 151]})
   fit = orb.utils.astrometry.fit_stars_in_frame(
       data, stars, 25, fwhm_pix=4., multi_fit=False)
   fit = orb.utils.astrometry.fit2df(fit)  # list to pandas.DataFrame
   print(fit[['x', 'y', 'fwhm_pix', 'flux', 'flux_err']])

On a real image, the stars are first detected. The number of stars returned is
``min_star_number``, and the brightest come first:

.. code-block:: python
   :class: needs-data

   im = orb.image.Image('deep_frame.fits', instrument='sitelle')
   stars, fwhm_pix = im.detect_stars(min_star_number=60)
   photometry = im.aperture_photometry(stars)

Align two images
----------------

:py:meth:`~orb.image.Image.compute_alignment_parameters` finds the transformation between
two images of the same field, such as the images of the two cameras.
:py:meth:`~orb.image.Image.transform` then aligns the first image with the second one:

.. code-block:: python
   :class: needs-data

   params = im1.compute_alignment_parameters(im2)
   aligned = im1.transform(params)

Astrometric registration
------------------------

:py:meth:`orb.image.Image.register` matches the stars of the image with the Gaia
catalog, which is downloaded. The parameters of the image must contain the approximate
coordinates of the target (``target_ra``, ``target_dec`` in degrees) and its position
(``target_x``, ``target_y`` in pixels). It is the case for the deep frame of a cube.

.. code-block:: python
   :class: needs-data

   im = cube.get_deep_frame()
   wcs = im.register()

   # refine the optical distortion, with a SIP model of order 3
   wcs, dxmap, dymap = im.register(
       compute_distortion=True, sip_order=3, return_error_maps=True)
   im.to_fits('registered.fits')

The options which most often need to be changed are ``max_stars_detect`` (number of stars
used), ``xyrange`` and ``rrange`` (range of the search for the displacement, in
pixels, and for the rotation, in degrees). Both are tuples: the range of the first step
and the range of the last one.

Catalogs can also be queried directly:

.. code-block:: python
   :class: needs-data

   import orb.utils.web

   ra, dec = orb.utils.web.query_sesame('M57', degree=True)
   # stars at less than 6 arcminutes, the brightest first
   stars = orb.utils.web.query_gaia(6, ra, dec, max_stars=500, as_pandas=True)

Transmission and photometry
---------------------------

:py:class:`orb.photometry.Photometry` models the instrument: atmosphere, mirrors,
optics, filter, quantum efficiency and modulation efficiency.

.. code-block:: python

   import orb.photometry

   # camera_index is 1, 2 or 0 (both cameras together)
   photom = orb.photometry.Photometry(
       'SN3', 0, instrument='sitelle', airmass=1.2)

   # one element of the transmission, and the total
   filter_trans = photom.get_transmission('filter')
   total = photom.get_modulated_transmission()
   print(np.nanmax(filter_trans.data), np.nanmax(total.data))

   # flux of 1e-16 erg/cm2/s/A in counts/s in each channel
   print(photom.flux2counts(1e-16))

A standard star is described by :py:class:`orb.photometry.Standard`. It gives the
expected spectrum, or the best exposure time to observe it
(:py:meth:`~orb.photometry.Standard.compute_optimal_texp`):

.. code-block:: python

   import orb.core
   import orb.utils.spectrum

   ff = orb.core.FilterFile('SN3')
   axis = orb.core.Axis(orb.utils.spectrum.create_cm1_axis(
       500, ff.params.step, ff.params.order, corr=1.03))

   star = orb.photometry.Standard('GD71', instrument='sitelle')
   expected = star.get_spectrum('SN3', axis)  # erg/cm2/s/A
