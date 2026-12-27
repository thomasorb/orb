Data cubes
==========

The cubes produced by ORBS are HDF5 files. :py:class:`orb.cube.SpectralCube` opens a
spectral cube and :py:class:`orb.cube.InterferogramCube` an interferogram cube. Nothing
is loaded in memory until data is requested: a cube of several tens of Gb can be opened
on a laptop.

To analyze a spectral cube use ORCS, the ``SpectralCube`` of which inherits from this one:
it calibrates the data in flux and it can fit whole regions of the cube.

.. note:: This page uses a small cube. To run the examples without real data, create
   one with the function used by the tests of ORB (:file:`tests/simcube.py`)::

      import simcube
      simcube.make_spectral_cube('cube.hdf5')

Open a cube
-----------

.. code-block:: python

   import numpy as np
   import pylab as pl
   import orb.cube

   cube = orb.cube.SpectralCube('cube.hdf5')

   print(cube.shape)               # (x, y, spectral axis)
   print(cube.params.step_nb, cube.params.exposure_time)
   print(cube.get_level())         # version of the format of the file
   print(cube.get_filter_range())  # in cm-1

Extract data
------------

A cube can be indexed like a numpy array:

.. code-block:: python

   one_pixel = cube[12, 10, :]
   one_frame = cube[:, :, 200]

but the extraction methods are more useful, because they return a spectrum with its axis,
its parameters and an estimate of its uncertainty:

.. code-block:: python

   # one pixel, then all the pixels in a radius of 2 pixels
   spectrum = cube.get_spectrum(12, 10)
   spectrum = cube.get_spectrum(12, 10, r=2)

   # mean flux of the pixels instead of their sum
   spectrum = cube.get_spectrum(12, 10, r=2, mean_flux=True)

   # ring between 3 and 6 pixels, useful to get the sky around a source
   sky = cube.get_spectrum_in_annulus(12, 10, 3, 6, mean_flux=True)

   # region in the syntax of ds9 (or path to a file .reg)
   spectrum = cube.get_spectrum_from_region('circle(12,10,3)')

   fit = spectrum.autofit(
       lines=['[NII]6548', 'Halpha', '[NII]6584'], vel_range=(-300, 300))
   print(fit)

The unit is counts, even if the cube contains its flux calibration. To calibrate a
spectrum in erg/cm\ :sup:`2`/s/A:

.. code-block:: python
   :class: needs-data

   flambda = cube.params.flambda
   spectrum.data *= flambda / cube.dimz / cube.params.exposure_time

Images and maps
---------------

.. code-block:: python

   # sum of the interferogram cube, an orb.image.Image instance
   deep_frame = cube.get_deep_frame()
   deep_frame.imshow()
   pl.savefig('deep_frame.png', bbox_inches='tight')
   deep_frame.to_fits('deep_frame.fits')

   theta_map = cube.get_theta_map()              # incident angle in degrees
   calib_map = cube.get_calibration_laser_map()  # in nm

   # conversion between pixels and celestial coordinates in degrees
   radec = cube.pix2world([[12, 10]])
   print(radec, cube.world2pix(radec))

If the cube is calibrated in wavenumber, all its pixels have the same axis. The width of
the lines still depends on the original incident angle of the pixel: it is given by
:py:meth:`~orb.cube.SpectralCube.get_calibration_laser_map_orig`. ORB takes care of it
in the spectra that it extracts (parameter ``calib_coeff_orig``).

Format of the files
-------------------

=========== ====================================================================
Level       Content
=========== ====================================================================
1           Old architecture, real data in erg/cm\ :sup:`2`/s/A. The deep frame is the
            mean of the interferogram cube.
2           New architecture, real data in erg/cm\ :sup:`2`/s/A. The deep frame is the
            sum of the interferogram cube.
2.5         Version distributed by the CFHT: like level 3, but the data is already
            calibrated in erg/cm\ :sup:`2`/s/A.
3           Current version: complex data in counts. The calibration vector is in the
            parameter ``flambda``.
=========== ====================================================================

A cube can be cropped. Only the real part of the data is written:

.. code-block:: python

   cube.crop('crop.hdf5', 12, 10, 10)  # center x, center y, size

It can also be converted to FITS, with the command ``orb-convert cube.hdf5`` or with:

.. code-block:: python
   :class: needs-data

   cube.to_fits('cube.fits')

Only the real part is exported, multiplied by ``flambda`` if the cube contains it. The
file may be very large.

.. warning:: The conversion to FITS currently fails with numpy 2 or later. It works with
   numpy 1.24.

Create a cube
-------------

:py:class:`orb.cube.RWHDFCube` creates a new cube. Data can be written by blocks:

.. code-block:: python

   new = orb.cube.RWHDFCube(
       'new.hdf5', shape=cube.shape, instrument='sitelle',
       params=dict(cube.params), dtype=np.complex64, reset=True)
   for ix in range(cube.dimx):
       new[ix, :, :] = cube[ix, :, :]
   new.set_calibration_laser_map(cube.get_calibration_laser_map_orig())
   new.set_deep_frame(cube.get_deep_frame().data)
