Configuration and files
=======================

Instruments
-----------

Three instruments are defined: ``sitelle``, ``spiomm`` and ``thesee``. Most of the
classes take the keyword ``instrument``. It selects the configuration file
:file:`orb/data/config.[instrument].orb`, which contains the detector, the field of
view, the laser, the incident angles, the telescope, etc.

.. code-block:: python

   import orb.core

   tools = orb.core.Tools(instrument='sitelle')
   print(tools.config.CALIB_NM_LASER, tools.config.FIELD_OF_VIEW_1)

   # change a value for this object only
   tools = orb.core.Tools(instrument='sitelle', config={'NCPUS': 2})
   print(tools.config.NCPUS)

``NCPUS`` is the number of cores used by the parallel functions. 0 means all the
cores.

Data folder
-----------

The folder :file:`orb/data` contains, among others:

* :file:`filter_[name].hdf5`: transmission of a filter, with its step size and its
  folding order;
* :file:`optics_[name].hdf5` and :file:`phase_[name].hdf5`: transmission of the optics
  and high order phase in this filter;
* :file:`[instrument].cam[1|2].QE.hdf5`: quantum efficiency of the cameras;
* :file:`std_table.orb` and the folders :file:`STD_*`: spectra of the standard stars;
* :file:`sky_lines.orb` and :file:`skybg_50_10.dat`: emission of the sky.

Messages
--------

ORB uses the :py:mod:`logging` module of Python. To see the information messages:

.. code-block:: python

   import logging
   logging.getLogger().setLevel(logging.INFO)

To also write them in a file, use :py:class:`orb.core.Logger`.

Parallel computing
------------------

Some functions run in several processes (:py:class:`orb.utils.parallel.JobServer`). Put
the main part of a script in a block ``if __name__ == '__main__':``, otherwise the
processes would run the whole script again. It is not needed in a notebook.
