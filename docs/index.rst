.. Orb documentation master file, created by
   sphinx-quickstart on Sat May 26 01:02:35 2012.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.


ORB Documentation
##################

.. image:: logo.png
   :width: 35%
   :align: center

.. topic:: Welcome to ORB documentation !

   ORB is the kernel module for the whole suite of data reduction and
   analysis tools for SpIOMM_ and SITELLE_: ORBS_ (data reduction) and ORCS_
   (analysis of the spectral cubes). It is also used to simulate instruments, e.g.
   THÉSÉE.

   .. _SpIOMM:

   **SpIOMM** (*Spectromètre Imageur de l'Observatoire du Mont Mégantic*) is an astronomical instrument operating at Mont Mégantic_ (Québec, CANADA) designed to obtain the visible spectra of all the objects in a 12 arc minutes field of view.

   .. _SITELLE:

   **SITELLE** (Spectromètre-Imageur pour l’Étude en Long et en Large des raies d’Émission) is a larger version of SpIOMM operating at the CFHT_ (Canada-France-Hawaii Telescope, Hawaii, USA). See http://www.cfht.hawaii.edu/Instruments/Sitelle


Installation
------------

The archive and the installation instructions for ORB_ can be found on github:

https://github.com/thomasorb/orb

Getting started
---------------

.. toctree::
   :maxdepth: 2

   guide/index

Code documentation
------------------

.. toctree::
   :maxdepth: 4

   orb
	      

Tests and benchmarks
--------------------

The folder :file:`tests` contains a test suite, which also runs the examples of the user
guide, and a benchmark. See the file :file:`README.md` of the repository.

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`


.. _Mégantic: http://omm.craq-astro.ca/
.. _CFHT: http://www.cfht.hawaii.edu/
.. _Python: http://www.python.org/
.. _ORB: https://github.com/thomasorb/orb
.. _ORBS: https://github.com/thomasorb/orbs
.. _ORCS: https://github.com/thomasorb/orcs
