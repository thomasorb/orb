#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: sim.py

"""Low level functions used by the simulations."""

## Copyright (c) 2010-2020 Thomas Martin <thomas.martin.1@ulaval.ca>
## 
## This file is part of ORB
##
## ORB is free software: you can redistribute it and/or modify it
## under the terms of the GNU General Public License as published by
## the Free Software Foundation, either version 3 of the License, or
## (at your option) any later version.
##
## ORB is distributed in the hope that it will be useful, but WITHOUT
## ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
## or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public
## License for more details.
##
## You should have received a copy of the GNU General Public License
## along with ORB.  If not, see <http://www.gnu.org/licenses/>.

import logging
import numpy as np
import warnings

import orb.utils.fft
import orb.utils.vector
import orb.utils.spectrum
import orb.constants

def emccd_gain(real_counts, gain):
    """Simulate stochastic EMCCD multiplication gain (gamma distribution).

    :param real_counts: Number of input electrons (>= 0). Array or int.

    :param gain: Mean EM gain (>= 1 typically).

    :return: Output electrons after stochastic multiplication (numpy.ndarray).
    """
    real_counts = np.asarray(real_counts)

    # Initialize output
    observed = np.zeros_like(real_counts, dtype=float)

    # Mask for non-zero counts
    mask = real_counts > 0
 
    # Gamma distribution: shape = n, scale = gain
    # numpy uses: gamma(shape=k, scale=theta)
    observed[mask] = np.random.gamma(shape=real_counts[mask],
                                     scale=gain)

    return observed



def line_interf(sigma, step_nb, phi=0, symm=False, jitter=0.):
    """Simulate a simple line interferogram (a cosine)

    ZPD is on the first sample of the returned interferogram.

    :param sigma: line frequency (must be < step_nb/2)

    :param step_nb: Length of the interferogram

    :param phi: (Optional) Phase of the line (in radians) (default 0).

    :param symm: (Optional) If True, returned spectrum is symmetric,
      it has two times more steps - 1. Zpd position is equal to
      step_nb - 0.5.

    :param jitter: (Optional) Std of an OPD jitter. Must be a float
      between 0 and 1 (jitter distribution is normal, default 0.).

    :return: A numpy.ndarray with values between 0 and 1
    """
    RANDNB = 10000
    
    if sigma > step_nb / 2.: raise ValueError('Sigma must be < step_nb/2')
    if jitter > 0.:
        randnb = RANDNB
    else:
        randnb = 1
    
    a = np.zeros(step_nb, dtype=float)
    x = np.arange(step_nb, dtype=float) / (step_nb-1)

    for i in range(randnb):    
        if jitter != 0:
            rand = np.random.standard_normal(x.size) * jitter
            ix = x + np.where(rand <= 3*jitter, rand, 3*jitter) 
        else:
            ix = x
        
        a += np.cos(ix * sigma *2. * np.pi + phi) / 2. + 0.5
        
    a /= randnb
    
    if symm:
        return np.hstack((a[::-1][:-1], a))
    else:
        return a

def fft(interf, zp_coeff=2, apod=None, phase=None):
    """Basic Fourier Transform with zero-padding.

    Useful to compute a quick assumption-less FFT.

    ZPD is assumed to be on the first sample of the interferogram

    :param interf: interferogram

    :param zp_coeff: Zero-padding coefficient (2 by default)

    :param apod: Must be None: the apodization does not work anymore
      (default None).

    :param phase: (Optional) Phase vector in radians, added to the phase of
      the spectrum. It is interpolated on the size of the spectrum (default
      None).

    :return: axis, complex interferogram FFT
    """
    if zp_coeff < 1: raise ValueError('zero-padding coeff should be >= 1')
    step_nb = interf.shape[0]

    # remove mean
    interf = np.copy(interf) - np.nanmean(interf)

    # apodization
    if apod is not None:        
        apodf = orb.utils.fft.gaussian_window(apod, step_nb*2)[step_nb:]
        interf *= apodf

        
    # zero padding
    zp_nb = int(step_nb * zp_coeff)
    zp_interf = np.zeros(zp_nb, dtype=float)
    zp_interf[:step_nb] = interf

    # dft
    interf_fft = np.fft.fft(zp_interf)
    if phase is not None:
        interf_fft *= np.exp(1j * orb.utils.vector.interpolate_size(phase, interf_fft.shape[0], 1))
    interf_fft = interf_fft[:interf_fft.shape[0]//2+1]
    axis = np.linspace(0, (step_nb - 1)/2., interf_fft.shape[0])
    return axis, interf_fft
