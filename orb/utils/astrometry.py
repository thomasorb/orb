#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: astrometry.py

"""Astrometry and photometry of the stars: 2D profiles, fit of the stars,
aperture photometry, alignment of the lists of stars, WCS registration and
SIP distortion.
"""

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
from scipy import optimize, interpolate, signal
import math
import numba
import numpy as np
import warnings
import astropy
import astropy.wcs as pywcs
import astropy.time
import astropy.coordinates
import astropy.units

import pandas
import os
import sys
    
import orb.utils.stats
import orb.utils.spectrum
import orb.utils.image
import orb.utils.vector
import orb.utils.parallel
import orb.utils.misc
import orb.utils.io
import orb.utils.validate

import copy



##################################################
#### COMPILED FUNCTIONS ##########################
##################################################

@numba.njit(cache=True, error_model="numpy")
def _fill_gaussian_array2d(arr, h, a, dx, dy, fwhm):
    """Compiled core of :py:meth:`~gaussian_array2d`

    :param arr: 2D array to fill (modified in place)
    :param h: Height
    :param a: Amplitude
    :param dx: X position of the center
    :param dy: Y position of the center
    :param fwhm: FWHM
    """
    w = fwhm / (2. * math.sqrt(2. * math.log(2.)))
    for ii in range(arr.shape[0]):
        for ij in range(arr.shape[1]):
            r = math.sqrt((ii - dx)**2 + (ij - dy)**2)
            arr[ii,ij] = h + a * math.exp(-r**2 / (2. * w**2))

@numba.njit(cache=True, error_model="numpy")
def _surface_value(dimx, dimy, xc, yc, rmin, rmax, sub_div):
    """Compiled core of :py:meth:`~surface_value`

    :param dimx: Size of the array along X
    :param dimy: Size of the array along Y
    :param xc: X position of the center of the annulus
    :param yc: Y position of the center of the annulus
    :param rmin: Minimum radius
    :param rmax: Maximum radius
    :param sub_div: Number of sub-pixels along each axis of a pixel

    :return: A 2D array: fraction of the surface of each pixel which is in
      the annulus
    """
    S = np.zeros((dimx, dimy))
    # center and radii in sub-pixels
    xc = (xc + 0.5) * sub_div - 0.5
    yc = (yc + 0.5) * sub_div - 0.5
    rmin *= sub_div
    rmax *= sub_div

    # surface of a pixel as a function of the number of its sub-pixels which
    # are in the annulus
    surface = np.zeros(sub_div**2 + 1)
    for ik in range(sub_div**2):
        surface[ik + 1] = surface[ik] + 1. / sub_div**2

    # Only the pixels crossed by a border of the annulus must be divided.
    # The others are completely in or out, given the distance of their
    # center and their half diagonal (+ a security margin)
    half_size = (sub_div - 1) / 2.
    half_diag = half_size * math.sqrt(2.) + 1e-3
    for ii in range(dimx):
        for ij in range(dimy):
            r = math.sqrt((ii * sub_div + half_size - xc)**2
                          + (ij * sub_div + half_size - yc)**2)
            if r + half_diag < rmin or r - half_diag > rmax:
                continue
            nb = 0
            if r - half_diag > rmin and r + half_diag < rmax:
                nb = sub_div**2
            else:
                for isub in range(ii * sub_div, (ii + 1) * sub_div):
                    for jsub in range(ij * sub_div, (ij + 1) * sub_div):
                        r = math.sqrt((isub - xc)**2 + (jsub - yc)**2)
                        if rmin <= r <= rmax: nb += 1
            S[ii, ij] = surface[nb]
    return S

@numba.njit(cache=True)
def _brute_photometry(im, star_list, kernel, box_size):
    """Compiled core of :py:meth:`~brute_photometry`

    :param im: Image
    :param star_list: Positions of the stars, an array of shape (n, 2)
    :param kernel: Weight of the pixels of the box around a star
    :param box_size: Size of the box. Stars which are too close to the
      borders are ignored.

    :return: Sum of the weighted fluxes of all the stars
    """
    total_flux = 0.
    for istar in range(star_list.shape[0]):
        ix = star_list[istar,0]
        iy = star_list[istar,1]
        if np.isnan(ix) or np.isnan(iy): continue
        x_min = int(ix - box_size // 2)
        y_min = int(iy - box_size // 2)
        if (ix + box_size < im.shape[0] and iy + box_size < im.shape[1]
            and x_min > 0 and y_min > 0):
            for ii in range(box_size):
                for ij in range(box_size):
                    val = im[x_min + ii, y_min + ij] * kernel[ii, ij]
                    if not np.isnan(val):
                        total_flux += val
    return total_flux

@numba.njit(cache=True, error_model="numpy")
def _get_stars_params(p, star_nb, center_x, center_y):
    """Return the parameters of each star of a multiple fit.

    :param p: Vector of all the parameters of the fit. The first
      parameters are those of the stars (star_nb heights, star_nb
      amplitudes, star_nb x, star_nb y, star_nb FWHM) and the last 7 are
      the covarying ones (see :py:meth:`~multi_fit_stars`).

    :param star_nb: Number of stars

    :param center_x: X position of the center of rotation

    :param center_y: Y position of the center of rotation

    :return: An array of shape (star_nb, 5): height, amplitude, x, y, FWHM.
    """
    params = np.empty((star_nb, 5))
    cov_p = p[5 * star_nb:]
    height, dx, dy, fwhm = cov_p[0], cov_p[1], cov_p[2], cov_p[3]
    zx, zy, angle = cov_p[4], cov_p[5], cov_p[6]
    for istar in range(star_nb):
        params[istar,0] = p[istar] + height
        params[istar,1] = p[star_nb + istar]
        params[istar,2], params[istar,3] = orb.utils.image._transform_A_to_B(
            p[2 * star_nb + istar], p[3 * star_nb + istar], -dx, -dy,
            math.radians(angle), 0., 0., center_x, center_y, zx, zy)
        # the covarying FWHM is best interpreted as the convolution of the
        # original gaussian with another gaussian psf: the FWHM of two
        # convoluted gaussians is the quadratic sum of their FWHM.
        params[istar,4] = math.sqrt(p[4 * star_nb + istar]**2 + fwhm**2)
    return params

@numba.njit(cache=True, error_model="numpy")
def _get_stars_residuals(frame, params, box_size, saturation):
    """Return the difference between the model of each star and the frame

    :param frame: Frame

    :param params: Stars parameters (see :py:meth:`~_get_stars_params`)

    :param box_size: Size of the box around a star (must be odd)

    :param saturation: If > 0, all the pixels above are set to NaN.

    :return: An array of shape (star_nb, box_size, box_size). Pixels out
      of the frame are set to NaN. If the box around the star is cut by a
      border, the remaining pixels are put at the beginning of the array.
    """
    dimx, dimy = frame.shape
    star_nb = params.shape[0]
    res = np.full((star_nb, box_size, box_size), np.nan)
    star = np.empty((box_size, box_size))
    hsz = box_size // 2
    for istar in range(star_nb):
        height, amplitude = params[istar,0], params[istar,1]
        x, y, fwhm = params[istar,2], params[istar,3], params[istar,4]
        if not (abs(x) < 1e9 and abs(y) < 1e9): continue # NaN or diverging
        ix = int(x)
        iy = int(y)
        _fill_gaussian_array2d(
            star, 0., amplitude, x - ix + box_size / 2. - 0.5,
            y - iy + box_size / 2. - 0.5, fwhm)
        x_min, x_max, y_min, y_max = orb.utils.image._get_box_coords(
            ix, iy, box_size, 0, dimx, 0, dimy)
        # first pixel of the box in the frame
        x0 = hsz - (ix - x_min)
        y0 = hsz - (iy - y_min)
        sizex = min(x_max - x_min, box_size - x0)
        sizey = min(y_max - y_min, box_size - y0)
        if (sizex <= 1 or sizey <= 1
            or x_min + sizex > dimx or y_min + sizey > dimy): continue
        for ii in range(sizex):
            for ij in range(sizey):
                data = frame[x_min + ii, y_min + ij]
                if saturation > 0. and data >= saturation: continue
                res[istar, ii, ij] = (star[x0 + ii, y0 + ij] + height) - data
    return res

##################################################
#### FUNCTIONS ###################################
##################################################

def gaussian_array2d(h, a, dx, dy, fwhm, nx, ny):
    """Return the 2D profile of a gaussian

    :param h: Height
    :param a: Amplitude
    :param dx: X position
    :param dy: Y position
    :param fwhm: FWHM
    :param nx: X dimension of the output array
    :param ny: Y dimension of the output array
    """
    arr = np.empty((int(nx), int(ny)), dtype=float)
    _fill_gaussian_array2d(arr, float(h), float(a), float(dx), float(dy),
                           float(fwhm))
    return arr

def moffat_array2d(h, a, dx, dy, fwhm, beta, nx, ny):
    """Return the 2D profile of a moffat

    :param h: Height
    :param a: Amplitude
    :param dx: X position
    :param dy: Y position
    :param fwhm: FWHM
    :param beta: Beta
    :param nx: X dimension of the output array
    :param ny: Y dimension of the output array
    """
    if not beta > 0.:
        return np.full((nx, ny), np.nan)
    alpha = fwhm / (2. * math.sqrt(2.**(1. / beta) - 1.))
    x, y = np.ogrid[0:nx, 0:ny]
    return h + a * (1. + ((x - dx)**2 + (y - dy)**2) / alpha**2)**(-beta)

def surface_value(dimx, dimy, xc, yc, rmin, rmax, sub_div):
    """Return an approximation of the surface value of a pixel given
    the min and max radius of an annulus in pixels.

    :param dimx: dimension of the box along x

    :param dimy: dimension of the box along y

    :param xc: center of the annulus along x

    :param yc: center of the annulus along y

    :param rmin: min radius of the annulus

    :param rmax: max radius of the annulus

    :param sub_div: Number of subdivisions to make (the higher,the
      better but the longer too)
    """
    return _surface_value(int(dimx), int(dimy), float(xc), float(yc),
                          float(rmin), float(rmax), int(sub_div))

def brute_photometry(im, star_list, kernel, box_size):
    """Return the sum of the flux of the stars of a list, weighted by a
    kernel. Stars too near the borders are not counted.

    :param im: Image

    :param star_list: Positions of the stars as an array of shape
      (star_nb, 2)

    :param kernel: Weight of the pixels of the box, an array of shape
      (box_size, box_size)

    :param box_size: Size of the box around each star.
    """
    return _brute_photometry(np.ascontiguousarray(im, dtype=float),
                             np.ascontiguousarray(star_list, dtype=float),
                             np.ascontiguousarray(kernel, dtype=float),
                             int(box_size))

##################################################
#### CLASS PSF ###################################
##################################################


class PSF(object):
    """General class of inheritance for point spread functions (PSFs)
    """
    params = None

    def __repr__(self):
        """Return the parameters of the profile as a string"""
        return(str(self.params))

    def array2d(self, nx, ny):
        """Return a 2D profile given the size of the returned
        array.
        
        :param nx: Length of the returned array along x axis
        :param ny: Length of the returned array along y axis
        """
        return self.varray2d(int(nx), int(ny))
    
    def varray2d(self, nx, ny):
        """Return a vectorized 2D profile given the size of the returned
        array.
        
        :param nx: Length of the returned array along x axis
        :param ny: Length of the returned array along y axis
        """
        return np.fromfunction(
            np.vectorize(self.psf2d), (int(nx), int(ny)))

    

##################################################
#### CLASS Moffat ################################
##################################################


class Moffat(PSF):
    """Class implementing the Moffat profile.

    This profile is useful to fit stars on CCD arrays.

    .. note:: The Moffat profile has been first proposed by Moffat
      (1969) A&A. The exact form of the equation used has been derived
      from Trujillo et al. (2001) MNRAS, 977. The PSF:

      :math:`f(x,y) = H + A \\times [1+(\\frac{r}{\\alpha})^2]^{-\\beta}`

      with,
      :math:`\\alpha = \\frac{\\text{FWHM}}{2\\sqrt{2^{1/\\beta} - 1}}`

      and,
      :math:`r = (x - dx)^2 + (y - dy)^2`
    
      The total flux F under the 2D profile is thus:
      :math:`F = A \\times \\frac{\\pi \\alpha^2}{\\beta - 1}`
    """

    input_params = list(['height', 'amplitude', 'x', 'y', 'fwhm', 'beta'])
    """Keys of the input parameters"""
    
    params = dict()
    """dictionary containing the parameters of the profile"""
    
    alpha = None # Alpha: coefficient defined from beta and FWHM

    def __init__(self, params):
        """Init Moffat profile parameters

        :param params: Input parameters of the Moffat profile. Input
          parameters can be given as a dictionary providing {'height',
          'amplitude', 'x', 'y', 'fwhm', 'beta'} or an array of 6
          elements stored in this order: ['height', 'amplitude', 'x',
          'y', 'fwhm', 'beta']
        """
        MAX_BETA = 30.
        self.params = dict()
        
        if isinstance(params, dict):
            if (set([key for key in params.keys()])
                & set(self.input_params) == set(self.input_params)):
                self.params['height'] = float(params['height'])
                self.params['amplitude'] = float(params['amplitude'])
                self.params['x'] = float(params['x'])
                self.params['y'] = float(params['y'])
                self.params['fwhm'] = abs(float(params['fwhm']))
                self.params['beta'] = float(params['beta'])
            else:
                raise ValueError("Input dictionary is not valid. You must provide a dictionary containing all those keys : %s"%str(self.input_params))

        elif (np.size(params) == np.size(self.input_params)):
            self.params['height'] = float(params[0])
            self.params['amplitude'] = float(params[1])
            self.params['x'] = float(params[2])
            self.params['y'] = float(params[3])
            self.params['fwhm'] = abs(float(params[4]))
            self.params['beta'] = float(params[5])

        else:
            raise ValueError('Invalid input parameters')


        if self.params['beta'] > MAX_BETA: self.params['beta'] = MAX_BETA

        # Computation of alpha
        # Beta must not be negative or too near 0
        if (self.params['beta'] > .1):
            self.alpha = (self.params['fwhm']
                          / (2. * np.sqrt(2.**(1. / self.params['beta']) - 1.)))
        else:
            self.alpha = np.nan

        self.params['flux'] = self.flux()

        # 1-D PSF function
        self.psf = lambda r: (
            self.params['height'] + self.params['amplitude']
            * (1. + (r/self.alpha)**2.)**(-self.params['beta']))
        
        # 2-D PSF function
        self.psf2d = lambda x, y: (
            self.psf(np.sqrt((x - self.params['x'])**2.
                             + (y - self.params['y'])**2.)))
        

    def flux(self):
        """Return the total flux under the 2D profile.
        """
        if self.params['beta'] != 1.:
            return (self.params['amplitude']
                    * ((math.pi * self.alpha**2.)
                       / (self.params['beta'] - 1.)))
        else:
            return np.nan

    def flux_error(self, amplitude_err, width_err):
        """Return flux error.
        
        :param amplitude_err: estimation of the amplitude error
        
        :param width_err: estimation of the width error

        .. warning:: Not implemented yet!
        """
        return np.nan

    def array2d(self, nx, ny):
        """Return a 2D profile given the size of the returned
        array.
        
        :param nx: Length of the returned array along x axis
        :param ny: Length of the returned array along y axis
        """
        return np.array(moffat_array2d(
            float(self.params['height']), float(self.params['amplitude']),
            float(self.params['x']), float(self.params['y']),
            float(self.params['fwhm']), self.params['beta'], int(nx), int(ny)))
    
##################################################
#### CLASS Gaussian ##############################
##################################################


class Gaussian(PSF):
    """Class implementing the gaussian profile

    .. note:: The Gaussian profile used here is:
      :math:`f(x,y) = H + A \\times \exp(\\frac{-r^2}{2 W^2})`

      and,
      :math:`r = (x - dx)^2 + (y - dy)^2`
      
      The total flux F under the 2D profile is:
      :math:`F = 2 \\pi A W^2`
    
    """


    input_params = list(['height', 'amplitude', 'x', 'y', 'fwhm'])
    """Keys of the input parameters"""
    
    params = dict()
    """dictionary containing the parameters of the profile"""
    
    width = None # Width = FWHM / abs(2.*sqrt(2. * log(2.)))


    def __init__(self, params):
        """Init Gaussian profile parameters

        :param params: Input parameters of the Gaussian profile. Input
          parameters can be given as a dictionary providing {'height',
          'amplitude', 'x', 'y', 'fwhm'} or an array of 5
          elements stored in this order: ['height', 'amplitude', 'x',
          'y', 'fwhm']
        """
        
        self.params = dict()
        if isinstance(params, dict):
            if (set([key for key in params.keys()])
                & set(self.input_params) == set(self.input_params)):
                self.params['height'] = float(params['height'])
                self.params['amplitude'] = float(params['amplitude'])
                self.params['x'] = float(params['x'])
                self.params['y'] = float(params['y'])
                self.params['fwhm'] = abs(float(params['fwhm']))
            else:
                raise ValueError("Input dictionary is not valid. You must provide a dictionary containing all those keys : %s"%str(self.input_params))

        elif (np.size(params) == np.size(self.input_params)):
            self.params['height'] = float(params[0])
            self.params['amplitude'] = float(params[1])
            self.params['x'] = float(params[2])
            self.params['y'] = float(params[3])
            self.params['fwhm'] =  abs(float(params[4]))

        else:
            raise ValueError('Invalid input parameters')


        self.width = self.params['fwhm'] / abs(2.*math.sqrt(2. * math.log(2.)))
        self.params['flux'] = self.flux()


        # 1-D PSF function
        self.psf = lambda r: (
            self.params['height'] + self.params['amplitude']
            * np.exp(-(r)**2./(2.*self.width**2.)))
        
        # 2-D PSF function
        self.psf2d = lambda x, y: (
            self.psf(np.sqrt((x-self.params['x'])**2.
                             +(y-self.params['y'])**2.)))
        

    def flux(self):
        """Return the total flux under the 2D profile.
        
        The total flux F under a 2D profile is :
        :math:`F = 2 \\pi A W^2`
        
        .. note:: Under a 1d profile the flux is :math:`F = \\sqrt{2\\pi}A W`
        """
        return 2. * self.params['amplitude'] * (self.width)**2 * math.pi

    def flux_error(self, amplitude_err, width_err):
        """Return flux error.
        
        :param amplitude_err: estimation of the amplitude error
        
        :param width_err: estimation of the width error
        """
        return self.flux() * math.sqrt(
            (amplitude_err / self.params['amplitude'])**2.
            + 2. * (width_err / self.width)**2.)
    
    def array2d(self, nx, ny):
        """Return a 2D profile given the size of the returned
        array.
        
        :param nx: Length of the returned array along x axis
        :param ny: Length of the returned array along y axis
        """
        return np.array(gaussian_array2d(float(self.params['height']),
                                                float(self.params['amplitude']),
                                                float(self.params['x']),
                                                float(self.params['y']),
                                                float(self.params['fwhm']),
                                                int(nx), int(ny)))

def mag(flux):
    """Return the instrumental magnitude of a given flux (magnitude 0
      is set to 1 e-)

    :param flux: Flux in e-
    """
    return np.where(flux > 0., -2.5 * np.log10(flux), np.nan)

def guess(star_box, pos=None, height=None, precise_pos=False):
    """Return an estimation of the star parameters.

    :param star_box: Sub-part of an image surrounding a star. The
      center of the star must be placed near the center of the
      box. The dimensions of the box must be greater than 3 times
      the FWHM of the star.

    :param pos: (Optional) Position guess as a tuple (x,y). Used to
      estimate amplitude (default None).

    :param height: (Optional) Guess of the background level. Used to
      estimate amplitude (default None).

    :param precise_pos: (Optional) If True, position is estimated from
      the marginal distribution of the PSF. Return a far better
      estimation if and only if the star is well centered in the box,
      i.e. if and only if the position of the star is already
      known. This can lead to errors when trying to find the star in
      the box, in this case precise_pos must be set to False (default
      False).

    :return: [height,amplitude,x,y,width]
    """
    if pos is not None:
        x_guess = pos[0]
        y_guess = pos[1]
    else:
        # Estimation of the position from the marginal distribution of the psf
        # [e.g. Howell 2006]
        if precise_pos:
            box_dimx = star_box.shape[0]
            box_dimy = star_box.shape[1]
            Ii = np.sum(star_box, axis=1)
            Jj = np.sum(star_box, axis=0)
            I = Ii - np.mean(Ii)
            nzi = np.nonzero(I > 0)
            J = Jj - np.mean(Jj)
            nzj = np.nonzero(J > 0)
            x_guess = np.sum((I[nzi])*np.arange(box_dimx)[nzi])/np.sum(I[nzi])
            y_guess = np.sum((J[nzj])*np.arange(box_dimy)[nzj])/np.sum(J[nzj])
            if np.isnan(x_guess):
                x_guess = np.argmax(np.sum(star_box, axis=1))
            if np.isnan(y_guess):
                y_guess = np.argmax(np.sum(star_box, axis=0))
        else:
            x_guess = np.argmax(np.sum(star_box, axis=1))
            y_guess = np.argmax(np.sum(star_box, axis=0))
            
    if height is not None:
        h_guess = height
    else:
        h_guess = sky_background_level(star_box)
        
    a_guess = star_box[int(x_guess), int(y_guess)] - h_guess
    fwhm_guess = float(min(star_box.shape)) * 0.2
    
    return [h_guess,a_guess,x_guess,y_guess,fwhm_guess]


def fit_star(star_box, profile_name='gaussian', fwhm_pix=None,
             amp=None, beta=3.5, height=None, pos=None,
             fix_height=False, fix_amp=False, fix_beta=True,
             fix_fwhm=False, fix_pos=False,
             fit_tol=1e-3, check=True, fwhm_min=0.5,
             check_reject=False, ron=10., dcl=0.,
             estimate_local_noise=True, precise_guess=False,
             saturation=None):

    """Fit a single star

    :param star_box: The box where the star has to be fitted.

    :param profile_name: (Optional) Name of the PSF profile to use to
      fit stars. May be 'gaussian' or 'moffat' (default 'gaussian').

    :param amp: (Optional) Amplitude guess, replace the value of the
      automatic estimation (default None).

    :param fwhm_pix: (Optional) Estimate of the FWHM in pixels. If
      None given FWHM is estimated to half the box size (default
      None).

    :param beta: (Optional) Beta parameter of the moffat psf. Used
      only if the fitted profile is a Moffat psf (default 3.5).

    :param height: (Optional) Height guess, replace the value of the
      automatic estimation (default None).

    :param pos: (Optional) Position guess as a tuple (x,y), replace
      the value of the automatic estimation (default None).

    :param fix_amp: (Optional) Fix amplitude parameter to its
      estimation (default False)

    :param fix_height: (Optional) Fix height parameter to its
      estimation (default False)

    :param fix_beta: (Optional) Fix beta to the given value (default
      True).

    :param fix_fwhm: (Optional) Fix FWHM to its estimation (default
      False).

    :param fix_pos: (Optional) Fix position parameters (x,y) at their
      estimated value (default False).

    :param fit_tol: (Optional) Tolerance on the paramaters fit (the
      lower the better but the longer too) (default 1e-2).

    :param check: (Optional) If True, check fit results for oddities
      (default True).

    :param fwhm_min: (Optional) Minimum valid FWHM [in pixel] of the
      fitted star (default 0.5)

    :param check_reject: (Optional) [Debug] If True, print the reason
      why a fit is rejected (default False).

    :param ron: (Optional) Readout noise in ADU/pixel (default
      10.). estimate_local_noise must be set to False for this noise
      to be taken into account.

    :param dcl: (Optional) Dark current level in ADU/pixel (default
      0.). estimate_local_noise must be set to False for this noise to
      be taken into account.

    :param estimate_local_noise: (Optional) If True, the level of
      noise is computed from the background pixels around the
      stars. ron and dcl are thus not used (default True).

    :param precise_guess: (Optional) If True, the fit guess will be
      more precise but this can lead to errors if the stars positions
      are not already well known (default False).

    :param saturation: (Optional) If not None, all pixels above the
      saturation level are removed from the fit (default None).

    :return: A dictionary with the fitted parameters (height, amplitude, x,
      y, fwhm, flux... and their uncertainties ``*_err``), snr, chi-square and
      reduced-chi-square. An empty list is returned if the fit failed or was
      rejected.
    """
    def get_background_noise(data, fwhm, posx, posy):
        """Estimate the noise of the background around the star"""
        FWHM_SKY_COEFF = 1.5
        SUB_DIV = 10
        # background noise is computed from the std of 'sky'
        # pixels around the object. The poisson noise is removed
        # because it is added when the real sigma is calculated.
        if fwhm is not None:
            # if FWHM is known sky pixels are considered to be at more
            # than 3 sigma of the guessed star position
            S_sky = surface_value(
                data.shape[0], data.shape[1],
                posx, posy, FWHM_SKY_COEFF * fwhm,
                max(data.shape[0], data.shape[1]), SUB_DIV)
            sky_pixels = data * S_sky
            sky_pixels = sky_pixels[np.nonzero(sky_pixels)]
        else:
            # else a sigma cut is made over the pixels to remove too
            # high values
            sky_pixels = orb.utils.stats.sigmacut(data, sigma=4.)

        mean_sky = orb.utils.stats.robust_mean(orb.utils.stats.sigmacut(
            sky_pixels, sigma=4.))
        if mean_sky < 0: mean_sky = 0
        background_noise = (
            orb.utils.stats.robust_std(sky_pixels)
            - np.sqrt(mean_sky))
   
        return background_noise
        
    def sigma(data, ron, dcl):
        """Uncertainty on each pixel"""
        # guessing sigma as sqrt(photon noise + readout noise^2 + dark
        # current level)
        return np.sqrt(abs(data) + (ron)**2. + dcl)
        
    def diff(free_p, free_i, fixed_p, profile, data, sig, saturation):
        """Residual between the model and the data"""
        data_dimx = data.shape[0]
        data_dimy = data.shape[1]
        params = fixed_p
        params[free_i] = free_p
        prof = profile(params)
        model = prof.array2d(data_dimx, data_dimy)
        result = (data - model) / sig
        if saturation is not None:
            result[np.nonzero(data >= saturation)] = np.nan
        result = result[np.nonzero(~np.isnan(result))]
        result = result[np.nonzero(~np.isinf(result))]
        return result.flatten()


    star_box = star_box.astype(float)
    if np.any(np.isnan(star_box)):
        return []
    if np.all(star_box == 0):
        return []

    # correct star_box level if the background level is < 0
    if np.median(star_box) < 0:
        level_correction = np.min(star_box)
        star_box -= level_correction
    else:
        level_correction = 0.

    # Get parameters guess
    guess_params = guess(star_box, pos=pos, height=height,
                         precise_pos=precise_guess)

    # Guessed params are replaced by given values (if not None)
    if height is not None:
        guess_params[0] = height
    if amp is not None:
        guess_params[1] = amp
    if fwhm_pix is not None:
        guess_params[4] = fwhm_pix
    if pos is not None:
        if np.size(pos) == 2:
            guess_params[2] = pos[0]
            guess_params[3] = pos[1]
        else:
            raise ValueError('Bad position guess : must be a tuple (x,y)')

    # local estimate of the noise
    if estimate_local_noise:
        ron = get_background_noise(star_box, fwhm_pix,
                                   guess_params[2], guess_params[3])
        dcl = 0.
        
    profile = get_profile(profile_name)

    if profile_name == 'moffat':
        guess_params = np.concatenate((guess_params, [beta]))
        
    guess_params = np.array(guess_params, dtype=float)

    fixed_params = np.copy(guess_params)
    masked_params = np.ones_like(guess_params, dtype=bool)
    if fix_height:
        masked_params[0] = False
    if fix_amp:
        masked_params[1] = False
    if fix_pos:
        masked_params[2] = False
        masked_params[3] = False
    if fix_fwhm:
        masked_params[4] = False
    if fix_beta and profile_name == 'moffat':
        masked_params[5] = False
    

    # only the free parameters are passed to the fit. The fixed ones are merged
    # back in diff()
    free_params = guess_params[np.nonzero(masked_params)]
    free_index = np.arange(guess_params.shape[0])[np.nonzero(masked_params)]
    fixed_params[np.nonzero(masked_params)] = np.nan

    try:
        fit_params = optimize.leastsq(diff, free_params,
                                      args=(free_index, fixed_params,
                                            profile, star_box, sigma(
                                                star_box, ron, dcl),
                                            saturation),
                                      maxfev=100, full_output=True,
                                      xtol=fit_tol)
    except Exception as e:
        #logging.debug('fit_star leastsq exception: {}'.format(e))
        pass
        return []
    
    if fit_params[-1] <= 4:
        fixed_params[free_index] = fit_params[0]
        cov_x = fit_params[1]
        fit_params = profile(fixed_params).params
        fit_params['fwhm_pix'] = fit_params['fwhm']
        
        # Check fit params for oddities
        if check:
            box_size = min(star_box.shape)
            if not fix_fwhm:
                if fit_params['fwhm_pix'] < fwhm_min:
                    if check_reject: logging.info('FWHM < fwhm_min')
                    return []
                if fit_params['fwhm_pix'] > box_size:
                    if check_reject: logging.info('FWHM > box_size')
                    return []
            if not fix_pos:
                if abs(fit_params['x'] - guess_params[2]) > box_size/2.:
                    if check_reject: logging.info('DX > box_size / 2')
                    return []
                if abs(fit_params['y'] - guess_params[3]) > box_size/2.:
                    if check_reject: logging.info('DY > box_size / 2')
                    return []
            if not fix_amp:
                if fit_params['amplitude'] < 0.:
                    if check_reject: logging.info('AMP < 0')
                    return []
            if not fix_amp and not fix_height:
                if ((fit_params['amplitude'] + fit_params['height']
                     - np.min(star_box))
                    < ((np.max(star_box) - np.min(star_box)) * 0.5)):
                    if check_reject: logging.info('AMP + HEI < 0.5 * max')
                    return []
                if ((fit_params['height'] + fit_params['amplitude']
                     - np.min(star_box))
                    < (np.median(star_box) - np.min(star_box))):
                    if check_reject: logging.info('AMP + HEI < median')
                    return []
        
        # reduced chi-square
        fit_params['chi-square'] = np.sum(
            diff([],[], fixed_params, profile, star_box,
                 sigma(star_box, ron, dcl), saturation)**2.)
            
        fit_params['reduced-chi-square'] = (
            fit_params['chi-square']
            / (np.size(star_box) - np.size(free_params)))

        # restore level correction:
        fit_params['height'] += level_correction
        fit_params['amplitude'] += level_correction

        # SNR estimation (from Mighell, MNRAS 361,3 (2005))
        S = fit_params['fwhm_pix']/(2. * math.sqrt(math.log(4)))
        Beta = 4. * math.pi * (S**2.)
        N = np.size(star_box)
        flux = fit_params['flux']
        background_noise = (math.sqrt(abs(fit_params['height'])
                                      + (ron)**2. + dcl))
        SNR = (flux / np.sqrt(
            flux + Beta * (1. + math.sqrt(Beta/N))**2.
            * (background_noise**2.)))
        fit_params['snr'] = SNR
        
        # error estimation
        fit_params['height_err'] = 0.
        fit_params['amplitude_err'] = 0.
        fit_params['x_err'] = 0.
        fit_params['y_err'] = 0.
        fit_params['fwhm_err'] = 0.
        if profile_name == 'moffat':
            fit_params['beta_err'] = 0.
        fit_params['flux_err'] = 0.

        if cov_x is not None:
            cov_x *= fit_params['reduced-chi-square']
            for ip in range(len(free_index)):
                err = math.sqrt(abs(cov_x[ip,ip]))
                if free_index[ip] == 0:
                    fit_params['height_err'] = err
                elif free_index[ip] == 1:
                    fit_params['amplitude_err'] = err
                elif free_index[ip] == 2:
                    fit_params['x_err'] = err
                elif free_index[ip] == 3:
                    fit_params['y_err'] = err
                elif free_index[ip] == 4:
                    fit_params['fwhm_err'] = err
                elif free_index[ip] == 5 and profile_name == 'moffat':
                    fit_params['beta_err'] = err
            fit_params['flux_err'] = profile(fixed_params).flux_error(
                fit_params['amplitude_err'],
                fit_params['fwhm_err']/(2. * math.sqrt(math.log(4))))
        else:
            return []
        
        return fit_params
        
    else:
        return []

def aperture_photometry(star_box, fwhm_guess, background_guess=None,
                        background_guess_err=0.,
                        aper_coeff=3., warn=True, x_guess=None,
                        y_guess=None, return_surfaces=False,
                        aperture_surface=None, annulus_surface=None):
    """Return the aperture photometry of a star centered in a star box.

    :param star_box: Star box

    :param fwhm_guess: Guessed FWHM. Used to get the aperture radius.

    :param background_guess: (Optional) If not None, this guess is
      used instead of the background determination in an annulus
      around the star (default None).

    :param background_guess_err: (Optional) Error on the background
      guess. Used to compute the aperture photometry error (default 0.).

    :param aper_coeff: (Optional) Aperture coefficient. The aperture
      radius is Rap = aper_coeff * FWHM. Better when between 1.5 to
      reduce the variation of the collected photons with varying FWHM
      and 3. to account for the flux in the wings (default 3., better
      for Moffat stars with a high SNR).

    :param warn: (Optional) If True, print a warning when the background cannot
      be well estimated (default True).

    :param x_guess: (Optional) position of the star along x axis. If
      None, star is assumed to lie at the very center of the frame
      (default None).

    :param y_guess: (Optional) position of the star along y axis. If
      None, star is assumed to lie at the very center of the frame
      (default None).

    :param return_surfaces: (Optional) If True returns also the
      aperture_surface and annulus_surface computed. Useful if
      multiple stars with the same FWHM must be done (default False).

    :param aperture_surface: (Optional) Pre-computed
      aperture_surface. Accelerate the process for multiple stars with
      the same FWHM but must be used with caution. aper_coeff is of no
      use if aperture_surface if given (default None). See
      :py:meth:`orb.utils.astrometry.multi_aperture_photometry`.

    :param annulus_surface: (Optional) Pre-computed
      annulus_surface. Accelerate the process for multiple stars with
      the same FWHM but must be used with caution. aper_coeff is of no
      use if annulus_surface if given (default None). See
      :py:meth:`orb.utils.astrometry.multi_aperture_photometry`.

    :return: A Tuple (flux, flux_error, aperture surface,
      bad_estimation_flag). If the estimation is bad,
      bad_estimation_flat is set to 1, else it is set to 0.
    
    .. note:: Best aperture for maximum S/N: 1. FWHM (Howell 1989,
      Howell 1992). But that works only when the PSF is well sampled
      which is not always the case so a higher aperture coefficient
      may be better. More over, to get exact photometry the result
      must be corrected by aperture growth curve for the 'missing
      light'. A coefficient of 1.27 FWHM corresponds to 3 sigma and
      collects more than 99% of the light if the star is a pure
      Gaussian. A coefficient of 3 for Moffat stars reduces the
      variations of the proportion of collected photons when the FWHM
      is changing and seems to be the best.

    .. note:: Best radius for sky background annulus is determined
      from this rule of thumb: The number of pixels to estimate the
      background must be al least 3 times the number of pixel in the
      aperture (Merline & Howell 1995). Choosing the aperture radius
      coefficient(Cap) as Rap = Cap * FWHM and the inner radius
      coefficient (Cin) as Rin = Cin * FWHM, gives the outer radius
      coefficient (Cout): Cout = sqrt(3*Cap^2 + Cin^2)

    .. warning:: The star MUST be at the center (+/- 1 pixel) of the
      star box.

    .. seealso:: :py:meth:`orb.utils.astrometry.multi_aperture_photometry`
    """
    MIN_APER_SIZE = 0.5 # Minimum warning flux coefficient in the
                        # aperture
    
    C_AP = aper_coeff # Aperture coefficient
    
    C_IN = C_AP + 1. # Inner radius coefficient of the bckg annulus
    
    MIN_BACK_COEFF = 5. # Minimum percentage of the pixels in the
                        # annulus to estimate the background
                        
    SUR_VAL_COEFF = 10 # Number of pixel division to estimate the
                       # surface value

    # Outer radius coefficient of the annulus
    C_OUT = math.sqrt((MIN_BACK_COEFF*C_AP**2.) + C_IN**2.)
    
    bad = 0        
    box_dimx = star_box.shape[0]
    box_dimy = star_box.shape[1]
    if x_guess is None:
        x_guess = box_dimx / 2. - 0.5
    if y_guess is None:
        y_guess = box_dimy / 2. - 0.5
                                     
    # Aperture radius
    aper_rmax = C_AP * fwhm_guess

    # Get approximate pixels surface value of the pixels for the aperture
    if aperture_surface is None or aperture_surface.shape != (box_dimx, box_dimy):
        aperture_surface = surface_value(
            box_dimx, box_dimy,
            x_guess, y_guess,
            0., aper_rmax, SUR_VAL_COEFF)
    # saved for clean output if return_surfaces is True
    base_aperture_surface = np.copy(aperture_surface) 
    
    aperture_surface[np.nonzero(np.isnan(star_box))] = 0.
    aperture = star_box * aperture_surface
    total_aperture = np.nansum(aperture)
    
    # compute number of nans
    aperture[np.nonzero(aperture_surface == 0.)] = 0.
    aperture_nan_nb = np.sum(np.isnan(aperture))
    
    
    if np.nansum(aperture_surface) < MIN_APER_SIZE:
        if warn:
            logging.warning('Not enough pixels in the aperture')
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    
    # Estimation of the background
    if background_guess is None:
        ann_rmin = math.floor(C_IN * fwhm_guess) + 0.5

        # C_OUT definition just does not work well at small radii, so the
        # outer radius has to be enlarged until we have a good ratio of
        # background counts
        ann_rmax = math.ceil(C_OUT * fwhm_guess) + 1
        not_enough = True
        while not_enough:
            if annulus_surface is None or annulus_surface.shape != (box_dimx, box_dimy):
                annulus_surface = np.copy(surface_value(
                    box_dimx, box_dimy,
                    x_guess, y_guess,
                    ann_rmin, ann_rmax,
                    SUR_VAL_COEFF))
            # saved for clean output if return_surfaces is True
            base_annulus_surface= np.copy(annulus_surface)
            
            annulus_surface[np.nonzero(annulus_surface < 1.)] = 0. # no partial pixels are used
       
            if (np.sum(annulus_surface) >
                float(MIN_BACK_COEFF) *  np.sum(aperture_surface)):
                not_enough = False
            elif ann_rmax >= min(box_dimx, box_dimy) / 2.:
                not_enough = False
            else:
                ann_rmax += 0.5
                annulus_surface = None

        # background in counts / pixel
        if (np.sum(annulus_surface) >
            float(MIN_BACK_COEFF) *  np.nansum(aperture_surface)):
            background_pixels = star_box[np.nonzero(annulus_surface)]
            # background level is computed from the mode of the sky
            # pixels distribution
            background, background_err = sky_background_level(
                background_pixels, return_error=True)
            
        else:
            background_pixels = orb.utils.stats.sigmacut(star_box)
            background = orb.utils.stats.robust_mean(background_pixels)
            background_err = (orb.utils.stats.robust_std(background_pixels)
                              / math.sqrt(np.size(background_pixels)))
            
            if warn:
                logging.warning('Estimation of the background might be bad')
                bad = 1
    else:
        background = background_guess
        background_err = background_guess_err

    aperture_flux = total_aperture - (background *  np.nansum(aperture_surface))
    aperture_flux_error = background_err * np.nansum(aperture_surface)

    returns = (aperture_flux, aperture_flux_error,
               np.nansum(aperture_surface), bad,
               background, background_err)
    if not return_surfaces:
        return returns
    else:
        return returns, base_aperture_surface, base_annulus_surface


def multi_aperture_photometry(frame, pos_list, fwhm_guess_pix,
                              aper_coeff=3., detect_fwhm=False,
                              silent=False):
    """Aperture photometry of multiple sources in a frame.

    :param frame: Frame

    :param pos_list: List of the positions of the sources

    :param fwhm_guess_pix: Initial guess on the FWHM of the sources.

    :param aper_coeff: (Optional) Aperture coefficient used for
      photometry (default 3.).

    :param detect_fwhm: (Optional) Not implemented, must be False.

    :param silent: (Optional) Silent function if True (default False).

    :return: A list with one dictionary of results by source, see
      :py:func:`~orb.utils.astrometry.aperture_photometry`.
    """
    PHOT_BOXSZ_COEFF = 17
    pos_list = np.array(pos_list)
    if detect_fwhm:
        raise NotImplementedError('the FWHM must be given')

    fwhm_err = np.full(pos_list.shape[0], np.nan, dtype=float)

    if np.size(fwhm_guess_pix) <= 1:
        temp_arr = np.empty(pos_list.shape[0], dtype=float)
        temp_arr.fill(fwhm_guess_pix)
        fwhm_guess_pix = temp_arr

    results = list()
    pos_list = np.array(pos_list)
    aper_surf = None
    annu_surf = None
    for istar in range(pos_list.shape[0]):
        ix, iy = pos_list[istar, :2]
        x_min, x_max, y_min, y_max = orb.utils.image.get_box_coords(
            ix, iy, int(np.nanmedian(fwhm_guess_pix)*PHOT_BOXSZ_COEFF),
            0, frame.shape[0],
            0, frame.shape[1])
        star_box = frame[x_min:x_max, y_min:y_max]
        photom_result, aper_surf, annu_surf = aperture_photometry(
            star_box, fwhm_guess_pix[istar], aper_coeff=aper_coeff,
            return_surfaces=True, aperture_surface=aper_surf,
            annulus_surface=annu_surf)
        
        results.append({'aperture_flux':photom_result[0],
                        'aperture_flux_err':photom_result[1],
                        'aperture_surface':photom_result[2],
                        'aperture_flux_bad':photom_result[3],
                        'aperture_background':photom_result[4],
                        'aperture_background_err':photom_result[5],
                        'fwhm_pix':fwhm_guess_pix[istar],
                        'fwhm_pix_err':fwhm_err[istar]})
    return results

def radial_profile(a, xc, yc, rmax):
    """Return the average radial profile on a region of a 2D array.

    :param a: A 2D array
    
    :param xc: Center of the profile along x axis
    
    :param yc: Center of the profile along y axis
    
    :param rmax: Radius of the profile

    :return: (R axis, V axis). A tuple of 2 vectors giving the radius
      axis and the corresponding values axis.
    """
    
    xmin = int(math.floor(xc-rmax))
    if xmin < 0: xmin = 0
    xmax = int(round(xc+rmax+1))
    if xmax > a.shape[0]: xmax = a.shape[0]
    ymin = int(math.floor(yc-rmax))
    if ymin < 0: ymin = 0
    ymax = int(round(yc+rmax+1))
    if ymax > a.shape[0]: ymax = a.shape[1]

    # collecting pixels values and their respective radius
    r_list = dict()
    for ii in range(xmin, xmax):
        for ij in range(ymin, ymax):
            r = np.sqrt(float(ii-xc)**2 + float(ij-yc)**2)
            v = a[ii,ij]
            if r in r_list:
                r_list[r] += list([v])
            else:
                r_list[r] = list([v])
            
    # reducing the list by averaging the values for each different radius
    reduced_r_list = list()
    for ir in r_list:
        reduced_r_list.append((ir, np.mean(r_list[ir]), len(r_list[ir])))

    reduced_r_list = np.array(reduced_r_list,
                              dtype=[('r', float), ('v', float), ('n', float)])
    reduced_r_list = np.sort(reduced_r_list, order='r')
    r_axis = np.array([reduced_r_list[ik][0]
                       for ik in range(reduced_r_list.shape[0])])
    v_axis = np.array([reduced_r_list[ik][1]
                       for ik in range(reduced_r_list.shape[0])])

    return (r_axis, v_axis)


def sky_background_level(im, smooth_coeff=0.1, return_mode=False, bins=25,
                         return_error=False):
    """Return the level of the sky background based on the maximum of
    the histogram of the pixels distribution in the image.

    :param im: Image.

    :param smooth_coeff: (Optional) the smoothing degree, i.e. the
      number of smoothing points is defined by smooth_coeff *
      size(histogram) (default 0.05). If smooth_coeff <= 0. no
      smoothing is applied.

    :param return_mode: (Optional) If True the returned value is the
      mode (an entire value for a distribution of integers). If False,
      return the mean of a sigmacut realized around the mode (a
      fractional value, generally more precise).

    :param bins: (Optional) Number of bins for the histogram (default
      20).

    :param return_error: (Optional) If True, the error on the
      estimation is returned (default False).
    """
    sig_im = orb.utils.stats.sigmacut(im, sigma=2.5)
    hist, bin_edges = np.histogram(sig_im, bins=bins)
    
    if np.size(hist) == 0.:
        logging.warning(
            'Bad sky histogram: returning median of the distribution')
        return np.median(im)
    if smooth_coeff > 0.:
        hist = orb.utils.vector.smooth(
            hist, deg=int(smooth_coeff * bins) + 1,
            kind='gaussian_conv')
    index_max = np.argmax(hist)
    mode = (bin_edges[index_max] + bin_edges[index_max+1]) / 2.
    im_cut = orb.utils.stats.sigmacut(im, sigma=2.5, central_value=mode)
    if not return_error:
        return orb.utils.stats.robust_mean(im_cut)
    else:
        return orb.utils.stats.robust_mean(im_cut), (orb.utils.stats.robust_std(im_cut)
                                                 / math.sqrt(np.size(im_cut)))

def compute_radec_pm(ra_deg, dec_deg, pm_ra_mas, pm_dec_mas, yr):
    """Compute RA/DEC in degrees with proper motion values.

    :param ra_deg: RA in degrees

    :param dec_deg: DEC in degrees

    :param pm_ra_mas: Proper motion along RA axis in mas/yr (cos of declination)

    :param pm_dec_mas: Proper motion along DEC axis in mas/yr

    :param yr: Number of years

    :return: A tuple (ra, dec) in degrees
    """
    coords = astropy.coordinates.SkyCoord(
        ra=ra_deg * astropy.units.deg,
        dec=dec_deg * astropy.units.deg,
        distance=200 * astropy.units.pc,
        pm_ra_cosdec=pm_ra_mas * astropy.units.mas/astropy.units.yr,
        pm_dec= pm_dec_mas * astropy.units.mas/astropy.units.yr,
        obstime=astropy.time.Time(2000, format='decimalyear'))
    
    coords = coords.apply_space_motion(dt=yr*astropy.units.yr)
    if np.size(coords.ra.deg) == 1:
        return float(coords.ra.deg), float(coords.dec.deg)
    else:
        return coords.ra.deg, coords.dec.deg

def ra2deg(ra):
    """Convert RA in sexagesimal format to degrees.

    :param ra: RA in sexagesimal format

    :return: RA in degrees
    """
    if not isinstance(ra, str):        
        ra = np.array(ra, dtype=float)
        if (ra.shape == (3,)):    
            ra = '{}:{}:{}'.format(int(ra[0]), int(ra[1]), ra[2])
        else:
            raise TypeError('badly formatted input coordinates: {}'.format(ra))

    return astropy.coordinates.SkyCoord(ra, 0, unit=astropy.units.hourangle).ra.deg

def dec2deg(dec):
    """Convert DEC in sexagesimal format to degrees.

    :param dec: DEC in sexagesimal format

    :return: DEC in degrees
    """
    if not isinstance(dec, str):
        try:
            dec = list(dec)
        except TypeError:
            raise TypeError('badly formatted input coordinates: {}'.format(dec))
        assert len(dec) == 3, 'badly formatted input coordinates: {}'.format(dec)
        
        for i in range(len(dec)):
            dec[i] = str(dec[i])
            dec[i] = dec[i].replace('+-', '-')
        dec = '{}:{}:{}'.format(int(float(dec[0])), int(float(dec[1])), float(dec[2]))
        
    return astropy.coordinates.SkyCoord(0, dec, unit=astropy.units.degree).dec.deg

def deg2ra(deg, string=False):
    """Convert RA in degrees to sexagesimal.

    :param deg: RA in degrees
    :param string: (Optional) If True, a string H:M:S is returned (default
      False).

    :return: A list [hours, minutes, seconds] or a string.
    """
    c = astropy.coordinates.SkyCoord(deg, 0, unit='deg')
    hms = c.ra.hms
    if not string:
        return [hms.h, hms.m, hms.s]
    else:
        return "%d:%d:%.2f" % (hms.h, hms.m, hms.s)

def deg2dec(deg, string=False):
    """Convert DEC in degrees to sexagesimal.

    :param deg: DEC in degrees
    :param string: (Optional) If True, a string D:M:S is returned (default
      False).

    :return: A list [degrees, minutes, seconds] or a string.
    """
    c = astropy.coordinates.SkyCoord(0, deg, unit='deg')
    dms = c.dec.dms
    if not string:
        return [dms.d, dms.m, dms.s]
    else:
        return "%d:%d:%.2f" % (dms.d, dms.m, dms.s)
    
def transform_star_position_A_to_B(star_list_A, params, rc, zoom_factor,
                                   sip_A=None, sip_B=None):
    """Transform star positions in camera A to the positions in camera
    B given the transformation parameters.

    Optionally SIP distorsion parameters can be given.

    The transformation steps are::

      dist_pix_camA -> perf_pix_camA -> geometric transformation_A2B
      -> perf_pix_camB -> dist_pix_camB

    :param star_list_A: List of star coordinates in the cube A.

    :param params: Transformation parameters [dx, dy, dr, da, db].

    :param rc: Rotation center coordinates.

    :param zoom_factor: Zooming factor between the two cameras. Can be
      a couple (zx, zy).

    :param sip_A: (Optional) pywcs.WCS instance containing SIP
      parameters of the frame A (default None).

    :param sip_B: (Optional) pywcs.WCS instance containing SIP
      parameters of the frame B (default None).

    :return: The transformed list of positions
    """
    if not isinstance(star_list_A, np.ndarray):
        star_list_A = np.array(star_list_A)
    if star_list_A.dtype != np.dtype(float):
        star_list_A.astype(float)

    if rc is None: raise ValueError('rc must be tuple (x,y)')
    # targetx, targety, deltax, deltay, targetra, targetdec, rotation
    wcsA_params = [rc[0], rc[1], 1e-4, 1e-4, 0., 0., 0.]
    wcsA = orb.utils.astrometry.create_wcs(*wcsA_params, sip=sip_A)
    wcsB = transform_wcs(wcsA, params, rc, zoom_factor, sip=sip_B, wcs_params=wcsA_params)
    
    # pixel def set to 1 here (like in transform_wcs())
    return np.squeeze(wcsB.all_world2pix(wcsA.all_pix2world(star_list_A, 1), 1))

def transform_wcs(wcs, params, rc, zoom_factor, sip=None, wcs_params=None):
    """Gometric transformation of a wcs

    :param wcs: wcs.

    :param params: Transformation parameters [dx, dy, dr, da, db].

    :param rc: Rotation center coordinates.

    :param zoom_factor: Zooming factor between the two cameras. Can be
      a couple (zx, zy).

    :param sip: (Optional) pywcs.WCS instance containing SIP
      parameters of the output wcs (default None).

    :param wcs_params: If already computed, accelerates the
      process. Must be obtained with compute_wcs_parameters(wcs).

    :return: The transformed WCS
    """
    if np.size(zoom_factor) == 2:
        zx = zoom_factor[0]
        zy = zoom_factor[1]
    else:
        zx = float(zoom_factor)
        zy = float(zoom_factor)

    # the 1 here is very important ;) and the wcs_pix2world instead of
    # all_pix2world also !! because the sip must not be used to create
    # the new wcs. SIP is added later on.
    rcdeg = np.squeeze(wcs.wcs_pix2world([rc], 1)) 

    if wcs_params is None:
        wcs_params = get_wcs_parameters(wcs)
        
    deltax = zx * np.cos(np.deg2rad(params[3])) * wcs_params[2]
    deltay = zy * np.cos(np.deg2rad(params[4])) * wcs_params[3]

    if sip is None:
        sip = copy.copy(wcs)

    wcsB = create_wcs(
        np.array(rc[0]) + params[0],
        np.array(rc[1]) + params[1],
        deltax, deltay, rcdeg[0], rcdeg[1],
        wcs_params[6] + params[2], sip=sip)

    if rc[0] != wcs_params[0] or rc[1] != wcs_params[1]:
        wcsBp = get_wcs_parameters(wcsB, fix_rc=wcs_params[0:2])
        wcsB = create_wcs(*wcsBp, sip=sip)
    
    return wcsB
       
def bin_wcs(wcs, binning):
    """Return a binned wcs

    :param wcs: astropy.wcs.WCS instance
    :param binning: Binning factor. Must be > 1 (converted to an integer).
    """
    assert binning > 1, 'binning must be > 1'
    assert isinstance(wcs, astropy.wcs.WCS), 'WCS must be an astropy.wcs.WCS instance'
    binning = int(binning)
    wcsp = get_wcs_parameters(wcs)
    wcsp[0] /= binning
    wcsp[1] /= binning
    wcsp[2] *= binning
    wcsp[3] *= binning
    wcs = create_wcs(*wcsp, sip=wcs)

    
    return wcs

def bin_header(hdr, binning):
    """Return a FITS header with the WCS of the binned image.

    :param hdr: astropy.io.fits.Header instance (modified in place)

    :param binning: Binning factor. Must be > 1 (converted to an integer).
    """
    assert binning > 1, 'binning must be > 1'
    wcs = bin_wcs(astropy.wcs.WCS(hdr), binning)
    
    # remove old CD matrix in case because WCS converts CD to PC
    for ikey in ['CD1_1', 'CD1_2', 'CD2_1', 'CD2_2']:
        if ikey in hdr:
            del hdr[ikey]
            
    hdr.update(wcs.to_header())
    return hdr
    

def get_profile(profile_name):
    """Return the PSF profile class corresponding to the given profile name.

    :param profile_name: The name of the PSF profile. Must be 'moffat'
      or 'gaussian'.
    
    """
    if profile_name == 'gaussian':
        return Gaussian
    elif profile_name == 'moffat':
        return Moffat
    else:
        raise ValueError("Bad profile name (%s) ! Profile name must be 'gaussian' or 'moffat'"%str(profile_name))
    
def multi_fit_stars(frame, pos, box_size, height_guess=np.nan,
                    fwhm_guess=np.nan, cov_height=False, cov_pos=True,
                    cov_fwhm=True, fix_height=False, fix_pos=False,
                    fix_fwhm=False, fit_tol=1e-3, ron=np.nan, dcl=np.nan,
                    enable_zoom=False, enable_rotation=False,
                    estimate_local_noise=True, saturation=0, sip=None):
    """Fit multiple stars at the same time.

    Useful if the relative positions of the stars are well known. In
    this case the pattern of position can be shifted, zoomed and
    rotated in order to be adjusted to the stars in the frame.

    Other covarying parameters can be the height and the FWHM.

    :param frame: Frame

    :param pos: array of stars positions of shape [[x1, y1], [x2, y2] ...]

    :param box_size: Size of the box around a single star

    :param height_guess: (Optional) Initial guess on the height
      parameter (default NaN).

    :param fwhm_guess: (Optional) Initial guess on the FWHM parameter
      must a numpy.ndarray.

    :param cov_height: (Optional) If True, height is considered to be
      the same for all the stars. It is then a covarying parameter
      (default False).

    :param cov_pos: (Optional) If True, shift along x and y is
      considered as the same for all the stars. dx and dy are thus 2
      covarying parameters (default True).

    :param cov_fwhm: (Optional) If True, FWHM is considered to be the
      same for all the stars. It is then a covarying parameter
      (default True).

    :param fix_height: (Optional) If True, height is fixed to its
      guess (default False).

    :param fix_pos: (Optional) If True, x and y are fixed to the position
      guess given by pos (default False).

    :param fix_fwhm: (Optional) If True, FWHM is fixed to its guess
      (default False).

    :param fit_tol: (Optional) Tolerance on the fit (default 1e-3).

    :param ron: (Optional) Readout noise. If given and if
      estimate_local_noise is set to False the readout noise is fixed
      to the given value. If not given the ron is guessed from the
      background around the stars (default NaN).

    :param dcl: (Optional) Dark current level. If given and if
      estimate_local_noise is set to False the dark current level is
      fixed to the given value. If not given the dark current level is
      fixed to 0. (default NaN)

    :param enable_zoom: (Optional) If True the position pattern can be
      zoomed (default False).

    :param enable_rotation: (Optional) If True the position pattern
      can be rotated (default False).

    :param estimate_local_noise: (Optional) If True, the level of
      noise is computed from the background pixels around the
      stars. ron and dcl parameters are thus not used (default True).

    :param saturation: (Optional) If not 0, all pixels above the
      saturation level are removed from the fit (default 0).

    :param sip: (Optional) A pywcs.WCS instance containing SIP
      distorsion correction (default None).

    :return: A dict containing the fitted parameters (key
      'stars-params', an array of shape (star_nb, 5): height, amplitude,
      x, y, FWHM), their uncertainties ('stars-params-err'), the chi
      square and the covarying parameters or an empty list if the fit
      failed.
    """
    FWHM_SKY_COEFF = 1.5
    SUB_DIV = 10
    PARAMS_NB = 5 # height, amplitude, x, y, fwhm
    COV_PARAMS_NB = 7 # height, dx, dy, fwhm, zoom x, zoom y, rotation

    frame = np.array(frame, dtype=float) # copied, it may be modified
    pos = np.asarray(pos, dtype=float)
    dimx, dimy = frame.shape

    # stars out of the frame are not fitted
    fitted_stars = np.nonzero((pos[:,0] > 0.) & (pos[:,0] < dimx)
                              & (pos[:,1] > 0.) & (pos[:,1] < dimy))[0]
    star_nb = fitted_stars.size

    if star_nb == 0 or np.all(np.isnan(frame)):
        return []

    # avoid negative values by adding a height level to the frame
    added_height = max(0., -np.nanmin(frame))
    frame += added_height

    # box size must be odd
    box_size = int(box_size)
    if box_size % 2 == 0: box_size += 1

    saturation = float(saturation)
    height_guess = float(height_guess)

    fwhm_guess = np.array(fwhm_guess, dtype=float)
    fwhm_guess[np.isnan(fwhm_guess)] = box_size / 3.

    # initial parameters
    stars_p = np.zeros((star_nb, PARAMS_NB), dtype=float)
    stars_p[:,4] = fwhm_guess
    stars_p[:,2:4] = pos[fitted_stars]

    # precise determination of the initial shift from the marginal
    # distribution of the psf [e.g. Howell 2006]
    boxes = _get_stars_residuals(frame, stars_p, box_size, saturation)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        boxes /= np.nanmax(boxes, axis=(1,2), keepdims=True)

    def guess_shift(marginal):
        """Estimate the shift of the stars along one axis"""
        marginal = np.abs(marginal)
        marginal = marginal - np.min(marginal)
        shift_arg = np.argmax(marginal) - box_size / 2.
        channels = np.arange(box_size, dtype=float)
        marginal *= orb.utils.spectrum.gaussian1d(
            channels, 0., 1., box_size / 2. - 0.5, box_size / 2.)
        ok = marginal > 0.
        if not np.any(ok): return shift_arg
        shift = (np.sum(marginal[ok] * channels[ok]) / np.sum(marginal[ok])
                 - box_size / 2.)
        # far from the center the arg-based guess is generally better
        if np.isnan(shift) or abs(shift) > box_size / 4.:
            return shift_arg
        return shift

    dx_guess = guess_shift(
        np.nansum(np.swapaxes(boxes, 0, 1).reshape((box_size, -1)), axis=1))
    dy_guess = guess_shift(
        np.nansum(boxes.reshape((-1, box_size)), axis=0))

    # the covarying fwhm starts at 1 for a quadratic sum
    cov_p = np.array([0., 0., 0., 1., 1., 1., 0.])
    if cov_pos:
        cov_p[1:3] = dx_guess, dy_guess
    else:
        stars_p[:,2] += dx_guess
        stars_p[:,3] += dy_guess

    # background and amplitude guess
    frame_mask = np.zeros(frame.shape, dtype=bool)
    for istar in range(star_nb):
        ix = stars_p[istar,2] + cov_p[1]
        iy = stars_p[istar,3] + cov_p[2]
        x_min, x_max, y_min, y_max = orb.utils.image.get_box_coords(
            ix, iy, box_size, 0, dimx, 0, dimy)
        frame_mask[x_min:x_max, y_min:y_max] = True
        box = frame[x_min:x_max, y_min:y_max]

        # the 3 most intense pixels are skipped to determine the max
        # in the box to avoid errors due to a cosmic ray.
        amp_guess = np.nanmax(np.sort(box, axis=None)[:-3])
        if np.isnan(amp_guess): amp_guess = 1.

        # the background is guessed from the 'sky pixels'
        sky_pixels = box * surface_value(
            box.shape[0], box.shape[1], ix - x_min, iy - y_min,
            FWHM_SKY_COEFF * np.nanmedian(fwhm_guess), max(box.shape), SUB_DIV)
        sky_pixels = np.sort(sky_pixels[np.nonzero(sky_pixels)])[1:-1]
        background = np.nanmedian(sky_pixels)
        if np.isnan(background): background = 0.
        if not np.isnan(height_guess): background = height_guess

        stars_p[istar,0] = background
        stars_p[istar,1] = amp_guess - background

    if np.isnan(stars_p).any(): return []

    # all the parameters are put in one vector: first the stars
    # parameters, then the covarying parameters. The mask gives the free
    # ones.
    all_p = np.concatenate((stars_p.T.flatten(), cov_p))
    stars_free = np.ones(PARAMS_NB, dtype=bool)
    cov_free = np.zeros(COV_PARAMS_NB, dtype=bool)
    for is_cov, is_fixed, stars_index, cov_index in (
        (cov_height, fix_height, slice(0, 1), slice(0, 1)),
        (cov_pos, fix_pos, slice(2, 4), slice(1, 3)),
        (cov_fwhm, fix_fwhm, slice(4, 5), slice(3, 4))):
        stars_free[stars_index] = not is_cov and not is_fixed
        cov_free[cov_index] = is_cov and not is_fixed
    cov_free[4:6] = enable_zoom
    cov_free[6] = enable_rotation
    free = np.concatenate((np.repeat(stars_free, star_nb), cov_free))

    def get_stars_params(free_p):
        """Build the parameters of each star from the free parameters"""
        all_p[free] = free_p
        params = _get_stars_params(all_p, star_nb, dimx / 2., dimy / 2.)
        if sip is not None:
            params[:,2:4] = orb.utils.image.sip_im2pix(params[:,2:4], sip)
        return params

    def diff(free_p):
        res = _get_stars_residuals(
            frame, get_stars_params(free_p), box_size, saturation)
        return res[~np.isnan(res)]

    ### FIT ###
    try:
        fit = optimize.leastsq(diff, all_p[free], maxfev=500,
                               full_output=True, xtol=fit_tol)
    except Exception as e:
        logging.warning('Exception raised during the fit of the stars: {}'.format(e))
        return []

    if fit[-1] > 4: # fit failed
        return []

    ### FIT RESULTS ###
    free_p, cov_matrix, infodict = fit[:3]
    stars_p = get_stars_params(free_p)
    stars_p[:,0] -= added_height
    cov_p = all_p[-COV_PARAMS_NB:]

    chisq = np.sum(infodict['fvec']**2)
    red_chisq = chisq / (np.sum(frame_mask) - np.size(free_p))

    stars_err = np.full_like(stars_p, np.nan)
    if cov_matrix is not None:
        all_err = np.zeros_like(all_p)
        all_err[free] = np.sqrt(np.abs(np.diag(cov_matrix * red_chisq)))
        stars_err = all_err[:-COV_PARAMS_NB].reshape((PARAMS_NB, star_nb)).T
        cov_err = all_err[-COV_PARAMS_NB:]

        # errors on the transformed positions
        stars_xy = all_p[2 * star_nb: 4 * star_nb].reshape((2, star_nb))
        for istar in range(star_nb):
            stars_err[istar,2:4] = orb.utils.image.transform_A_to_B(
                stars_xy[0,istar], stars_xy[1,istar], -cov_p[1], -cov_p[2],
                cov_p[6], 0., 0., dimx / 2., dimy / 2., cov_p[4], cov_p[5],
                x1_err=stars_err[istar,2], y1_err=stars_err[istar,3],
                dx_err=cov_err[1], dy_err=cov_err[2],
                zx_err=cov_err[4], zy_err=cov_err[5],
                dr_err=cov_err[6], return_err=True)[2:]

        stars_err[:,0] += cov_err[0]
        stars_err[:,4] += cov_err[3]

    # put nan in place of filtered stars
    def with_filtered_stars(params):
        all_params = np.full((pos.shape[0], PARAMS_NB), np.nan)
        all_params[fitted_stars] = params
        return all_params

    return {'reduced-chi-square': red_chisq,
            'chi-square': chisq,
            'cov_angle': cov_p[6],
            'cov_zx': cov_p[4],
            'cov_zy': cov_p[5],
            'cov_dx': cov_p[1],
            'cov_dy': cov_p[2],
            'stars-params-err': with_filtered_stars(stars_err),
            'stars-params': with_filtered_stars(stars_p)}

def fit_stars_in_frame(frame, star_list, box_size,
                       profile_name='gaussian', scale=None,
                       fwhm_pix=None, beta=3.5, fit_tol=1e-2,
                       fwhm_min=0.5, fix_height=None,
                       fix_aperture_fwhm_pix=None, fix_beta=True,
                       fix_fwhm=False,
                       readout_noise=10.,
                       dark_current_level=0.,
                       local_background=True,
                       no_aperture_photometry=False,
                       precise_guess=False, aper_coeff=3.,
                       no_fit=False, estimate_local_noise=True,
                       multi_fit=False, enable_zoom=False,
                       enable_rotation=False, saturation=None,
                       fix_pos=False, nozero=False, silent=True,
                       sip=None, background_value=None,
                       filter_background=False):
  
    """Fit stars in a frame.

    .. note:: 2 fitting modes are possible:

      * Individual fit mode [multi_fit=False]: Stars are all fit
        independantly.

      * Multi fit mode [multi_fit=True]: Stars are fitted all together
        considering that the position pattern is well known, the same
        shift in x and y will be applied. Optionally the pattern can be
        rotated and zoomed. The FWHM is also considered to be the
        same. This option is far more robust and precise for alignment
        purpose.

    :param frame: The frame containing the stars to fit.

    :param star_list: A list of star positions as an array of shape
      (star_nb, 2)

    :param box_size: The size of the box created around a star to fit
      its parameter.

    :param profile_name: (Optional) Name of the PSF profile to use to
      fit stars. May be 'gaussian' or 'moffat' (default 'gaussian').

    :param fwhm_pix: (Optional) Estimate of the FWHM in pixels. If
      None given FWHM is estimated to half the box size (default
      None).

    :param scale: (Optional) Scale of the frame in arcsec/pixel. If
      given the fwhm in arcseconds is also computed (keyword:
      'fwhm_arc') with the fit parameters (default None).

    :param beta: (Optional) Beta parameter of the moffat psf. Used
      only if the fitted profile is a Moffat psf (default 3.5).

    :param fix_height: (Optional) Fix height parameter to its
      estimation. If None, set by default to True in individual fit
      mode [multi_fit=False] and False in multi fit mode
      [multi_fit=True] (default None).

    :param fix_beta: (Optional) Fix beta to the given value (default
      True).

    :param fix_fwhm: (Optional) Fix FWHM to the given value or the
      estimated value (default False).

    :param fix_pos: (Optional) Fix x,y positions of the stars to the
      given value.

    :param fit_tol: (Optional) Tolerance on the paramaters fit (the
      lower the better but the longer too) (default 1e-2).

    :param nozero: (Optional) If True do not fit any star which box
      (the pixels around it) contains a zero. Valid only in individual
      fit mode [multi_fit=False] (default False).

    :param fwhm_min: (Optional) Minimum valid FWHM of the fitted star
      (default 0.5)

    :param silent: (Optional) If True no messages are printed (default
      True).

    :param local_background: (Optional) If True, height is estimated
      localy, i.e. around the star. If False, the sky background is
      determined in the whole frame. In individual fit mode
      [multi_fit=False] height will be the same for all the stars, and
      the fix_height option is thus automatically set to True. In
      multi fit mode [multi_fit=True] height is considered as a
      covarying parameter for all the stars but it won't be fixed
      (default True).

    :param fix_aperture_fwhm_pix: (Optional) If a positive float. FWHM
      used to scale aperture size is not computed from the mean FWHM
      in the frame but fixed to the given float (default None).

    :param no_aperture_photometry: (Optional) If True, aperture
      photometry will not be done after profile fitting (default
      False).

    :param precise_guess: (Optional) If True, the fit guess will be
      more precise but this can lead to errors if the stars positions
      are not already well known. Valid only in individual fit mode
      [multi_fit=False] (default False).

    :param readout_noise: (Optional) Readout noise in ADU/pixel (can
      be computed from bias frames: std(master_bias_frame)) (default
      10.)

    :param dark_current_level: (Optional) Dark current level in
      ADU/pixel (can be computed from dark frames:
      median(master_dark_frame)) (default 0.)

    :param aper_coeff: (Optional) Aperture coefficient. The aperture
      radius is Rap = aper_coeff * FWHM. Better when between 1.5 to
      reduce the variation of the collected photons with varying FWHM
      and 3. to account for the flux in the wings (default 3., better
      for star with a high SNR).

    :param no_fit: (Optional) If True, no fit is done. Only the
      aperture photometry. Star positions in the star list must thus
      be precise (default False).

    :param multi_fit: (Optional) If True all stars are fitted at the
      same time. More robust for alignment purpose. The difference of
      position between the stars in the star list must be precisely
      known because the overall shift only is estimated (default
      False).

    :param enable_zoom: (Optional) If True, the stars position pattern
      can be zoomed to better adjust it to the real frame. Valid only
      in multi fit mode [multi_fit=True] (default False).

    :param enable_rotation: (Optional) If True, the stars position
      pattern can be rotated to better adjust it to the real frame
      Valid only in multi fit mode [multi_fit=True] (default False).

    :param estimate_local_noise: (Optional) If True, the level of
      noise is computed from the background pixels around the
      stars. readout_noise and dark_current_level are thus not used
      (default True).

    :param saturation: (Optional) If not None, all pixels above the
      saturation level are removed from the fit (default None).

    :param sip: (Optional) A pywcs.WCS instance containing SIP
      distorsion correction (default None).

    :param background_value: (Optional) If not None, this background
      value is used in the fit functions and will be fixed for fit and
      aperture photometry. Note also that in this case
      local_background is automatically set to False (default None).

    :param filter_background: (Optional) If True, the background is filtered
      before the profile fitting. The aperture photometry is done on the
      original frame (default False).

    :return: A list with the fit results of each star, a dictionary (see
      :py:func:`~orb.utils.astrometry.fit_star`) or None if the fit
      failed. It can be converted to a pandas.DataFrame with
      :py:func:`~orb.utils.astrometry.fit2df`.

    .. seealso:: :py:meth:`astrometry.Astrometry.load_star_list` to load
      a predefined list of stars or
      :py:meth:`astrometry.Astrometry.detect_stars` to automatically
      create it.

    .. seealso:: :meth:`utils.astrometry.fit_star` and
      :meth:`multi_fit_stars`
    """
    BOX_COEFF = 7. # Coefficient to redefine the box size if the
                   # fitted FWHM is too large
    
    BIG_BOX_COEFF = 4. # Coefficient to apply to create a bigger box
                       # than the normal star box. This box is used for
                       # background determination and aperture
                       # photometry
                           
    dimx = frame.shape[0]
    dimy = frame.shape[1]

    fitted_stars_params = list()
    fit_count = 0

    fit_results = list()

    star_list = np.array(star_list, dtype=float)

    if fix_height is None:
        if multi_fit: fix_height = False
        else: fix_height = True

    frame_median = np.nanmedian(frame)
    
    if frame_median < 0.:
        frame -= frame_median
        logging.warning('frame median is < 0 ({}), a value of {} has been subtracted to have a median at 0.'.format(frame_median, frame_median))
    
    ## Frame background determination if wanted
    background = None
    cov_height = False

    if background_value is not None:
        local_background = False
        background = background_value

    if not local_background and background_value is None:
        if precise_guess:
            background = orb.utils.astrometry.sky_background_level(frame)
        else:
            background = frame_median
        if not multi_fit:
            fix_height = True
        else:
            cov_height = True
    
    ## remove modulated background
    if filter_background:
        fit_frame = orb.utils.image.filter_background(frame)
    else:
        fit_frame = np.copy(frame)

    ## Profile fitting
    if not no_fit:
        if multi_fit:
            if saturation is None: saturation = 0
            
            fit_params = multi_fit_stars(
                np.array(fit_frame, dtype=float), np.array(star_list), box_size,
                height_guess=np.array(background, dtype=float),
                fwhm_guess=np.atleast_1d(fwhm_pix),
                cov_height=cov_height,
                cov_pos=True,
                cov_fwhm=True,
                fix_height=fix_height,
                fix_pos=fix_pos,
                fix_fwhm=fix_fwhm,
                fit_tol=fit_tol,
                ron=np.array(readout_noise, dtype=float),
                dcl=np.array(dark_current_level, dtype=float),
                enable_zoom=enable_zoom,
                enable_rotation=enable_rotation,
                estimate_local_noise=estimate_local_noise,
                saturation=saturation, sip=sip)
                
            # save results as a StarsParams instance
            for istar in range(star_list.shape[0]):
                if fit_params != []:
                    star_params = dict()
                    p = fit_params['stars-params'][istar, :]
                    e = fit_params['stars-params-err'][istar, :]
                    
                    star_params['height'] = p[0]
                    star_params['height_err'] = e[0]
                    star_params['amplitude'] = p[1]
                    star_params['amplitude_err'] = e[1]
                    star_params['snr'] = (star_params['amplitude']
                                          / star_params['amplitude_err'])
                    star_params['x'] = p[2]
                    star_params['x_err'] = e[2]
                    star_params['y'] = p[3]
                    star_params['y_err'] = e[3]
                    star_params['fwhm'] = p[4]
                    star_params['fwhm_pix'] = star_params['fwhm']
                    star_params['fwhm_err'] = e[4]
                    star_params['chi-square'] = fit_params['chi-square']
                    star_params['reduced-chi-square'] = fit_params[
                        'reduced-chi-square']
                    
                    star_params['flux'] = (
                        get_profile(profile_name))(
                        star_params).flux()
                    star_params['flux_err'] = (
                        get_profile(profile_name))(
                        star_params).flux_error(
                        star_params['amplitude_err'],
                        star_params['fwhm_err']
                        / abs(2.*math.sqrt(2. * math.log(2.))))
                    star_params['dx'] = star_params['x'] - star_list[istar,0]
                    star_params['dy'] = star_params['y'] - star_list[istar,1]
                    star_params['cov_angle'] = fit_params['cov_angle']
                    star_params['cov_zx'] = fit_params['cov_zx']
                    star_params['cov_zy'] = fit_params['cov_zy']
                    star_params['cov_dx'] = fit_params['cov_dx']
                    star_params['cov_dy'] = fit_params['cov_dy']
                    
                    if scale is not None:
                        star_params['fwhm_arc'] = (
                            float(star_params['fwhm_pix']) * scale)
                        star_params['fwhm_arc_err'] = (
                            float(star_params['fwhm_err']) * scale)
                    
                    fit_results.append(dict(star_params))
                else:
                    fit_results.append(None)
        else:
            for istar in range(star_list.shape[0]):
                ## Create fit box
                guess = star_list[istar,:]
                if guess.shape[0] == 2:
                    [x_test, y_test] = guess
                elif guess.shape[0] >= 4:
                    [x_test, y_test] = guess[0:2]
                else:
                    raise ValueError("The star list must give 2 OR at least 4 parameters for each star [x, y, fwhm_x, fwhm_y]")

                if (x_test > 0 and x_test < dimx
                    and y_test > 0  and y_test < dimy):
                    (x_min, x_max,
                     y_min, y_max) = orb.utils.image.get_box_coords(
                        x_test, y_test, box_size,
                        0, dimx, 0, dimy)
                    star_box = fit_frame[x_min:x_max, y_min:y_max]
                else:
                    (x_min, x_max, y_min, y_max) = (
                        np.nan, np.nan, np.nan, np.nan)
                    star_box = np.empty((1,1))
                    star_box.fill(np.nan)
                
                ## Profile Fitting
                if (min(star_box.shape) > float(box_size/2.)
                    and (x_max < dimx) and (x_min >= 0)
                    and (y_max < dimy) and (y_min >= 0)):
                    ## Local background determination for fitting
                    if local_background:
                        background_box_size = BIG_BOX_COEFF * box_size
                        (x_min_back,
                         x_max_back,
                         y_min_back,
                         y_max_back) = orb.utils.image.get_box_coords(
                            x_test, y_test, background_box_size,
                            0, dimx, 0, dimy)
                        background_box = fit_frame[x_min_back:x_max_back,
                                                   y_min_back:y_max_back]
                        if precise_guess:
                            background = sky_background_level(background_box)
                        else:
                            background = np.median(background_box)


                    if nozero and len(np.nonzero(star_box == 0)[0]) > 0:
                        fit_params = []

                    else:
                        fit_params = fit_star(
                            star_box, profile_name=profile_name,
                            fwhm_pix=fwhm_pix,
                            beta=beta, fix_height=fix_height,
                            fix_beta=fix_beta,
                            fix_fwhm=fix_fwhm,
                            fit_tol=fit_tol,
                            fwhm_min=fwhm_min,
                            height=background,
                            ron=readout_noise,
                            dcl=dark_current_level,
                            precise_guess=precise_guess,
                            estimate_local_noise=estimate_local_noise,
                            saturation=saturation)
                else:
                    fit_params = []

                if (fit_params != []):
                    fit_count += 1
                    # compute real position in the frame
                    fit_params['x'] += float(x_min)
                    fit_params['y'] += float(y_min)

                    # compute deviation from the position given in the
                    # star list (the center of the star box)
                    fit_params['dx'] = fit_params['x'] - x_test
                    fit_params['dy'] = fit_params['y'] - y_test

                    # compute FWHM in arcsec
                    if scale is not None:
                        fit_params['fwhm_arc'] = (float(fit_params['fwhm_pix'])
                                                  * scale)
                        fit_params['fwhm_arc_err'] = (
                            float(fit_params['fwhm_err']) * scale)

                    # save results
                    fit_results.append(dict(fit_params))
                else:
                    fit_results.append(None)

    else: # if no_fit fit_results is filled with None
        for istar in range(star_list.shape[0]):
            fit_results.append(None)
        
    ## Compute aperture photometry
    if not no_aperture_photometry:
        
        if not no_fit:
            # get mean FWHM in the frame
            if fix_aperture_fwhm_pix is not None:
                if fix_aperture_fwhm_pix > 0.:
                    mean_fwhm = fix_aperture_fwhm_pix
                else:
                    raise ValueError(
                        'Fixed FWHM for aperture photometry must be > 0.')
            elif star_list.shape[0] > 1:
                mean_fwhm = orb.utils.stats.robust_mean(
                    orb.utils.stats.sigmacut(
                    [ires['fwhm_pix'] for ires in fit_results if ires is not None]))
            elif fit_results[0] is not None:
                mean_fwhm = fit_results[0]['fwhm_pix']
            else:
                mean_fwhm = fwhm_pix
        else:
            mean_fwhm = fwhm_pix

        ## Local background determination for aperture
        if local_background:
            background = None
        
        # get aperture given the mean FWHM
        for istar in range(star_list.shape[0]):
            if (fit_results[istar] is not None) or (no_fit):
                new_box_size = BOX_COEFF * mean_fwhm
                aperture_box_size = BIG_BOX_COEFF * max(box_size, new_box_size)
               
                if not no_fit:
                    ix = fit_results[istar]['x']
                    iy = fit_results[istar]['y']
                else:
                    ix = star_list[istar,0]
                    iy = star_list[istar,1]
                if ix > 0 and ix < dimx and iy > 0  and iy < dimy:
                    (x_min, x_max,
                     y_min, y_max) = orb.utils.image.get_box_coords(
                        ix, iy, aperture_box_size, 0, dimx, 0, dimy)
                    star_box = frame[x_min:x_max, y_min:y_max]
                    
                    photom_result = aperture_photometry(
                        star_box, mean_fwhm, background_guess=background,
                        aper_coeff=aper_coeff)
                    
                    if no_fit:
                        fit_params = {'aperture_flux':photom_result[0],
                                      'aperture_flux_err':photom_result[1],
                                      'aperture_surface':photom_result[2],
                                      'aperture_flux_bad':photom_result[3],
                                      'aperture_background':photom_result[4],
                                      'aperture_background_err':photom_result[5]}
                        
                        fit_results[istar] = fit_params

                    else:
                        fit_results[istar]['aperture_flux'] = (
                            photom_result[0])
                        fit_results[istar]['aperture_flux_err'] = (
                            photom_result[1])
                        fit_results[istar]['aperture_surface'] = (
                            photom_result[2])
                        fit_results[istar]['aperture_flux_bad'] = (
                            photom_result[3])
                        fit_results[istar]['aperture_background'] = (
                            photom_result[4])
                        fit_results[istar]['aperture_background_err'] = (
                            photom_result[5])
                        
                    
        
    ## Print number of fitted stars
    if not silent:
        logging.info("%d/%d stars fitted" %(len(fitted_stars_params), star_list.shape[0]))

    return fit_results


def fit_wcs_from_points(
    xy, world_coords, proj_point="center", projection="TAN", sip_degree=None
):
    """Given two matching sets of coordinates on detector and sky,
    compute the WCS.

    Fits a WCS object to matched set of input detector and sky coordinates.
    Optionally, a SIP can be fit to account for geometric
    distortion. Returns an `~astropy.wcs.WCS` object with the best fit
    parameters for mapping between input pixel and sky coordinates.

    This is a modified version of
    astropy.wcs.utils.fit_wcs_from_points(): the fits use a robust loss
    function (soft_l1 for the linear terms, cauchy for the SIP), which
    makes the result less sensitive to the badly matched stars.

    The projection type (default 'TAN') can passed in as a string, one of
    the valid three-letter projection codes - or as a WCS object with
    projection keywords already set. Note that if an input WCS has any
    non-polynomial distortion, this will be applied and reflected in the
    fit terms and coefficients. Passing in a WCS object in this way essentially
    allows it to be refit based on the matched input coordinates and projection
    point, but take care when using this option as non-projection related
    keywords in the input might cause unexpected behavior.

    :param xy: Tuple (x, y) of pixel coordinates (numpy.ndarray). These
      should be in FITS convention, starting from (1,1) as the center of the
      bottom-left pixel.

    :param world_coords: SkyCoord object with world coordinates.

    :param proj_point: (Optional) Defaults to 'center', in which the geometric
      center of input world coordinates will be used as the projection
      point. To specify an exact point for the projection, a SkyCoord object
      with a coordinate pair can be passed in. For consistency, the units and
      frame of these coordinates will be transformed to match world_coords if
      they don't.

    :param projection: (Optional) Three letter projection code, of any of
      standard projections defined in the FITS WCS standard. Optionally, a WCS
      object with projection keywords set may be passed in (default 'TAN').

    :param sip_degree: (Optional) If set to a non-zero integer value, will
      fit SIP of degree sip_degree to model geometric distortion. Defaults to
      None, meaning no distortion corrections will be fit.

    :return: The best-fit WCS to the points given.

    .. note:: The fiducial point for the spherical projection can be set to
      'center' to use the mean position of input sky coordinates, or as an
      `~astropy.coordinates.SkyCoord` object.

      Units in all output WCS objects will always be in degrees.

      If the coordinate frame differs between
      `~astropy.coordinates.SkyCoord` objects passed in for world_coords and
      proj_point, the frame for world_coords will override as the frame for
      the output WCS.

      If a WCS object is passed in to projection the CD/PC matrix will be
      used as an initial guess for the fit. If this is known to be
      significantly off and may throw off the fit, set to the identity matrix
      (for example, by doing wcs.wcs.pc = [(1., 0.,), (0., 1.)])
    """
    from scipy.optimize import least_squares

    import astropy.units as u
    from astropy.coordinates import SkyCoord  # here to avoid circular import

    from astropy.wcs import Sip
    import astropy.wcs.utils

    xp, yp = xy
    try:
        lon, lat = world_coords.data.lon.deg, world_coords.data.lat.deg
    except AttributeError:
        unit_sph = world_coords.unit_spherical
        lon, lat = unit_sph.lon.deg, unit_sph.lat.deg

    # verify input
    if (type(proj_point) != type(world_coords)) and (proj_point != "center"):
        raise ValueError(
            "proj_point must be set to 'center', or an"
            "`~astropy.coordinates.SkyCoord` object with "
            "a pair of points."
        )

    use_center_as_proj_point = str(proj_point) == "center"

    if not use_center_as_proj_point:
        assert proj_point.size == 1

    proj_codes = [
        "AZP",
        "SZP",
        "TAN",
        "STG",
        "SIN",
        "ARC",
        "ZEA",
        "AIR",
        "CYP",
        "CEA",
        "CAR",
        "MER",
        "SFL",
        "PAR",
        "MOL",
        "AIT",
        "COP",
        "COE",
        "COD",
        "COO",
        "BON",
        "PCO",
        "TSC",
        "CSC",
        "QSC",
        "HPX",
        "XPH",
    ]
    if type(projection) == str:
        if projection not in proj_codes:
            raise ValueError(
                "Must specify valid projection code from list of supported types: ",
                ", ".join(proj_codes),
            )
        # empty wcs to fill in with fit values
        wcs = astropy.wcs.utils.celestial_frame_to_wcs(frame=world_coords.frame, projection=projection)
    else:  # if projection is not string, should be wcs object. use as template.
        wcs = copy.deepcopy(projection)
        wcs.wcs.cdelt = (1.0, 1.0)  # make sure cdelt is 1
        wcs.sip = None

    # Change PC to CD, since cdelt will be set to 1
    if wcs.wcs.has_pc():
        wcs.wcs.cd = wcs.wcs.pc
        wcs.wcs.__delattr__("pc")

    if (sip_degree is not None) and (type(sip_degree) != int):
        raise ValueError("sip_degree must be None, or integer.")

    # compute bounding box for sources in image coordinates:
    xpmin, xpmax, ypmin, ypmax = xp.min(), xp.max(), yp.min(), yp.max()

    # set pixel_shape to span of input points
    wcs.pixel_shape = (
        1 if xpmax <= 0.0 else int(np.ceil(xpmax)),
        1 if ypmax <= 0.0 else int(np.ceil(ypmax)),
    )

    # determine CRVAL from input
    close = lambda l, p: p[np.argmin(np.abs(l))]
    if use_center_as_proj_point:  # use center of input points
        sc1 = SkyCoord(lon.min() * u.deg, lat.max() * u.deg)
        sc2 = SkyCoord(lon.max() * u.deg, lat.min() * u.deg)
        pa = sc1.position_angle(sc2)
        sep = sc1.separation(sc2)
        midpoint_sc = sc1.directional_offset_by(pa, sep / 2)
        wcs.wcs.crval = (midpoint_sc.data.lon.deg, midpoint_sc.data.lat.deg)
        wcs.wcs.crpix = ((xpmax + xpmin) / 2.0, (ypmax + ypmin) / 2.0)
    else:  # convert units, initial guess for crpix
        proj_point.transform_to(world_coords)
        wcs.wcs.crval = (proj_point.data.lon.deg, proj_point.data.lat.deg)
        wcs.wcs.crpix = (
            close(lon - wcs.wcs.crval[0], xp + 1),
            close(lon - wcs.wcs.crval[1], yp + 1),
        )

    # fit linear terms, assign to wcs
    # use (1, 0, 0, 1) as initial guess, in case input wcs was passed in
    # and cd terms are way off.
    # Use bounds to require that the fit center pixel is on the input image
    if xpmin == xpmax:
        xpmin, xpmax = xpmin - 0.5, xpmax + 0.5
    if ypmin == ypmax:
        ypmin, ypmax = ypmin - 0.5, ypmax + 0.5

    p0 = np.concatenate([wcs.wcs.cd.flatten(), wcs.wcs.crpix.flatten()])
    fit = least_squares(
        astropy.wcs.utils._linear_wcs_fit,
        p0,
        args=(lon, lat, xp, yp, wcs),
        loss='soft_l1',
        bounds=[
            [-np.inf, -np.inf, -np.inf, -np.inf, xpmin + 1, ypmin + 1],
            [np.inf, np.inf, np.inf, np.inf, xpmax + 1, ypmax + 1],
        ],
    )
    wcs.wcs.crpix = np.array(fit.x[4:6])
    wcs.wcs.cd = np.array(fit.x[0:4].reshape((2, 2)))

    # fit SIP, if specified. Only fit forward coefficients
    if sip_degree:
        degree = sip_degree
        if "-SIP" not in wcs.wcs.ctype[0]:
            wcs.wcs.ctype = [x + "-SIP" for x in wcs.wcs.ctype]

        coef_names = [
            f"{i}_{j}"
            for i in range(degree + 1)
            for j in range(degree + 1)
            if (i + j) < (degree + 1) and (i + j) > 1
        ]
        p0 = np.concatenate(
            (
                np.array(wcs.wcs.crpix),
                wcs.wcs.cd.flatten(),
                np.zeros(2 * len(coef_names)),
            )
        )

        fit = least_squares(
            astropy.wcs.utils._sip_fit,
            p0,
            args=(lon, lat, xp, yp, wcs, degree, coef_names),
            loss='cauchy',
            bounds=[
                [xpmin + 1, ypmin + 1] + [-np.inf] * (4 + 2 * len(coef_names)),
                [xpmax + 1, ypmax + 1] + [np.inf] * (4 + 2 * len(coef_names)),
            ],
        )
        coef_fit = (
            list(fit.x[6 : 6 + len(coef_names)]),
            list(fit.x[6 + len(coef_names) :]),
        )

        # put fit values in wcs
        wcs.wcs.cd = fit.x[2:6].reshape((2, 2))
        wcs.wcs.crpix = fit.x[0:2]

        a_vals = np.zeros((degree + 1, degree + 1))
        b_vals = np.zeros((degree + 1, degree + 1))

        for coef_name in coef_names:
            a_vals[int(coef_name[0])][int(coef_name[2])] = coef_fit[0].pop(0)
            b_vals[int(coef_name[0])][int(coef_name[2])] = coef_fit[1].pop(0)

        wcs.sip = Sip(
            a_vals,
            b_vals,
            np.zeros((degree + 1, degree + 1)),
            np.zeros((degree + 1, degree + 1)),
            wcs.wcs.crpix,
        )

    return wcs


def histogram_registration(star_list1, star_list2, dimx, dimy, xy_bins):
    """Fast histogram registration of an image based on the comparison
    of two star lists: one created from the real star position in the
    image and the other from, e.g. a catalog.

    :param star_list1: first list of stars

    :param star_list2: second list of stars

    :param dimx: X dimension of the image in pixels

    :param dimy: Y dimension of the image inp ixels

    :param xy_bins: number of bins along X and Y

    .. warning:: This kind of registration is very sensitive to the
      angle between each list. It is better to use it on a range of
      angles (steps of 0.5 degree) to make sure the best correlation
      is found.

    :return: A tuple (maximum of the correlation, dx, dy)
    """

    hist_bins = np.linspace(0, max(dimx, dimy), xy_bins)
    hist1, axes = np.histogramdd(
        star_list1, bins=[hist_bins,hist_bins])
    hist2, axes = np.histogramdd(
        star_list2, bins=[hist_bins,hist_bins])
    hist_corr = signal.correlate2d(hist1, hist2, mode='same')
    max_index = np.unravel_index(np.nanargmax(hist_corr), hist1.shape)
    max_corr = np.nanmax(hist_corr)
    max_dx = hist_bins[max_index[0]] - dimx / 2.
    max_dy = hist_bins[max_index[1]] - dimx / 2.

    return max_corr, max_dx, max_dy

def get_cd(wcs):
    """Return CD matrix from a header with PC matrix.

    :param wcs: astropy.wcs.WCS instance.

    :return: CD matrix
    """
    return np.dot(np.diag(wcs.wcs.get_cdelt()), wcs.wcs.get_pc())

def pc2cd(hdr):
    """Convert header PC definition to CD definition 
    
    :param hdr: A FITS header

    :return: converted FITS header
    """
    wcs = astropy.wcs.WCS(hdr, relax=True)
    cd = get_cd(wcs)

    # remove PC definition and replace it with CD definition the hard
    # way since astropy.wcs.WCS.to_header() always convert any
    # definition to PC definition
    newhdr = wcs.to_header(relax=True)
    for ikey in ['PC1_1', 'PC1_2', 'PC2_1', 'PC2_2']:
        del newhdr[ikey]
    del newhdr['CDELT1']
    del newhdr['CDELT2']
    newhdr['CD1_1'] = cd[0,0]
    newhdr['CD1_2'] = cd[0,1]
    newhdr['CD2_1'] = cd[1,0]
    newhdr['CD2_2'] = cd[1,1]
    return newhdr

def create_wcs(target_x, target_y, deltax, deltay, target_ra,
               target_dec, rotation, sip=None):
    """Create a WCS with an optional SIP distortion model.

    :param target_x: Target X position in pixels

    :param target_y: Target Y position in pixels

    :param deltax: Plate scale in arcdeg / pixel along X axis (don't forget to
      divide by 3600 if originally in arcsec by pixels)

    :param deltay: Plate scale in arcdeg / pixel along Y axis (don't forget to
      divide by 3600 if originally in arcsec by pixels)

    :param target_ra: Target RA

    :param target_dec: Target DEC

    :param rotation: Rotation angle

    :param sip: (Optional) astropy.WCS instance containing a valid SIP.

    :return: An astropy.wcs.WCS instance
    """

    _wcs = pywcs.WCS(naxis=2) # a new WCS must be created. Never update
                              # an old WCS!

    _wcs.wcs.crpix = [target_x, target_y]
    _wcs.wcs.cdelt = np.array([-deltax, deltay])
    _wcs.wcs.crval = [target_ra, target_dec]
    # !! must stay here because get_pc does not work with RA---TAN-SIP type
    _wcs.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    _wcs.wcs.crota = [rotation, rotation]
    # force wcs to CD definition (for SIP)
    _wcs.wcs.cd = np.dot(
        np.diag(_wcs.wcs.get_cdelt()),
        _wcs.wcs.get_pc())
    _wcs.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    _wcs.wcs.radesys = 'FK5'
    _wcs.wcs.equinox = 2000.
    del _wcs.wcs.crota

    if sip is not None:
        _wcs.sip = copy.copy(sip.sip)

    return _wcs

def _get_wcs_parameters(wcs, fix_rc=None, randsize=1e4):
    """Core of :py:func:`~orb.utils.astrometry.get_wcs_parameters`.

    The plate scales and the rotation angle are optimized so that a WCS
    created with :py:func:`~orb.utils.astrometry.create_wcs` gives the same
    positions as the input WCS on a random set of stars.

    :param wcs: An astropy.wcs.WCS instance

    :param fix_rc: (Optional) Target position (x, y) in pixels. If None, the
      reference pixel of the WCS is used (default None).

    :param randsize: (Optional) Distance in pixels from the origin of the
      random stars (default 1e4).

    :return: A list [target_x, target_y, deltax, deltay, target_ra,
      target_dec, rotation]. An exception is raised if the precision is not
      sufficient: another try may work because the stars are random.
    """
    if not isinstance(wcs, pywcs.WCS):
        raise TypeError('wcs is a {} but it must be an astropy.wcs.WCS instance.'.format(type(wcs)))
    wcs2 = copy.copy(wcs)
    target_x, target_y = wcs2.wcs.crpix
    target_ra, target_dec = wcs2.wcs.crval
    
    if fix_rc is not None:
        target_x, target_y = fix_rc
        [[target_ra, target_dec]] = wcs.wcs_pix2world([[target_x, target_y]], 0)
        
    deltax, deltay = astropy.wcs.utils.proj_plane_pixel_scales(wcs2)
    vec10 = np.array(wcs2.wcs_world2pix(wcs2.wcs.crval[0] - deltax, wcs2.wcs.crval[1], 0)) - wcs2.wcs.crpix
    rotation = np.angle(vec10[0] + 1j*vec10[1], deg=True)

    randa = np.random.uniform(size=50) * 2. * np.pi
    randl = np.random.uniform(size=randa.size) * randsize * 0.2 + randsize
    randy = np.sin(randa) * randl
    randx = np.cos(randa) * randl
    random_star_list_pix = np.array([randx, randy]).T
    random_star_list_deg = wcs2.wcs_pix2world(random_star_list_pix, 0)
    
    
    def diff(p, wcsref, sld, allp):
        p2 = np.copy(allp)
        p2[2:4] = p[0:2]
        p2[-1] = p[2]
        d = create_wcs(*p2, sip=wcsref).wcs_world2pix(sld, 0) - wcsref.wcs_world2pix(sld, 0)
        return d.flatten()

    def compute_median_err(p, allp):
        return np.nanmedian(diff(p, wcs2, random_star_list_deg, allp).reshape(
            random_star_list_deg.shape), axis=0)
        
    allp = [target_x, target_y, deltax, deltay, target_ra, target_dec, rotation]
    guess = [deltax, deltay, rotation]

    logging.debug('median err before parameters optimization {}'.format(
        compute_median_err(guess, allp)))

    fit = optimize.least_squares(diff, guess,
                                 args=(wcs2, random_star_list_deg, allp),
                                 max_nfev=10000)
    logging.debug('median err after parameters optimization {}'.format(
        compute_median_err(fit['x'], allp)))

    if np.any(compute_median_err(fit['x'], allp) > 1e-5):
        raise Exception('optimization error, please retry: {}'.format(
            compute_median_err(fit['x'], allp)))

    allp[2:4] = fit['x'][0:2]
    allp[-1] = fit['x'][2]
        
    if np.max(np.abs(rotation)) > 90.: logging.debug('rotation angle is {}'.format(rotation))
    if not np.allclose(deltax, deltay): logging.debug('deltax ({}) != deltay ({})'.format(deltax, deltay))

    return allp

def get_wcs_parameters(wcs, fix_rc=None):
    """Return comprehensive parameters from a simple WCS as created
    with orb.utils.astrometry.create_wcs.

    :param wcs: An astropy.wcs.WCS instance created with
      orb.utils.astrometry.create_wcs.

    :param fix_rc: Fix the rotation center of the returned parameters
      to a given value. Must be atuple (target_x, target_y)

    :return: target_x, target_y, deltax, deltay, target_ra,
      target_dec, rotation

    """
    trials = 0
    while trials < 50:
        try:
            randsize = 10**np.random.uniform(low=3, high=6, size=1)
            return _get_wcs_parameters(wcs, fix_rc=fix_rc, randsize=randsize)
        except Exception as e:
            trials += 1
            logging.debug(e)
    raise Exception('number of trials exceded to get comprehensive wcs parameters. Please check wcs.')

def brute_force_guess(image, star_list, x_range, y_range, r_range,
                      rc, zoom_factor, box_size, verbose=True, init_wcs=None,
                      out_wcs=None,
                      raise_border_error=True):
    """Determine a precise alignment guess by brute force.

    :param image: Image in which the stars are looked for

    :param star_list: List of star position. Must be given in pixels.

    :param x_range: range of x values to check

    :param y_range: range of y values to check

    :param r_range: range of angle values to check

    :param rc: rotation center (rc, ry). If a WCS is given the
      rotation center is obtained from the wcs itself and must be set to
      None.

    :param zoom_factor: zoom_factor

    :param box_size: Size in pixels of the box around each star in which the
      flux is measured. Made odd if needed.

    :param verbose: (Optional) If True, print some informations
      (default True).

    :param init_wcs: (Optional) WCS instance (can contain an SIP
      distortion model, default None). Must be the SIP of the frame in
      which the star position have computed.

    :param out_wcs: (Optional)  WCS instance (can contain an SIP
      distortion model, default None). Must be the SIP of the frame in
      which the stars are looked for.

    :param raise_border_error: (Optional) if True raise an exception
      if the returned guess is on the border of the brute force grid
      (defaut True).

    :return: A tuple (dx, dy, dr, guess matrix) with the parameters which
      maximize the mean flux at the position of the stars.
    """
    def get_total_flux(guess_list, image, star_list,
                       rc, zoom_factor, box_size, kernel, _wcs_str, _wcsp, _wcs2_str):
        """Return the sum of the flux around a transformed list of
        star positions for a list of parameters.        
        """
        if _wcs_str is None:
            _wcs = None
            _wcs2 = None
        else:
            _wcs = pywcs.WCS(_wcs_str, relax=True)
            _wcs2 = pywcs.WCS(_wcs2_str, relax=True)
            
        result = np.empty((guess_list.shape[0], 4))
        result.fill(np.nan)
        if _wcsp is not None and _wcs is not None:
            (target_x, target_y, deltax, deltay,
             target_ra, target_dec, rotation) = _wcsp

        for ik in range(guess_list.shape[0]):
            guess = (guess_list[ik, 0],
                     guess_list[ik, 1],
                     guess_list[ik, 2], 0., 0.)

            if rc is None:
                rc = (target_x, target_y)
    
            star_list_t = orb.utils.astrometry.transform_star_position_A_to_B(
                np.copy(star_list), guess, rc, zoom_factor,
                sip_A=_wcs, sip_B=_wcs2)

            # removing stars not in the image
            star_list2 = list()
            for istar in star_list_t:
                if (istar[0] > 0.
                    and istar[0] < image.shape[0]
                    and istar[1] > 0.
                    and istar[1] < image.shape[1]):
                    star_list2.append(istar)
            star_list2 = np.array(star_list2)

            total_flux = orb.utils.astrometry.brute_photometry(
                image, star_list2, kernel, box_size) / float(len(star_list2))
            
            result[ik, 0] = total_flux
            result[ik, 1:] = guess_list[ik]
        return result
    
    if init_wcs is not None and rc is not None:
        logging.debug('rc must be set to None if a wcs is given. rc automatically set to None.')
        rc = None

    if init_wcs is None and rc is None:
        logging.debug('rc automatically set.')
        rc = (image.shape[0]/2., image.shape[1]/2.)

    if init_wcs is not None and out_wcs is None:
        out_wcs = copy.copy(init_wcs)

    if out_wcs is not None and init_wcs is None:
        raise Exception('if out_wcs is set, init_wcs must also be set')

    if verbose:
        logging.info('Brute force range:')
        if len(x_range) > 1:
            logging.info('X = {:.2f}:{:.2f}:{:.2f}'.format(
                np.min(x_range), np.max(x_range), x_range[1] - x_range[0]))
        if len(y_range) > 1:
            logging.info('Y = {:.2f}:{:.2f}:{:.2f}'.format(
                np.min(y_range), np.max(y_range), y_range[1] - y_range[0]))
        if len(r_range) > 1:
            logging.info('R = {:.2f}:{:.2f}:{:.2f}'.format(
                np.min(r_range), np.max(r_range), r_range[1] - r_range[0]))


    guess_list = list()
    guess_matrix = np.empty((len(x_range),
                             len(y_range),
                             len(r_range)), dtype=float)
    guess_matrix_index_list = list()

    box_size = int(box_size)
    if not box_size&1: box_size += 1 # box_size must be odd
    kernel = gaussian_array2d(0., 1., box_size /2. - 0.5,
                                         box_size /2. - 0.5, box_size / 3.,
                                         box_size, box_size)
    kernel /= np.nansum(kernel)

    for idx in range(len(x_range)):
        for idy in range(len(y_range)):
            for idr in range(len(r_range)):
                guess_matrix_index_list.append((idx, idy, idr))
                guess_list.append(np.array([x_range[idx],
                                            y_range[idy],
                                            r_range[idr]]))

    guess_list = np.array(guess_list)
    # Init of the multiprocessing server
    job_server, ncpus = orb.utils.parallel.init_pp_server(silent=True)
    ncpus_max = ncpus

    # divide guess list in smaller lists for parallelization
    pguess_cut_indexes = np.linspace(
        0, guess_list.shape[0], ncpus_max+1).astype(int)
    pguess_lists = [guess_list[
        pguess_cut_indexes[i]:pguess_cut_indexes[i+1]]
                    for i in range(ncpus_max)]

    total_flux_list = np.empty((guess_list.shape[0], 4), dtype=float)

    if init_wcs is not None:
        wcs_params = get_wcs_parameters(init_wcs)
        init_wcs_str = init_wcs.to_header_string(relax=True)
        out_wcs_str = out_wcs.to_header_string(relax=True)
    else:
        wcs_params = None
        init_wcs_str = None
        out_wcs_str = None
    
    # parallel processing of each guess list part
    jobs = [(ijob, job_server.submit(
        get_total_flux, 
        args=(pguess_lists[ijob], image,
              star_list, rc, zoom_factor,
              box_size, kernel, init_wcs_str, wcs_params, out_wcs_str),
        modules=("import logging",
                 "import numpy as np",
                 "import astropy.wcs as pywcs",
                 "import warnings",
                 "import orb.utils.astrometry",
                 "import astropy.io.fits as pyfits")))
            for ijob in range(ncpus)]

    for ijob, job in jobs:
        total_flux_list[
            pguess_cut_indexes[ijob]
            :pguess_cut_indexes[ijob + 1], :] = job()

    orb.utils.parallel.close_pp_server(job_server)

    # rebuilding guess matrix
    for ik in range(guess_list.shape[0]):
        guess_matrix[
            guess_matrix_index_list[ik][0],
            guess_matrix_index_list[ik][1],
            guess_matrix_index_list[ik][2]] = total_flux_list[ik, 0]

    # avoid a negative guess matrix
    guess_matrix -= np.nanmin(guess_matrix)

    # maximum value of the guess matrix is the best estimate
    rough_dx, rough_dy, rough_dr =  np.unravel_index(
        np.nanargmax(guess_matrix), guess_matrix.shape)

    index1d = np.ravel_multi_index((rough_dx, rough_dy, rough_dr),
                                   guess_matrix.shape)

    dx = total_flux_list[index1d, 1]
    dy = total_flux_list[index1d, 2]
    dr = total_flux_list[index1d, 3]

    if verbose:
        logging.info('Brute force guess:\ndx = {}\ndy = {} \ndr = {}'.format(
            dx, dy, dr))

    #orb.utils.io.write_fits('guess_matrix.fits', guess_matrix, overwrite=True)
    if raise_border_error:
        if ((dx == np.min(x_range) and len(x_range) > 3)
            or (dx == np.max(x_range) and len(x_range) > 3)
            or (dy == np.min(y_range) and len(y_range) > 3)
            or (dy == np.max(y_range) and len(y_range) > 3)
            or (dr == np.min(r_range) and len(r_range) > 3)
            or (dr == np.max(r_range) and len(r_range) > 3)):
            raise Exception('Brute force maximum found on grid border !')
        
    return dx, dy, dr, np.squeeze(guess_matrix)



def world2pix(hdr, dimx, dimy, star_list_deg, dxmap, dymap):
    """Convert RA/DEC coordinates to pixel positions.

    :param hdr: pyfits.Header instance

    :param dimx: Image dimension along X

    :param dimy: Image dimension along Y

    :param star_list_deg: List of star coordinates in degrees

    :param dxmap: Distortion error map along X axis returned by
      orb.astrometry.Astrometry.register().

    :param dymap: Distortion error map along Y axis returned by
      orb.astrometry.Astrometry.register().

    .. note:: it is much more effficient to pass a list of coordinates
      than run the function for each couple of coordinates you want to
      transform.

    :return: An array of pixel positions of shape (n, 2)
    """
    dxspl = interpolate.RectBivariateSpline(
        np.linspace(0, dimx, dxmap.shape[0]),
        np.linspace(0, dimy, dxmap.shape[1]),
        dxmap, kx=3, ky=3)
    
    dyspl = interpolate.RectBivariateSpline(
        np.linspace(0, dimx, dymap.shape[0]),
        np.linspace(0, dimy, dymap.shape[1]),
        dymap, kx=3, ky=3)

    wcs = pywcs.WCS(hdr, relax=True)
    
    star_list_pix = np.array(
        wcs.all_world2pix(
            star_list_deg[:,0],
            star_list_deg[:,1], 0,
            detect_divergence=False,
            quiet=True)).T

    dx = dxspl.ev(star_list_pix[:,0],
                  star_list_pix[:,1])
    dy = dyspl.ev(star_list_pix[:,0],
                  star_list_pix[:,1])

    star_list_pix[:,0] += dx
    star_list_pix[:,1] += dy

    return star_list_pix

    
def pix2world(hdr, dimx, dimy, star_list_pix, dxmap, dymap):
    """Convert pixel positions to RA/DEC coordinates.

    :param hdr: pyfits.Header instance

    :param dimx: Image dimension along X

    :param dimy: Image dimension along Y

    :param star_list_pix: List of star coordinates in pixels

    :param dxmap: Distortion error map along X axis returned by
      orb.astrometry.Astrometry.register().

    :param dymap: Distortion error map along Y axis returned by
      orb.astrometry.Astrometry.register().

    .. note:: it is much more effficient to pass a list of coordinates
      than run the function for each couple of coordinates you want to
      transform.

    :return: An array of coordinates in degrees of shape (n, 2)
    """
    dxspl = interpolate.RectBivariateSpline(
        np.linspace(0, dimx, dxmap.shape[0]),
        np.linspace(0, dimy, dxmap.shape[1]),
        dxmap, kx=3, ky=3)
    
    dyspl = interpolate.RectBivariateSpline(
        np.linspace(0, dimx, dymap.shape[0]),
        np.linspace(0, dimy, dymap.shape[1]),
        dymap, kx=3, ky=3)

    wcs = pywcs.WCS(hdr, relax=True)
    dx = dxspl.ev(star_list_pix[:,0],
                  star_list_pix[:,1])
    dy = dyspl.ev(star_list_pix[:,0],
                  star_list_pix[:,1])

    star_list_pixt = np.copy(star_list_pix)
    star_list_pixt[:,0] -= dx
    star_list_pixt[:,1] -= dy

    star_list_deg = np.array(
        wcs.all_pix2world(
            star_list_pixt[:,0],
            star_list_pixt[:,1], 0)).T

    return star_list_deg


def realign_images(_cube):
    """Realign images of a small cube of images

    :param _cube: A 3 dimensional np.ndarray.

    .. warning:: This procedure is robust but very slow. Do not use it
      to realign a large number of images.

    :return: The realigned cube. The input cube is modified.
    """
    im1 = _cube[:,:,0]
    dimz = _cube.shape[2]
    # the sources are the groups of the brightest pixels
    src1_list = np.nonzero(im1 > np.nanpercentile(im1, 99.9))
    agg1_list = orb.utils.misc.aggregate_pixels(src1_list)

    isrcx = list() ; isrcy = list()
    for isrc in agg1_list:
        isrc = np.array(isrc)
        isrcx.append(np.nanmean(isrc[:,0]))
        isrcy.append(np.nanmean(isrc[:,1]))
    isrcx = np.array(isrcx)
    isrcy = np.array(isrcy)

    for ik in range(1, dimz):
        # detect sources
        im2 = _cube[:,:,ik]
        src2_list = np.nonzero(im2 > np.nanpercentile(im2, 99.9))
        agg2_list = orb.utils.misc.aggregate_pixels(src2_list)
        isrcx2 = list() ; isrcy2 = list()
        for isrc2 in agg2_list:
            isrc2 = np.array(isrc2)
            isrcx2.append(np.nanmean(isrc2[:,0]))
            isrcy2.append(np.nanmean(isrc2[:,1]))
        isrcx2 = np.array(isrcx2)
        isrcy2 = np.array(isrcy2)

        # displacement between each source and its nearest neighbour in the other
        # image
        neix = list()
        neiy = list()
        for ii in range(isrcx.size):
            idx = isrcx2 - isrcx[ii]
            idy = isrcy2 - isrcy[ii]
            ir = np.sqrt(idx**2. + idy**2.)
            inei = np.nanargmin(ir)
            neix.append(idx[inei])
            neiy.append(idy[inei])

        dx = -np.nanmean(orb.utils.stats.sigmacut(neix, sigma=2.))
        dy = -np.nanmean(orb.utils.stats.sigmacut(neiy, sigma=2.))

        logging.info('dx: {}, dy: {}'.format(dx, dy))
        _cube[:,:,ik] = orb.utils.image.transform_frame(
            im2, 0, im2.shape[0], 0, im2.shape[1], [dx, dy, 0, 0, 0],
            (im2.shape[0]/2., im2.shape[1]/2.), 1., 1)
    return _cube

def fit2df(fit):
    """Convert fit results to a pandas.DataFrame instance

    :param fit: List of dictionaries, one by star. A star with no result is
      given as None.

    :return: A pandas.DataFrame with one row by star (nans if there is no
      result), or None if all the stars are None.
    """
    df = dict()
    keys = None

    # get keys and init dataframe
    for istar in fit:
        if keys is None:
            if istar is None: continue
            keys = list(istar.keys())
            for ikey in keys:
                df[ikey] = list()
            break

    if keys is None:
        logging.debug('empty fit results')
        return None
    
    # load dataframe
    for istar in fit:            
        for ikey in keys:
            if istar is not None:
                if ikey in istar:
                    df[ikey].append(istar[ikey])
                else:
                    df[ikey].append(np.nan)
            else:
                df[ikey].append(np.nan)

    df = pandas.DataFrame(df)
    return df

def df2list(sources):
    """Convert a sources pandas.DataFrame instance to a list of positions

    :param sources: A pandas.DataFrame with the columns x and y (or xcentroid
      and ycentroid).

    :return: An array of shape (n, 2)
    """
    if not isinstance(sources, pandas.DataFrame):
        raise TypeError('sources is a {} but must be a pandas.DataFrame instance'.format(
            type(sources)))
    if ('x' in sources and 'y' in sources):
        return np.array([sources['x'].values, sources['y'].values]).T
    elif ('xcentroid' in sources and 'ycentroid' in sources):
        return np.array([sources['xcentroid'].values, sources['ycentroid'].values]).T
    else:
        raise TypeError('Badly formatted stars params')
        
def load_star_list(star_list, remove_nans=False):
    """Load a list of stars coordinates from an hdffile, a pandas
    DataFrame, a numpy.ndarray or a 2 columns text file.

    :param star_list: can be a np.ndarray of shape (n, 2) or a path to a star list

    :param remove_nans: If True, Nans are removed from the output star list

    :return: An array of shape (n, 2)
    """
    if isinstance(star_list, str):
        try:
            sources = pandas.read_hdf(star_list, key='data')
            star_list = df2list(sources)
        except Exception:
            star_list = pandas.read_csv(star_list, sep=' ', header=None).to_numpy()

    elif isinstance(star_list, pandas.DataFrame):
        star_list = df2list(star_list)

    else:
        star_list = np.array(star_list)

    if np.size(star_list) == 2:
        star_list = np.array([np.squeeze(star_list),])
    
    if star_list.ndim != 2: raise TypeError('star list must have 2 dimensions')
    if star_list.shape[1] != 2: raise TypeError('badly formatted star list. must have shape (n, 2)')

    if remove_nans:
        if np.any(np.isnan(star_list)):
            star_list[:,1][np.isnan(star_list[:,0])] = np.nan
            star_list = np.array([star_list[:,0][~np.isnan(star_list[:,0])],
                                  star_list[:,1][~np.isnan(star_list[:,1])]]).T
    return star_list


def compute_alignment_vectors(fit_results, min_coeff=0.2):
    """compute alignement vectors from a list of fit results as returned
    by fit_stars_in_cube.

    :param fit_results: fit results.

    :param min_coeff: The minimum proportion of stars correctly fitted
      to assume a good enough calculated disalignment (default 0.2).

    :return: A tuple (alignment_vector_x, alignment_vector_y,
      alignment_error): displacement in pixels of each frame with respect to
      the first one, and its dispersion.
    """
    star_nb = len(fit_results[0])
    if star_nb < 4: 
        raise Exception("Not enough stars to align properly : %d (must be >= 3)"%star_nb)

    fit_x = np.array([ifit['x'].values for ifit in fit_results]).T
    fit_y = np.array([ifit['y'].values for ifit in fit_results]).T
    fit_x_err = np.array([ifit['x_err'].values for ifit in fit_results]).T
    fit_y_err = np.array([ifit['y_err'].values for ifit in fit_results]).T

    start_x = np.squeeze(np.copy(fit_x[:, 0]))
    start_y = np.squeeze(np.copy(fit_y[:, 0]))

    # Check if enough stars have been fitted in the first frame
    good_nb = len(np.nonzero(~np.isnan(start_x))[0])

    if good_nb < 4 or good_nb < min_coeff * star_nb:
        raise Exception("Not enough detected stars (%d) in the first frame"%good_nb)

    ## Create alignment vectors from fitted positions
    matrix_x = ((fit_x.T - start_x.T).T)
    matrix_y = ((fit_y.T - start_y.T).T)
    alignment_vector_x = np.nanmedian(matrix_x, axis=0)
    alignment_vector_y = np.nanmedian(matrix_y, axis=0)
    errx25, errx75 = np.nanpercentile(matrix_x, [25, 75], axis=0)
    errx = (errx75 - errx25) / 1.349
    erry25, erry75 = np.nanpercentile(matrix_y, [25, 75], axis=0)
    erry = (erry75 - erry25) / 1.349
    alignment_error = np.sqrt(errx**2 + erry**2)
    
    # correct alignment vectors for NaN values
    if alignment_vector_x.size > 10:
        alignment_vector_x = orb.utils.vector.correct_vector(
            alignment_vector_x, polyfit=True, deg=3)
        alignment_vector_y = orb.utils.vector.correct_vector(
            alignment_vector_y, polyfit=True, deg=3)

    # print some info
    logging.info(
        'Alignment vectors median error: %f pixel'%orb.utils.stats.robust_median(alignment_error))

    return alignment_vector_x, alignment_vector_y, alignment_error

            
def fit_wcs(star_list_pix, star_list_deg, wcs, fitsip=False):
    """Fit the parameters of a WCS (plate scales, target coordinates and
    rotation) on a list of matched stars. The reference pixel and the SIP are
    not modified.

    :param star_list_pix: Positions of the stars in pixels, an array of shape
      (n, 2).

    :param star_list_deg: RA/DEC of the same stars in degrees, an array of
      shape (n, 2).

    :param wcs: Initial WCS

    :param fitsip: (Optional) Not implemented, must be False (default False).

    :return: The fitted WCS
    """


    def diff(p):
        p_ = list(allp[:2]) + list(p)
        rdiff = create_wcs(*p_, sip=wcs).all_world2pix(star_list_deg, 0) - star_list_pix
        rdiff =  np.sqrt(np.sum((rdiff)**2, axis=1))
        return rdiff

    allp = get_wcs_parameters(wcs)
    guess = allp[2:]
    
    logging.info('input parameters: {}'.format(allp))
    logging.info('diff before fit: {}'.format(np.mean(diff(guess))))

    fit = optimize.leastsq(diff, guess,
                           full_output=True,
                           maxfev=100000) 

    logging.info('best fit parameters: {}'.format(fit[0]))
    logging.info('diff after fit: {}'.format(np.mean(diff(fit[0]))))

    bestp = list(allp[:2]) + list(fit[0])
    bestwcs = create_wcs(*bestp, sip=wcs)
    params = get_wcs_parameters(bestwcs)
    logging.info('wcs parameters: {}'.format(params))
    
    if fitsip:
        return NotImplementedError()
        # logging.debug('sip before fit: {}'.format(repr(wcs.sip)))
        # wcs = fit_sip(params[2:4], wcs.all_world2pix(star_list_deg, 0), star_list_pix, init_sip=wcs,
        #               sip_order=2)
        # logging.debug('sip after fit: {}'.format(repr(wcs.sip)))
        # diff = np.sqrt(np.sum((wcs.all_world2pix(star_list_deg, 0) - star_list_pix)**2, axis=1))
        # logging.debug('diff after sip fit: {}'.format(np.mean(diff)))
    
    return bestwcs
    

def match_star_lists(wcs, sl1deg, sl2pix, rc, xyrange=(500, 50), rrange=(6,1), zrange=(0.03, 0.015), nsteps=7):
    """Match a list of catalog stars with a list of stars detected in an image.

    The displacement (dx, dy), rotation and zoom which give the smallest
    distances between both lists are searched on a grid. The grid is then
    centered on the best values and refined at each step.

    :param wcs: Initial WCS of the image

    :param sl1deg: Catalog, an array of shape (n, 2) with RA/DEC in degrees

    :param sl2pix: Positions of the detected stars in pixels, an array of
      shape (n, 2)

    :param rc: Rotation center (x, y) in pixels

    :param xyrange: (Optional) Tuple (maximum, step) of the displacement in
      pixels (default (500, 50)).

    :param rrange: (Optional) Tuple (maximum, step) of the rotation angle in
      degrees (default (6, 1)).

    :param zrange: (Optional) Tuple (maximum, step) of the zoom difference
      (default (0.03, 0.015)).

    :param nsteps: (Optional) Number of steps, including the first one
      (default 7).

    :return: A tuple (corrected WCS, indexes of the matched stars in sl1deg,
      indexes of the matched stars in sl2pix).
    """

    def dist(big, small):
        """Sum of the distances to the closest star. The worst half is not
        considered.
        """
        d = list()
        for istar in small:
            r = np.sqrt(np.sum((big - istar)**2, axis=1))
            d.append(np.nanmin(r))
        d = np.array(d)
        return np.sum(d[d < np.nanmedian(d)])
    
    def match(big, small, maxr=30):
        """Return the indexes, in both lists, of the stars at a squared distance
        smaller than maxr
        """
        bigm = list()
        smallm = list()
        index = 0
        for istar in small:
            r = np.sum((big - istar)**2, axis=1)
            if np.nanmin(r) < maxr:
                bigm.append(np.arange(r.size)[np.nanargmin(r)])
                smallm.append(index)
            index += 1
        return bigm, smallm

    def brute(big, small, xran, yran, rran, zran):
        """Try all the parameters of a grid and return the best ones: [dx, dy, dr,
        zoom, distance]
        """
        logging.info('starting brute force matching')
        print_range(xran, 'x')
        print_range(yran, 'y')
        print_range(rran, 'r')
        print_range(zran, 'z')
        
        index = 0
        dists = list()
        for ix in xran:
            index += 1
            sys.stdout.write('\r {}/{}'.format(index, len(xran)))
            sys.stdout.flush()
            for iy in yran:
                for ir in rran:
                    for iz in zran:
                        smallt = transform_star_position_A_to_B(small, [ix, iy, ir, 0, 0], rc, iz)
                        dists.append([ix, iy, ir, iz, dist(big, smallt)])
        sys.stdout.write('\n')
        best = sorted(dists, key=lambda x: x[-1])[0]
        logging.info('best matched parameters: dx:{:.1f}, dy:{:.1f}, dr:{:.2f}, dz:{:.2f}, dist:{:.1f}'.format(*best))
        return np.array(best)

    def rebrute(best, wcs, xran, yran, rran, zran, factor=2):
        """Apply the best parameters to the WCS and restart on a finer grid"""
        xstep = xran[1] - xran[0]
        ystep = yran[1] - yran[0]
        rstep = rran[1] - rran[0]
        zstep = zran[1] - zran[0]
        
        xran = np.linspace(-2 * xstep, 2 * xstep, int(4.*factor) + 1) #+ best[0]
        yran = np.linspace(-2 * ystep, 2 * ystep, int(4.*factor) + 1) #+ best[1]
        rran = np.linspace(-2 * rstep, 2 * rstep, int(4.*factor) + 1) #+ best[2]
        zran = np.linspace(-2 * zstep, 2 * zstep, int(4.*factor) + 1) + 1.#+ best[3]

        big, small, wcs = get_lists(best, wcs)
        best = brute(big, small, xran, yran, rran, zran)

        return best, wcs, xran, yran, rran, zran

    def print_range(ran, dim):
        logging.info('   {}range: {}:{}:{}'.format(dim, ran[0], ran[-1], ran[1] - ran[0]))

    def get_lists(best, wcs):
        """Return both lists in pixels (the longest first) and the WCS updated with
        the best parameters
        """
        if best is not None:
            if not inverted:
                wcs = transform_wcs(
                    wcs, [best[0], best[1], best[2], 0 , 0],
                rc, best[3], sip=wcs)
            else:
                wcs = transform_wcs(
                    wcs, [-best[0], -best[1], -best[2], 0 , 0],
                rc, 1./best[3], sip=wcs)
                
        sl1 = wcs.all_world2pix(np.copy(sl1deg), 0, quiet=True)
        sl2 = np.copy(sl2pix)
        if inverted:
            big = sl1
            small = sl2
        else:
            big = sl2
            small = sl1
        return big, small, wcs
        
    orb.utils.validate.has_len(xyrange, 2, object_name='xyrange')
    orb.utils.validate.has_len(rrange, 2, object_name='rrange')
    orb.utils.validate.has_len(zrange, 2, object_name='zrange')

    xymax, xystep = xyrange
    rmax, rstep = rrange
    zmax, zstep = zrange
    
    x_range = np.linspace(-xymax, xymax, int((2*xymax)//xystep + 1))
    y_range = np.copy(x_range)
    r_range = np.linspace(-rmax, rmax, int((2*rmax)//rstep + 1))
    z_range = np.linspace(-zmax, zmax, int((2*zmax)//zstep + 1)) + 1.    

    if len(sl1deg) < len(sl2pix):
        inverted = False
    else:
        inverted = True

    biglist, smalllist, wcs = get_lists(None, wcs)    
    best = brute(biglist, smalllist, x_range, y_range, r_range, z_range)
    
    for istep in range(nsteps - 1):
        best, wcs, x_range, y_range, r_range, z_range = rebrute(
            best, wcs, x_range, y_range, r_range, z_range)
        
    biglist, smalllist, wcs = get_lists(None, wcs)    
    matched_big, matched_small = match(biglist, smalllist)

    if not inverted:
        return wcs, matched_small, matched_big
    else:
        return wcs, matched_big, matched_small

def dflist2arr(df, key):
    """Convert a list of stars fit results (as the one returned by
    orb.cube.fit_stars) saved in a data frame (which can be loaded
    with utils.io.load_df) to a array of vectors given the key which
    must be extracted.

    :param df: list of DataFrames
    :param key: Can be flux, aperture_flux, flux_err, aperture_flux_err, etc.

    :return: An array of shape (number of stars, number of frames)
    """
    _photom = list()
    _len = None
    for ik in df:
        is_empty = False
        if ik is None: is_empty = True
        elif ik.empty: is_empty = True
        if not is_empty:
            _photom.append(ik[key].values)
            _len = len(_photom[-1])
        else:
            _photom.append(None)
    if _len is None: raise Exception('photometry dataframe is empty')
    for ik in range(len(_photom)):
        if _photom[ik] is None:
            _photom[ik] = list([np.nan]) * _len

    return np.array(_photom).T

def fit_sip_from_points(xy, radec, sip_order=None, proj_point=None):
    """Return a fitted WCS with SIP. 

    This is a simple wrapper around astropy.wcs.utils.fit_wcs_from_points().

    :param xy: (x,y) tuple in pixels

    :param radec: (ra, dec) tuple in degrees

    :param sip_order: SIP order. If SIP is None, the returned WCS will
      not contain SIP.

    :param proj_point: (Optional) Tuple (ra, dec) in degrees of the
      projection point. If None, the center of the points is used (default
      None).
    """
    if proj_point is None:
        proj_point = 'center'
    else:
        proj_point = astropy.coordinates.SkyCoord(
            astropy.coordinates.ICRS(
                ra=proj_point[0] * astropy.units.deg,
                dec=proj_point[1] * astropy.units.deg))

        
    nonans = (~np.isnan(xy[0]) *  ~np.isnan(xy[1])
              * ~np.isnan(radec[0]) * ~np.isnan(radec[1]))
    
    sc = astropy.coordinates.SkyCoord(
        astropy.coordinates.ICRS(
            ra=radec[0] * astropy.units.deg,
            dec=radec[1] * astropy.units.deg))

    
    return fit_wcs_from_points(
        (xy[0][nonans], xy[1][nonans]),
        sc[nonans],
        sip_degree=sip_order,
        proj_point=proj_point)

import photutils.centroids

def photutils_fit_stars(im, sl, fwhm=0.4, fast=False):
    """Fit the position of the stars with photutils centroids.

    :param im: An orb.image.Image instance or a numpy.ndarray

    :param sl: Star list: a pandas.DataFrame containing ra and dec columns or
      an array of shape (n, 2). If im is a numpy.ndarray, the positions must
      be given in pixels.

    :param fwhm: (Optional) FWHM in arcsec (or in pixels if im is a
      numpy.ndarray) (default 0.4).

    :param fast: (Optional) If True, the center of mass is used instead of a
      2D Gaussian fit (default False).

    :return: A pandas.DataFrame with, for each star, its initial position
      (xi, yi), its fitted position (x, y), the difference (dx, dy) and the
      maximum around the star (flux, amplitude). The uncertainties x_err and
      y_err are set to 0. Stars at less than 50 pixels from the borders or
      from a nan are not fitted.
    """
    if isinstance(sl, np.ndarray):
        newsl = pandas.DataFrame()
        newsl['ra'] = sl[:,0]
        newsl['dec'] = sl[:,1]
        sl = newsl

    isarray = False
    if isinstance(im, np.ndarray):
        isarray = True
        
    if fast: func = photutils.centroids.centroid_com
    else: func = photutils.centroids.centroid_2dg
    
    sl = sl.copy()
    if isarray:
        sl['xi'], sl['yi'] = sl.ra, sl.dec
        rad = int(np.ceil(fwhm) + 1)
        im_data = im
    else:
        sl['xi'], sl['yi'] = im.world2pix((sl.ra, sl.dec)).T
        rad = int(np.ceil(im.arc2pix(fwhm)) + 1)
        im_data = im.data
        
    sl['x'] = np.nan
    sl['y'] = np.nan
    sl['flux'] = np.nan
    
    
    WARN = 50
    ok = list()
    for ii, ix, iy in zip(sl.index, sl.xi, sl.yi):
        iok = False
        if ~np.isnan(ix) and ~np.isnan(iy):
            if (ix > 0 + rad + WARN) * (ix < im.shape[0] - rad - WARN) * (iy > 0 + rad + WARN) * (iy < im.shape[1] - rad - WARN):
                if np.all(~np.isnan(im_data[int(ix)-WARN:int(ix)+WARN+1,int(iy)-WARN:int(iy)+WARN+1])):
                    iok = True
        ok.append(iok)
            
    x, y = photutils.centroids.centroid_sources(
        im_data.T, np.array(sl.xi[ok]), np.array(sl.yi[ok]), box_size=2*rad+1,
        centroid_func=func)

    iok = 0
    for ii in sl.index:
        if ok[ii]:
            sl.at[ii, 'x'] = x[iok]
            sl.at[ii, 'y'] = y[iok]
            iok += 1
            
    for ii, ix, iy in zip(sl.index, x, y):
        if ~np.isnan(ix):
            ibox = im[int(ix)-rad:int(ix)+rad+1, int(iy)-rad:int(iy)+rad+1]
            if ibox.shape[0] == ibox.shape[1]:
                if np.size(ibox) > 1:
                    sl.at[ii, 'flux'] = np.max(ibox)
                    
    sl['dx'] = sl.x - sl.xi
    sl['dy'] = sl.y - sl.yi
    sl['amplitude'] = sl['flux']
    sl['x_err'] = 0.
    sl['y_err'] = 0.
            
    return sl
