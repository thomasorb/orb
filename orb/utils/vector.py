#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: vector.py

"""Functions related to 1D vectors: smoothing, correction of the bad values,
filtering, interpolation and unwrapping.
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
import numpy as np
import math
import numba
from scipy import interpolate, signal

import orb.utils.spectrum
import orb.utils.stats
import orb.utils.validate

def smooth(a, deg=2, kind='gaussian', keep_sides=True):
    """Smooth a given vector.

    :param a: Vector to smooth

    :param deg: (Optional) Smoothing degree (or kernel
      radius) Must be an integer (default 2).

    :param kind: Kind of smoothing function. 'median' or 'mean' are
      self-explanatory. 'gaussian' uses a gaussian function for a
      weighted average. 'gaussian_conv' and 'cos_conv' make use of
      convolution with a gaussian kernel or a cosine
      kernel. Convolution is much faster but less rigorous on the
      edges of the vector (default 'gaussian').

    :param keep_sides: If True, the vector is seen as keeping its
      side values above its real boudaries (If False, the values
      outside the vector are 0. and this creates an undesirable border
      effect when convolving).

    :return: Smoothed vector

    .. note:: 'gaussian' and 'gaussian_conv' give the same result: a convolution
      is used in both cases. NaNs are thus only handled by the kinds 'median'
      and 'mean'.
    """
    def cos_kernel(deg):
        """Cosine kernel of size 2 * deg + 1"""
        x = (np.arange((deg*2)+1, dtype=float) - float(deg))/deg * math.pi
        return (np.cos(x) + 1.)/2.

    deg = int(deg)
    
    if keep_sides:
        a_large = np.empty(a.shape[0]+2*deg, dtype=float)
        a_large[deg:a.shape[0]+deg] = a
        a_large[:deg+1] = a[0]
        a_large[-deg:] = a[-1]
        a = np.copy(a_large)

    if (kind=="gaussian") or (kind=="gaussian_conv"):
        kernel = np.array(orb.utils.spectrum.gaussian1d(
            np.arange((deg*2)+1),0.,1.,deg,
            deg/4.*abs(2*math.sqrt(2. * math.log(2.)))))

    if (kind== 'cos_conv'):
        kernel = cos_kernel(deg)

    if (kind=="gaussian_conv") or (kind=='cos_conv') or (kind=="gaussian"):
        kernel /= np.nansum(kernel)
        smoothed_a = signal.convolve(a, kernel, mode='same')
        if keep_sides:
            return smoothed_a[deg:-deg]
        else:
            return smoothed_a
    
    else:
        smoothed_a = np.copy(a)
        
        for ii in range(a.shape[0]):
            if (kind=="gaussian"): weights = np.copy(kernel)
            x_min = ii-deg
            if x_min < 0:
                if (kind=="gaussian"):
                    weights = np.copy(kernel[abs(x_min):])
                x_min = 0
            x_max = ii+deg+1
            if x_max > a.shape[0]:
                if (kind=="gaussian"):
                    weights = np.copy(kernel[:-(x_max-a.shape[0])])
                x_max = a.shape[0]
            box = a[x_min:x_max]

            if (kind=="median"):
                smoothed_a[ii] = orb.utils.stats.robust_median(box)
            elif (kind=="mean"):
                smoothed_a[ii] = orb.utils.stats.robust_mean(box) 
            elif (kind=="gaussian"):
                smoothed_a[ii] = orb.utils.stats.robust_mean(
                    box, weights=weights)
            else: raise Exception("Kind parameter must be 'median', 'mean', 'gaussian', 'gaussian_conv' or 'cos_conv'")
    if keep_sides:
        return smoothed_a[deg:-deg]
    else:
        return smoothed_a



def correct_vector_basic(arr):
    """Replace NaNs in a 1D array by linear interpolation.
    Edge NaNs are filled using the nearest valid value (constant extrapolation).

    :param arr: Input 1D array.

    :return: Array with NaNs replaced. If all the values are NaNs, a copy of
      the input is returned.
    """
    arr = np.asarray(arr, dtype=float)

    if arr.ndim != 1:
        raise ValueError("Input must be a 1D array")

    n = arr.size
    if n == 0:
        return arr.copy()

    x = np.arange(n)
    mask = np.isnan(arr)

    # If all values are NaN → return array unchanged (or raise if you prefer)
    if np.all(mask):
        return arr.copy()

    # Indices and values of valid points
    x_valid = x[~mask]
    y_valid = arr[~mask]

    # Linear interpolation + constant fill on edges
    out = arr.copy()
    out[mask] = np.interp(x[mask], x_valid, y_valid)

    return out

    
def correct_vector(vector, bad_value=np.nan, deg=3,
                   polyfit=False, smoothing=True):
    """Correct a given vector for non valid values by interpolation or
    polynomial fit.

    :param vector: The vector to be corrected.

    :param bad_value: (Optional) Bad value to correct (default np.nan)

    :param deg: (Optional) Spline degree or polyfit degree (default 3)

    :param polyfit: (Optional) If True non valid values are guessed
      using a polynomial fit to the data instead of an spline
      interpolation (default False)

    :param smoothing: (Optional) If True the interpolation is computed on a
      smoothed vector, and the borders of the corrected parts are merged
      smoothly with the original data (default True).

    :return: Corrected vector
    """
  
    n = np.size(vector)
    vector = vector.astype(float)
    if not np.isnan(bad_value):
        vector[np.nonzero(vector == bad_value)] = np.nan

    if np.all(np.isnan(vector)):
        raise Exception("The given vector has only bad values")

    # vector used to fit is smoothed
    if smoothing:
        smooth_vector = smooth(vector, deg=int(n*0.1), kind='median')
    else: smooth_vector = np.copy(vector)


    # create vectors containing only valid values for interpolation
    x = np.arange(n)[np.nonzero(~np.isnan(smooth_vector*vector))]
    new_vector = smooth_vector[np.nonzero(~np.isnan(smooth_vector*vector))]
 
    if not polyfit:
        finterp = interpolate.UnivariateSpline(x, new_vector, k=deg, s=0)
        result = finterp(np.arange(n))
    else:
        coeffs = np.polynomial.polynomial.polyfit(
            x, new_vector, deg, w=None, full=True)
        fit = np.polynomial.polynomial.polyval(
            np.arange(n), coeffs[0])
        result = np.copy(vector)
        result[np.nonzero(np.isnan(vector))] = fit[np.nonzero(np.isnan(vector))]

    # borders around the corrected points are smoothed
    if smoothing:
        zeros_vector = np.zeros_like(result)
        zeros_vector[np.nonzero(np.isnan(vector))] = 1.
        zeros_vector = smooth(zeros_vector, deg=int(n*0.1),
                              kind='cos_conv')
        zeros_vector[np.nonzero(np.isnan(vector))] = 1.
        
        vector[np.nonzero(np.isnan(vector))] = 0.
        result = result*zeros_vector + vector*(1.-zeros_vector)
        
    return result

def fft_filter(a, cutoff_coeff, width_coeff=0.2, filter_type='high_pass'):
    """Simple lowpass or highpass FFT filter (high pass or low pass)

    Filter shape is a gaussian.

    :param a: Vector to filter

    :param cutoff_coeff: Coefficient defining the position of the cut
      frequency (Cut frequency = cut_coeff * vector length)

    :param width_coeff: (Optional) Coefficient defining the width of
      the smoothed part of the filter (width = width_coeff * vector
      length) (default 0.2)

    :param filter_type: (Optional) Type of filter to use. Can be
      'high_pass' or 'low_pass'.

    :return: Filtered vector (NaNs are replaced by the median)
    """
    if cutoff_coeff < 0. or cutoff_coeff > 1.:
        raise Exception('cutoff_coeff must be between 0. and 1.')
    if width_coeff < 0. or width_coeff > 1.:
        raise Exception('width_coeff must be between 0. and 1.')
        
    if filter_type == 'low_pass':
        lowpass = True
    elif filter_type == 'high_pass':
        lowpass = False
    else:
        raise Exception(
            "Bad filter type. Must be 'low_pass' or 'high_pass'")
    
    a = np.array(a, dtype=float) # copied because NaNs are replaced
    n = a.size
    half_n = n // 2

    # design of one half of the window
    icut = int(n * cutoff_coeff)
    width = half_n * width_coeff
    border = orb.utils.spectrum.gaussian1d(
        np.arange(2 * math.ceil(width), dtype=float),
        0., 1., half_n * cutoff_coeff - icut, width / 1.5)
    border[0] = 1.

    minx = icut - int(width / 2.)
    maxx = minx + border.size
    if minx < 0:
        border = border[-minx:]
        minx = 0
    if maxx >= half_n:
        border = border[:half_n-maxx]
        maxx = half_n
    half_window = np.zeros(half_n, dtype=float)
    half_window[minx:maxx] = border
    if minx > 0:
        half_window[:minx+1] = 1.

    if not lowpass:
        half_window = 1. - half_window

    window = np.concatenate(
        (half_window, half_window[-1:] if n%2 else [], half_window[::-1]))

    nans = np.isnan(a)
    if nans.any():
        a[nans] = np.nanmedian(a)

    return np.fft.ifft(np.fft.fft(a) * window).real

def polyfit1d(a, deg, w=None, return_coeffs=False):
    """Fit a polynomial to a 1D vector.
    
    :param a: Vector to fit
    
    :param deg: Fit degree
    
    :param return_coeffs: (Optional) If True return fit coefficients
      as returned by numpy.polynomial.polynomial.polyfit() (default
      False).

    :param w: (Optional) If not None, weights to apply to the
      fit. Must have the same shape as the vector to fit (default
      None)
    """
    n = a.shape[0]
    nonans = ~np.isnan(a) * ~np.isinf(a)
    nonans_ind = np.nonzero(nonans)
    
    if w is not None:
        w = np.array(w, dtype=float)
        nonans *= (~np.isnan(w) * ~np.isinf(w))
        nonans_ind = np.nonzero(nonans)
        w = w[nonans_ind]
        
    x = np.arange(n)[nonans_ind]
    
    a = a[nonans_ind]
    
    coeffs = np.polynomial.polynomial.polyfit(
        x, a, deg, w=w, full=True)
        
    fit = np.polynomial.polynomial.polyval(
        np.arange(n), coeffs[0])
    if not return_coeffs:
        return fit
    else:
        return fit, coeffs

def interpolate_size(a, size, deg):
    """Change size of a vector by interpolation

    :param a: vector to interpolate

    :param size: New size of the vector

    :param deg: Interpolation degree

    :return: Interpolated vector
    """
    if a.dtype != complex:
        f = interpolate.UnivariateSpline(np.arange(a.shape[0]), a, k=deg, s=0)
        return f(np.arange(size)/float(size - 1) * float(a.shape[0] - 1))
    else:
        result = np.empty(size, dtype=complex)
        f_real = interpolate.UnivariateSpline(
            np.arange(a.shape[0]), a.real, k=deg, s=0)
        result.real = f_real(
            np.arange(size)/float(size - 1) * float(a.shape[0] - 1))
        f_imag = interpolate.UnivariateSpline(
            np.arange(a.shape[0]), a.imag, k=deg, s=0)
        result.imag = f_imag(
            np.arange(size)/float(size - 1) * float(a.shape[0] - 1))
        return result
        
def interpolate_axis(a, new_axis, deg, old_axis=None, fill_value=np.nan):
    """Interpolate a vector along a new axis.

    :param a: vector to interpolate

    :param new_axis: Interpolation axis

    :param deg: Interpolation degree

    :param old_axis: (Optional) Original vector axis. If None,
      a regular range axis is assumed (default None).

    :param fill_value: (Optional) extrapolated points are filled with
      this value (default np.nan)

    :return: Interpolated vector (same size as new_axis)
    """
    returned_vector=False
    if old_axis is None:
        old_axis = np.arange(a.shape[0])
    elif old_axis[0] > old_axis[-1]:
        old_axis = old_axis[::-1]
        a = a[::-1]
        new_axis = new_axis[::-1]
        returned_vector=True

    if np.sum(np.isnan(a)) > 0:
            nonnans = np.nonzero(~np.isnan(a))
            old_axis = old_axis[nonnans]
            a = a[nonnans]

    if a.dtype != complex:
        f = interpolate.UnivariateSpline(old_axis, a, k=deg, s=0)
        result = f(new_axis.astype(np.float64))
    else:
        result = np.empty(new_axis.shape[0], dtype=complex)
        f_real = interpolate.UnivariateSpline(old_axis, np.real(a), k=deg, s=0)
        result.real = f_real(new_axis.astype(np.float64))
        f_imag = interpolate.UnivariateSpline(old_axis, np.imag(a), k=deg, s=0)
        result.imag = f_imag(new_axis.astype(np.float64))
            
    if returned_vector:
        result = result[::-1]
        old_axis = old_axis[::-1]
        new_axis = new_axis[::-1]

    # extrapolated parts are set to fil__value
    result[np.nonzero(new_axis > np.max(old_axis))] = fill_value
    result[np.nonzero(new_axis < np.min(old_axis))] = fill_value
    return result


@numba.njit(cache=True)
def _robust_unwrap(vec, dis):
    """Compiled core of :py:func:`robust_unwrap`

    :param vec: 1d vector of floats
    :param dis: Discontinuity

    :return: Unwrapped vector
    """
    nvec = np.fmod(vec, dis)
    last = np.nan
    for i in range(nvec.size):
        if np.isnan(nvec[i]): continue
        if np.isnan(last): # first valid value
            if abs(nvec[i] - dis) < abs(nvec[i]):
                nvec[i] -= dis
        else:
            nvec[i] = last + np.fmod(nvec[i] - last, dis)
            if abs(nvec[i] - last - dis) < abs(nvec[i] - last):
                nvec[i] -= dis
            elif abs(nvec[i] - last + dis) < abs(nvec[i] - last):
                nvec[i] += dis
        last = nvec[i]
    return nvec


def robust_unwrap(vec, dis):
    """Unwrap a vector with a given discontinuity. Robust to nans.

    Note that the returned vector will start somewhere around 0 since
    all modulo bias is removed.

    :param vec: 1d Vector to unwrap.

    :param dis: discontinuity (eg. np.pi)

    :return: Unwrapped vector. The NaNs of the input are kept.
    """
    orb.utils.validate.is_1darray(vec)
    
    vec = vec.astype(float)
    nvec = _robust_unwrap(vec, float(dis))

    # validation
    ok = ~np.isnan(nvec)
    check = (nvec[ok] - vec[ok]) / dis # should be integers
    bad = ~np.isclose(check, np.round(check))
    if np.any(bad):
        i = np.nonzero(ok)[0][np.argmax(bad)]
        raise RuntimeError('unwrapped value {} is not close to the original value {} modulo {}'.format(nvec[i], vec[i], dis))
    return nvec


def complex2float(a):
    """Concatenate the real part and the imaginary part of a vector in one
    vector of floats.

    :param a: Tuple (real part, imaginary part)

    :return: 1d vector of floats
    """
    return np.concatenate([a[0], a[1]])

def float2complex(a):
    """Inverse of :py:func:`~complex2float`.

    :param a: 1d vector of floats

    :return: Tuple (real part, imaginary part)
    """
    return (a[:a.size//2], a[a.size//2:])
    


class Interp2d(object):
    """Linear interpolation of a 2D array sampled on a regular grid.

    Replacement of scipy.interpolate.interp2d (removed from SciPy
    1.14) restricted to the use made of it in ORB: linear
    interpolation on a regular grid, points outside of the grid are
    given the value of the nearest border. The call conventions and
    the shape of the output are those of interp2d.

    :param x: Grid coordinates along the columns of z.

    :param y: Grid coordinates along the rows of z.

    :param z: 2D array of shape (y.size, x.size)
    """

    def __init__(self, x, y, z):
        """Compute the coefficients of the interpolation. See the class
        documentation for the parameters.

        :param x: Grid coordinates along the columns of z

        :param y: Grid coordinates along the rows of z

        :param z: Values, array of shape (y.size, x.size)
        """
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        z = np.asarray(z, dtype=float)
        if z.shape != (y.size, x.size):
            raise ValueError(
                'z must have shape (y.size, x.size) = ({}, {})'.format(
                    y.size, x.size))
        self._spline = interpolate.RectBivariateSpline(
            x, y, z.T, kx=1, ky=1, s=0)

    def __call__(self, x, y):
        """Return the interpolated values on the grid defined by x and y.

        :param x: coordinates along the columns (scalar or 1D array)

        :param y: coordinates along the rows (scalar or 1D array)

        :return: an array of shape (y.size, x.size), or (x.size,) if y
          contains only one value (same output as interp2d).
        """
        x = np.sort(np.atleast_1d(np.asarray(x, dtype=float)).ravel())
        y = np.sort(np.atleast_1d(np.asarray(y, dtype=float)).ravel())
        z = np.atleast_2d(self._spline(x, y)).T
        if len(z) == 1:
            z = z[0]
        return np.array(z)
