#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: stats.py

"""Statistical functions robust to NaNs and outliers."""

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
import sys

def robust_modulo(_dat, mod):
    """Return an array modulo mod. 

    Returned values have the smallest possible absolute
    value. e.g. -1.1 % 1 = -0.1, -0.6 % 1 = 0.4. This is perfect to
    compute the residual of a phase fit (which is known modulo pi)

    This is robust to NaN and fast.

    :param _dat: Array of values
    :param mod: Modulo

    :return: Array of values between -mod/2 and mod/2
    """
    warnings.simplefilter('ignore', RuntimeWarning)
    _dat = np.copy(_dat)
    nonan = ~np.isnan(_dat)
    sup = (_dat > mod/2.) * nonan
    while np.any(sup):
        sys.stdout.write('\r{}'.format(np.sum(sup)))
        sys.stdout.flush()
        _dat[sup] -= mod
        sup = (_dat > mod/2.) * nonan
    inf = (_dat < -(mod/2.)) * nonan
    while np.any(inf):
        sys.stdout.write('\r{}'.format(np.sum(inf)))
        sys.stdout.flush()
        _dat[inf] += mod
        inf = (_dat < -(mod/2.)) * nonan
    sys.stdout.write('completed\n')
    return _dat

def unbiased_std(a):
    """Return the std based on the interquartile range.

    Robust to outliers, but the underlying distribution must be Normal-ish

    https://en.wikipedia.org/wiki/Robust_measures_of_scale

    :param a: Distribution of values

    :return: Standard deviation
    """
    return np.diff(np.nanpercentile(a, [25,75]))[0]/1.349

def unbiased_mean(a, perc=16):
    """Return an unbiased measure of the mean.

    Robust to outliers, but the underlying distribution must be Normal-ish between the choosen percentile limit.

    :param a: Distribution of values
    :param perc: (Optional) Percentage of the lowest and of the highest values
      which are not considered (default 16, i.e. only the values at less than 1
      sigma are kept).

    :return: Mean of the central part of the distribution
    """
    a_sorted = np.array(a).flatten()
    a_sorted = np.sort(a_sorted[~np.isnan(a_sorted)])
    return np.nanmean(a_sorted[int(len(a_sorted)*perc/100):int(np.ceil(len(a_sorted)* (1-perc/100)))])

def _robust_apply(func, a):
    """Apply a numpy nan-function on an array. Infinite values are
    considered as NaNs. The real and imaginary parts of a complex array
    are treated separately.

    :param func: Function to apply (e.g. np.nanmean)

    :param a: An array (it is not modified)

    :return: A float or a complex
    """
    if a.dtype == np.dtype(float) or a.dtype == np.dtype(complex):
        isinf = np.isinf(a)
        if np.any(isinf):
            a = np.where(isinf, np.nan, a)

    if a.dtype == np.dtype(complex):
        return complex(func(a.real), func(a.imag))
    return func(a)

def _warn_if_nan(result, warn):
    """Log a warning if a result is NaN

    :param result: Result of the operation (float or complex)
    :param warn: If False nothing is logged

    :return: The result
    """
    if warn and np.isnan(result.imag) and np.isnan(result.real):
        logging.warning('Only NaN values found in the given array')
    return result

def robust_mean(a, weights=None, warn=True):
    """Compute the mean of a distribution even with NaN values

    :param a: A distribution of values

    :param weights: Weights of each value of a (Must have the same
      length as a). If None, weights are all considered equal to 1
      (default None).

    :param warn: If True, warnings are raised.

    :return: The mean

    .. note:: To get a weighted mean, the mean of the weights must be equal to 1
      (see :py:func:`~robust_average`).
    """
    if not isinstance(a, np.ndarray):
        a = np.array(a)
    
    if weights is None:
        result = _robust_apply(np.nanmean, a)
    else:
        result = robust_average(a, weights)

    return _warn_if_nan(result, warn)

def robust_average(a, weights):
    """Compute the weighted average of a distribution even with NaN
    values.

    :param a: A distribution of values

    :param weights: Weights of each value of a (must have the same
      shape as a).

    .. note:: To get a weighted average the MEAN of the weights must
      be equal to 1.

    :return: Mean of the array multiplied by its weights
    """
    a = np.asarray(a)
    weights = np.asarray(weights)
    if a.shape != weights.shape:
        raise Exception('Array and weights must have same shape')

    if np.iscomplexobj(a) or np.iscomplexobj(weights):
        return complex(robust_average(a.real, weights.real),
                       robust_average(a.imag, weights.imag))

    def inf2nan(x):
        """Replace infinite values by NaNs"""
        if x.dtype != np.dtype(float): return x
        return np.where(np.isinf(x), np.nan, x)

    return np.nanmean(inf2nan(a) * inf2nan(weights))

def robust_std(a, warn=True):
    """Compute the std of a distribution even with NaN values

    :param a: A distribution of values

    :param warn: If True, warnings are raised.

    :return: The standard deviation
    """
    if not isinstance(a, np.ndarray):
        a = np.array(a)
        
    return _warn_if_nan(_robust_apply(np.nanstd, a), warn)

def robust_sum(a, warn=True):
    """Compute the sum of a distribution (skip NaN values)

    :param a: A distribution of values

    :param warn: If True, warnings are raised.

    :return: The sum
    """
    if not isinstance(a, np.ndarray):
        a = np.array(a)
        
    return _warn_if_nan(_robust_apply(np.nansum, a), warn)

def robust_median(a, warn=True):
    """Compute the median of a distribution (skip NaN values).

    :param a: A distribution of values

    :param warn: If True, warnings are raised.

    :return: The median
    """
    if not isinstance(a, np.ndarray):
        a = np.array(a)
        
    return _warn_if_nan(_robust_apply(np.nanmedian, a), warn)

def sigmacut(x, sigma=3., min_values=3, central_value=None, warn=False,
             return_index_list=False):
    """Return a distribution after a sigma cut rejection
    of the too deviant values.

    :param x: The distribution to cut
    
    :param sigma: (Optional) Number of sigma above which values are
      considered as deviant (default 3.)

    :param min_values: (Optional) Minimum number of values to return
      (default 3)

    :param central_value: (Optional) If not none, this value is used as
      the central value of the cut. Else the median of the
      distribution is used as the central value (default None)

    :param warn: (Optional) If False no warning message is printed
      (default False).

    :param return_index_list: (Optional) If True the list of the non
      rejected values is returned also (default False).
    """
    if np.size(x) <= min_values:
        if warn:
            logging.warning("No sigma-cut done because the number of values (%d) is too low"%np.size(x))
        return x

    return _sigmacut(
        np.array(x).astype(float).flatten(), sigma, min_values,
        central_value=central_value, return_index_list=return_index_list)

def _sigmacut(x, sigma, min_values, central_value=None,
              return_index_list=False):
    """Sigma cut of a 1D vector of floats. See :py:meth:`~sigmacut`.

    :param x: 1D vector of floats

    :param sigma: Number of standard deviations over which values are
      rejected.

    :param min_values: Minimum number of values to keep

    :param central_value: (Optional) If None the median is used, and updated
      at each iteration (default None).

    :param return_index_list: (Optional) If True the indexes of the kept
      values are also returned (default False).

    :return: Kept values, or a tuple (kept values, indexes).
    """
    index_list = np.arange(x.size)
    nans = np.isnan(x)
    if nans.any():
        index_list = index_list[~nans]
        x = x[~nans]

    while True:
        # the median and the std of an empty distribution are NaN
        center = np.nanmedian(x) if central_value is None else central_value
        limit = sigma * np.nanstd(x)
        ok = (x < center + limit) * (x > center - limit)
        new_sz = np.count_nonzero(ok)
        if new_sz == x.size or new_sz <= min_values:
            break
        x = x[ok]
        index_list = index_list[ok]

    if return_index_list:
        return x, index_list
    return x

def meansigcut2d(x, sigma=3, min_values=3, axis=0):
    """Return the sigma cut mean of a 2d array along a given axis.

    :param x: The 2d array

    :param sigma: (Optional) Number of sigma above which values are
      considered as deviant (default 3)

    :param min_values: (Optional) Minimum number of values to return
      (default 3)

    :param axis: (Optional) Axis number. Must be 0 or 1 (default 0).
    """
    x = np.asarray(x, dtype=float)
    if axis == 0:
        x = x.T
    return np.array([np.nanmean(_sigmacut(iline, sigma, min_values))
                     for iline in x], dtype=float)

def part_value(distrib, coeff):
    """Return the value lying between two parts of a partition

    The partition process is nan robusts. It is made over a
    distribution cleaned from nans.

    :param distrib: A 1D array of floats.

    :param coeff: Partition coefficient (must be >= 0. and <= 1.). If
      0 return the min of the distribution and if 1 return the max.
    """
    coeff = max(0., min(1., coeff)) # coeff is coerced between 0 and 1
    if coeff == 0:
        return np.nanmin(distrib)
    if coeff == 1:
        return np.nanmax(distrib)

    cleaned_distrib = distrib[~np.isnan(distrib)]
    k = max(1, min(int(coeff * cleaned_distrib.size),
                   cleaned_distrib.size - 1))
    return np.partition(cleaned_distrib, k)[k]
