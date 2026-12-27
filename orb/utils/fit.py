#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: fit.py

"""Functions used to prepare the fits: estimation of the velocity and of the
flux of the emission lines, and creation of the input parameters.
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
import scipy.signal
import orb.constants
import gvar
import orb.utils.validate
import orb.utils.spectrum
import orb.utils.stats
import copy

def vel2sigma(vel, lines, axis_step):
    """Convert a velocity in km/s to a broadening in channels.

    :param vel: velocity in km/s
    :param lines: line position in the unit of axis_step
    :param axis_step: axis step size

    :return: broadening in channels (always positive)
    """
    sigma = lines * vel / orb.constants.LIGHT_VEL_KMS
    sigma /= axis_step # convert sigma cm-1->pix
    return gvar.fabs(sigma)


def sigma2vel(sigma, lines, axis_step):
    """Convert a broadening in channels to a velocity in km/s

    :param sigma: broadening in channels
    :param lines: line position in the unit of axis_step
    :param axis_step: axis step size

    :return: velocity in km/s (always positive)
    """
    vel = sigma * axis_step # convert sigma pix->cm-1
    # convert sigma cm-1-> km/s
    vel = orb.constants.LIGHT_VEL_KMS * vel / lines
    return gvar.fabs(vel)


def gvardict2pickdict(gvardict):
    """Convert a dictionary containing gvars into a nice pickable
    dictionary with couples of _mean / _sdev keys.

    Use the pickdict2gvardict to return to the original dictionary.

    :param gvardict: Dictionary which may contain gvar.GVar instances.

    :return: A dictionary without gvars. Values with no uncertainty are
      kept unchanged.
    """
    if not isinstance(gvardict, dict):
        raise TypeError('gvardict must be a dict instance')
    idict = dict()
    for ikey in gvardict:
        try:
            _mean = gvar.mean(gvardict[ikey])
            _sdev = gvar.sdev(gvardict[ikey])
            if not np.all(_sdev == 0.):
                idict[ikey + '_mean'] = _mean
                idict[ikey + '_sdev'] = _sdev
            else: raise TypeError
        except ValueError:
            idict[ikey] = gvardict[ikey]
        except TypeError:
            idict[ikey] = gvardict[ikey]
        except AttributeError:
            idict[ikey] = gvardict[ikey]
    return idict

def pickdict2gvardict(pickdict):
    """Invert gvardict2pickdict.

    :param pickdict: Dictionary returned by gvardict2pickdict.

    :return: A dictionary in which each couple of _mean / _sdev keys is
      replaced by one gvar.GVar.
    """
    if not isinstance(pickdict, dict):
        raise TypeError('pickdict must be a dict instance')
    pickdict = copy.copy(pickdict)
    idict = dict()
    _all_keys = list(pickdict.keys())
    for ikey in _all_keys:
        if ikey in pickdict:
            if '_mean' in ikey:
                prefix = ikey[:-len('_mean')]
                if prefix + '_sdev' in pickdict:
                    idict[prefix] = gvar.gvar(pickdict[ikey], pickdict[prefix + '_sdev'])
                    del pickdict[ikey]
                    del pickdict[prefix + '_sdev']
                else:
                    idict[ikey] = pickdict[ikey]
            else:
                idict[ikey] = pickdict[ikey]
    return idict

def paramslist2pick(paramslist):
    """Convert a list of dictionaries containing gvars into a pickable list.

    :param paramslist: List of dictionaries.

    :return: List of dictionaries, see
      :py:func:`~orb.utils.fit.gvardict2pickdict`.
    """
    orb.utils.validate.is_iterable(paramslist, object_name='paramslist')
    pick = list()
    for idict in paramslist:
        pick.append(gvardict2pickdict(idict))
    return pick

def pick2paramslist(picklist):
    """Invert paramslist2pick.

    :param picklist: List of dictionaries returned by paramslist2pick.

    :return: List of dictionaries, see
      :py:func:`~orb.utils.fit.pickdict2gvardict`.
    """
    orb.utils.validate.is_iterable(picklist, object_name='picklist')
    paramslist = list()
    for idict in picklist:
        paramslist.append(pickdict2gvardict(idict))
    return paramslist


def get_comb(lines_cm1, vel, axis, oversampling_ratio):
    """Return a comb: the sum of the sinc line shapes of a set of lines
    shifted by the same velocity. Each line has a flux of 1.

    :param lines_cm1: Rest wavenumbers of the lines in cm-1.

    :param vel: Velocity in km/s.

    :param axis: Axis of the spectrum in cm-1.

    :param oversampling_ratio: Ratio of the total number of steps of the
      interferogram over the number of steps on its longest side (2 for a
      symmetric interferogram).

    :return: A tuple (comb divided by the number of lines, array with one
      spectrum by line).
    """
    axis_step = axis[1] - axis[0]
    lines_cm1 = np.copy(lines_cm1)
    fwhm_pix = orb.utils.spectrum.compute_line_fwhm_pix(oversampling_ratio=oversampling_ratio)
    lines_cm1 += orb.utils.spectrum.line_shift(vel, lines_cm1, wavenumber=True, relativistic=False)
    lines_pix = (lines_cm1 - axis[0]) / axis_step

    comb = np.zeros_like(axis)
    x = np.arange(len(axis))
    flux = orb.utils.spectrum.sinc1d_flux(1, fwhm_pix)
    combl = list()
    for iline in lines_pix:
        icomb = orb.utils.spectrum.sinc1d(x, 0, 1, iline, fwhm_pix) / flux
        combl.append(icomb)
        comb += icomb
    return comb / len(lines_pix), np.array(combl)

def prepare_combs(lines_cm1, axis, vel_range, oversampling_ratio, precision):
    """Compute the combs over a range of velocities.

    :param lines_cm1: Rest wavenumbers of the lines in cm-1.

    :param axis: Axis of the spectrum in cm-1.

    :param vel_range: A tuple (vel_min, vel_max) in km/s.

    :param oversampling_ratio: See :py:func:`~orb.utils.fit.get_comb`.

    :param precision: Number of velocities by channel. Must be >= 1.

    :return: A tuple (list of combs, velocities), see
      :py:func:`~orb.utils.fit.get_comb`.
    """
    assert precision >= 1, 'precision must be >= 1'
    axis_step_vel = orb.utils.spectrum.compute_radial_velocity(
        np.min(lines_cm1) - axis[1] + axis[0], np.min(lines_cm1), wavenumber=True, relativistic=False)
    vels = np.linspace(vel_range[0], vel_range[1], max(3, int((vel_range[1] - vel_range[0]) / axis_step_vel * precision) + 1))
    
    combs = list()
    for i in range(len(vels)):
        combs.append(get_comb(lines_cm1, vels[i], axis, oversampling_ratio))
    return combs, vels

def estimate_velocity_prepared(spectrum, vels, combs, precision, filter_range_pix,
                               max_comps, lines_cm1, axis, oversampling_ratio,
                               threshold=2.5, return_score=False, prod=True,
                               clean=False):
    """Provide a velocity estimate. Most of the input should be computed
    with a dedicated function such as
    fft.Spectrum.prepare_velocity_estimate.

    The spectrum is correlated with a comb of lines for each tested
    velocity, which gives a score. The highest peak of the score above the
    threshold is the velocity of the first component. The component is then
    subtracted from the spectrum and the next one is searched for.

    :param spectrum: Spectrum (only its real part is used).

    :param vels: Tested velocities in km/s.

    :param combs: List of combs, one by velocity, see
      :py:func:`~orb.utils.fit.prepare_combs`.

    :param precision: Number of tested velocities by channel. The width
      of a peak of the score must be at least precision/2.

    :param filter_range_pix: A tuple (min, max) in channels. Only this
      range is considered.

    :param max_comps: Maximum number of components to detect.

    :param lines_cm1: Rest wavenumbers of the lines in cm-1.

    :param axis: Axis of the spectrum in cm-1.

    :param oversampling_ratio: See :py:func:`~orb.utils.fit.get_comb`.

    :param threshold: (Optional) Detection threshold as a factor of the
      std of the calculated score. It is multiplied by 2 if prod is True
      (default 2.5).

    :param return_score: (Optional) If True, the scores of the detected
      components are also returned (default False).

    :param prod: (Optional) If True, the score is the geometric mean of
      the scores of the lines: a velocity is favored if all the lines are
      present. If False the score is their mean (default True).

    :param clean: (Optional) Clean the velocities from unresolved
      components: when two components are closer than the FWHM only the
      one with the highest score is kept (default False).

    :return: A list of velocities of length max_comps, or a tuple
      (velocities, scores) if return_score is True. Components which are
      not detected are set to nan.
    """

    fwhm_pix = orb.utils.spectrum.compute_line_fwhm_pix(
        oversampling_ratio=oversampling_ratio)

    # model of a component: the amplitude of each line is the value of the
    # spectrum at the center of the line
    def get_component(_spec, vel, lines_cm1, axis):
        axis_step = axis[1] - axis[0]
        lines = np.copy(lines_cm1)
        lines += orb.utils.spectrum.line_shift(
            vel, lines, wavenumber=True, relativistic=False)
        lines_pix = (lines - axis[0]) / axis_step

        amps = np.clip(_spec[lines_pix.astype(int)], 0, np.max(_spec))
        comb = np.zeros_like(axis)
        x = np.arange(len(axis))
        flux = orb.utils.spectrum.sinc1d_flux(1, fwhm_pix)
        for iline, iamp in zip(lines_pix, amps):
            comb += orb.utils.spectrum.sinc1d(x, 0, iamp, iline, fwhm_pix)
        return comb

    spectrum = np.copy(spectrum)
    _spec = spectrum.real[filter_range_pix[0]:filter_range_pix[1]]
    _axis = np.copy(axis[filter_range_pix[0]:filter_range_pix[1]])
    back = np.nanmedian(_spec)
    _spec -= back
    std = orb.utils.stats.unbiased_std(_spec)

    estimated_vels = list()
    scores = list()
    
    if prod: threshold *= 2
    
    for i in range(max_comps):
        if not prod:
            score = np.empty_like(vels)
            for i in range(len(vels)):
                score[i] = np.nansum(combs[i][0][filter_range_pix[0]:filter_range_pix[1]] * _spec)
            score_norm = np.nanmax(score)
            score /= score_norm
            score[np.isnan(score)] = 0

        else:
            score = np.ones_like(vels)
            mat = np.ones_like(combs[0][1])
            mat = mat[:,filter_range_pix[0]:filter_range_pix[1]]
            mat *= _spec

            for i in range(len(vels)):
                imat = np.nansum(mat * combs[i][1][:,filter_range_pix[0]:filter_range_pix[1]], axis=1)
                score[i] = np.prod(np.abs(imat)**(1/mat.shape[0]))

            score_norm = np.nanmax(score)
            score /= score_norm
            score[np.isnan(score)] = 0
            
        ithreshold = np.nanmedian(score) + threshold * orb.utils.stats.unbiased_std(score)

        p = scipy.signal.find_peaks(
            score,
            height=(ithreshold, 2),
            width=precision/2)
        peaks = p[0][np.argsort(p[1]['peak_heights'])[::-1]]

        # import pylab as pl
        # pl.figure()
        # pl.plot(vels, score, c='red')
        # pl.axhline(ithreshold)
        # pl.scatter(vels[peaks], np.sort(p[1]['peak_heights'])[::-1])

        if len(peaks) > 0:
            
            ibest_vel = vels[peaks[0]]
            
            # create detected component to remove from _spec
            icomp = get_component(_spec, ibest_vel, lines_cm1, _axis)
            _spec -= icomp
            # pl.figure()
            # pl.plot(_spec)
            # pl.plot(icomp)
                    
            estimated_vels.append(ibest_vel)
            scores.append(score[peaks[0]] * score_norm)
        else:
            break


    # clean found velocities
    if clean:
        fwhm_vel = orb.utils.spectrum.compute_radial_velocity(
            np.min(lines_cm1) - (axis[1] - axis[0]) * fwhm_pix,
            np.min(lines_cm1), wavenumber=True, relativistic=False)

        estimated_vels = np.array(estimated_vels)
        scores = np.array(scores)
        # components are checked from the last detected to the first one
        for ii in range(len(estimated_vels))[::-1]:
            icheck = np.abs(estimated_vels - estimated_vels[ii])
            icheck[ii] = np.nan
            if np.any(icheck < fwhm_vel):
                estimated_vels[ii] = np.nan

        scores = list(scores[~np.isnan(estimated_vels)])
        estimated_vels = list(estimated_vels[~np.isnan(estimated_vels)])
    
    if max_comps <= len(estimated_vels):
        estimated_vels = estimated_vels[:max_comps]
        scores = scores[:max_comps]
    else:
        estimated_vels += list([np.nan]) * (max_comps - len(estimated_vels))
        scores += list([np.nan]) * (max_comps - len(scores))
        
    if return_score:
        return estimated_vels, scores
    return estimated_vels

def estimate_flux(spectrum, axis, lines_cm1, vel, filter_range_pix, oversampling_ratio, return_amp=False):
    """Provide a fast estimate of the flux of emission lines of known
    velocity. The amplitude is the maximum of the spectrum around each line
    (+/- 3 FWHM) once the median of the spectrum is subtracted.

    :param spectrum: Spectrum (only its real part is used).

    :param axis: Axis of the spectrum in cm-1.

    :param lines_cm1: Rest wavenumbers of the lines in cm-1.

    :param vel: Velocity in km/s.

    :param filter_range_pix: A tuple (min, max) in channels. Only this
      range is considered.

    :param oversampling_ratio: See :py:func:`~orb.utils.fit.get_comb`.

    :param return_amp: (Optional) If True, the amplitudes are returned
      instead of the fluxes (default False).

    :return: A list with one value by line: flux of a sinc in the unit of
      the spectrum multiplied by a number of channels, or amplitude. Nan if
      the velocity is nan.
    """
    spectrum = np.copy(spectrum)
    axis_step = axis[1] - axis[0]
    lines_cm1 = np.copy(lines_cm1)
    fwhm_pix = orb.utils.spectrum.compute_line_fwhm_pix(oversampling_ratio=oversampling_ratio)
    lines_cm1 += orb.utils.spectrum.line_shift(vel, lines_cm1, wavenumber=True, relativistic=False)
    lines_pix = (lines_cm1 - axis[0]) / axis_step

    _spec = spectrum.real[int(filter_range_pix[0]):int(filter_range_pix[1])]
    back = np.nanmedian(_spec)
    _spec -= back

    fluxes = list()
    try:
        lines_pix[0]
    except IndexError:
        lines_pix = [lines_pix, ]
    for iline in lines_pix:
        if np.isnan(iline):
            fluxes.append(np.nan)
            continue
        iline -= int(filter_range_pix[0])
        amp = np.nanmax(_spec[int(iline-fwhm_pix*3):int(iline+fwhm_pix*3)+1])
        if return_amp:
            fluxes.append(amp)
        else:
            fluxes.append(orb.utils.spectrum.sinc1d_flux(amp, fwhm_pix))
    return fluxes

def BIC(residual, k):
    """Bayesian Information Criterion
    https://en.wikipedia.org/wiki/Bayesian_information_criterion

    :param residual: Fit residual (as a vector)

    :param k: Number of free parameters of the model

    :return: BIC value. When models are compared, the lowest is the best.
    """
    n = residual.size    
    return n * np.log(np.sum(residual**2)/n) + k * np.log(n)
