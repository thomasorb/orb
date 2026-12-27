#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: fitmodel.py

## Copyright (c) 2010-2026 Thomas Martin <thomas.martin.1@ulaval.ca>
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

"""Compiled version of the model fitted by :py:class:`orb.fit.FitVector`.

The model (emission lines + polynomial continuum, both possibly
multiplied by a filter) and its exact derivatives with respect to the
free parameters are computed in one pass with numba. The least-squares
algorithm needs the derivatives at each iteration. When they are not
provided, they are estimated with finite differences, i.e. with one
more evaluation of the whole model for each free parameter.

:py:func:`compile_model` translates the models of a FitVector into a
:py:class:`CompiledModel`. It returns None if one of the models is not
handled (e.g. phased line shapes, complex spectra or user defined
models), in which case FitVector uses the general python models.
"""

import math

import numba
import numpy as np

import orb.constants

FMODELS = {'sinc': 0, 'gaussian': 1, 'sincgauss': 2}
"""Line shapes handled by the compiled model"""

LINE_PARAMS = ('amp', 'pos', 'fwhm', 'sigma')
"""Parameters of a line (order of the columns of the parameters arrays)"""

FIXED, FREE, COVARYING = 0, 1, 2

SINC_COEFF = float(orb.constants.FWHM_SINC_COEFF)
GAUSS_COEFF = 2. * math.sqrt(2. * math.log(2.))
LIGHT_VEL_KMS = float(orb.constants.LIGHT_VEL_KMS)

MAX_A2 = math.log(np.finfo(float).max)
"""Above this value exp(a**2) is infinite and sincgauss is not defined
(see orb.cgvar.sincgauss_real)"""


def _get_faddeeva_coeffs(n):
    """Return the coefficients of the rational approximation of the
    Faddeeva function given by Weideman (1994, SIAM J. Numer. Anal. 31,
    1497).

    :param n: Number of coefficients
    """
    m = 2 * n
    k = np.arange(-m + 1, m)
    scale = math.sqrt(n / math.sqrt(2.))
    t = scale * np.tan(k * np.pi / m / 2.)
    f = np.concatenate(([0.], np.exp(-t**2) * (scale**2 + t**2)))
    coeffs = np.fft.fft(np.fft.fftshift(f)).real / (2 * m)
    return scale, coeffs[1:n + 1][::-1].copy()

FADDEEVA_SCALE, FADDEEVA_COEFFS = _get_faddeeva_coeffs(40)


@numba.njit(cache=True, error_model="numpy")
def faddeeva(z):
    """Faddeeva function w(z) = exp(-z**2) * erfc(-1j * z), for Im(z) >= 0

    :param z: Complex number

    :return: Complex value w(z)
    """
    if z.real**2 + z.imag**2 > 64.:
        # continued fraction (Laplace)
        ans = z
        for i in range(10, 0, -1):
            ans = z - 0.5 * i / ans
        return 1j / math.sqrt(math.pi) / ans

    iz = 1j * z
    denom = 1. / (FADDEEVA_SCALE - iz)
    ratio = (FADDEEVA_SCALE + iz) * denom
    poly = 0j
    for coeff in FADDEEVA_COEFFS:
        poly = poly * ratio + coeff
    return 2. * poly * denom**2 + denom / math.sqrt(math.pi)


@numba.njit(cache=True, error_model="numpy")
def _fill_sinc(xmin, pos, fwhm, shape, dpos, dfwhm):
    """Compute a sinc of amplitude 1 and its derivatives.

    :param xmin: Channel of the first computed sample
    :param pos: Position of the line (in channels)
    :param fwhm: FWHM of the sinc (in channels)
    :param shape: Output array
    :param dpos: Output array: derivative with respect to pos
    :param dfwhm: Output array: derivative with respect to fwhm
    """
    scale = math.pi * SINC_COEFF / fwhm
    for i in range(shape.size):
        u = (xmin + i - pos) * scale
        if abs(u) < 1e-3:
            value = 1. - u**2 / 6.
            dvalue = -u / 3.
        else:
            value = math.sin(u) / u
            dvalue = (math.cos(u) - value) / u
        shape[i] = value
        dpos[i] = -dvalue * scale
        dfwhm[i] = -dvalue * u / fwhm


@numba.njit(cache=True, error_model="numpy")
def _fill_gaussian(xmin, pos, fwhm, shape, dpos, dfwhm):
    """Compute a gaussian of amplitude 1 and its derivatives with respect to its
    position and to its FWHM. The parameters are those of
    :py:func:`_fill_sinc`.
    """
    width = fwhm / GAUSS_COEFF
    for i in range(shape.size):
        u = (xmin + i - pos) / width
        value = math.exp(-u**2 / 2.)
        shape[i] = value
        dpos[i] = value * u / width
        dfwhm[i] = value * u**2 / fwhm


@numba.njit(cache=True, error_model="numpy")
def _fill_sincgauss(xmin, pos, fwhm, sigma, shape, dpos, dfwhm, dsigma):
    """Compute the convolution of a sinc and a gaussian and its
    derivatives (same parameters as _fill_sinc).

    With a = sigma / (sqrt(2) * width) and b = (x - pos) / (sqrt(2) *
    sigma) this is the function given by orb.cgvar.sincgauss1d(a, b),
    but written with the Faddeeva function, which must be evaluated
    only once by sample.

    :param sigma: Width of the gaussian (in channels)
    :param dsigma: Output array: derivative with respect to sigma
    """
    sign_fwhm = math.copysign(1., fwhm)
    sign_sigma = math.copysign(1., sigma)
    fwhm = abs(fwhm)
    sigma = abs(sigma)

    # a pure sinc is used when the broadening is negligible
    if sigma / fwhm < 1e-2 or sigma <= 1e-8:
        _fill_sinc(xmin, pos, fwhm, shape, dpos, dfwhm)
        dfwhm *= sign_fwhm
        dsigma[:] = 0.
        return

    a = sigma * math.pi * SINC_COEFF / (math.sqrt(2.) * fwhm)
    if a**2 > MAX_A2:
        shape[:] = np.nan
        dpos[:] = np.nan
        dfwhm[:] = np.nan
        dsigma[:] = np.nan
        return

    db_dx = 1. / (math.sqrt(2.) * sigma)
    expma2 = math.exp(-a**2)
    erfa = math.erf(a)
    # derivatives coefficient: 2 / sqrt(pi) * exp(-a**2) / erf(a)
    coeff = 2. / math.sqrt(math.pi) * expma2 / erfa

    for i in range(shape.size):
        b = (xmin + i - pos) * db_dx
        sin2ab = math.sin(2. * a * b)
        cos2ab = math.cos(2. * a * b)
        w = faddeeva(complex(b, a))
        value = (math.exp(-b**2)
                 - expma2 * (cos2ab * w.real - sin2ab * w.imag)) / erfa
        dvda = coeff * (cos2ab - value)
        dvdb = coeff * sin2ab - 2. * b * value
        shape[i] = value
        dpos[i] = -dvdb * db_dx
        dfwhm[i] = -dvda * a / fwhm * sign_fwhm
        dsigma[i] = (dvda * a - dvdb * b) / sigma * sign_sigma


@numba.njit(cache=True, error_model="numpy")
def _interp_filter(filter_function, x):
    """Linear interpolation of the filter function.

    :param filter_function: Filter function sampled on each channel.
    :param x: Position in channels.

    :return: a tuple (value, slope), (0, 0) outside of the vector.
    """
    n = filter_function.size
    if not (0 <= x <= n - 1):
        return 0., 0.
    i = min(int(x), n - 2)
    slope = filter_function[i+1] - filter_function[i]
    return filter_function[i] + (x - i) * slope, slope


@numba.njit(cache=True, error_model="numpy")
def _evaluate(p, xmin, xmax, fmodel, kinds, indexes, fixed, wavenumber,
              axis_min, axis_step, cont_indexes, cont_fixed,
              filter_function, filter_index, filter_shift,
              model, jac, models):
    """Compute the model, its derivatives and its components.

    :param p: Array of free parameters

    :param xmin: First computed channel

    :param xmax: Last computed channel (excluded)

    :param fmodel: Line shape (see FMODELS)

    :param kinds: Definition of the parameters of the lines: array of
      shape (line_nb, 4) of FIXED, FREE or COVARYING, columns are given
      by LINE_PARAMS.

    :param indexes: Index in p of the non-fixed parameters (same shape
      as kinds)

    :param fixed: Fixed values (same shape as kinds)

    :param wavenumber: If True, positions and FWHM are in cm-1, and
      velocities and sigma are in km/s. If False everything is in
      channels.

    :param axis_min: First wavenumber of the axis

    :param axis_step: Wavenumber step of the axis

    :param cont_indexes: Index in p of the coefficients of the
      continuum (-1 if fixed), sorted by increasing power of x.

    :param cont_fixed: Fixed coefficients of the continuum.

    :param filter_function: Filter function sampled on each channel
      (size 0 if there is no filter).

    :param filter_index: Index in p of the filter shift (-1 if fixed)

    :param filter_shift: Fixed filter shift

    :param model: Output model, shape (xmax - xmin,)

    :param jac: Output derivatives, shape (xmax - xmin, p.size). Not
      computed if the first dimension is 0.

    :param models: Output components, shape (line_nb + 1, xmax -
      xmin), lines are followed by the continuum. Not computed if the
      second dimension is 0.

    :return: False if a line is out of the range of the filter
      function, True otherwise.
    """
    nx = xmax - xmin
    line_nb = kinds.shape[0]
    dojac = jac.shape[0] > 0
    domodels = models.shape[1] > 0
    dofilter = filter_function.size > 0

    model[:] = 0.
    if dojac:
        jac[:] = 0.
    if filter_index >= 0:
        filter_shift = p[filter_index]

    shape = np.empty(nx)
    # derivatives with respect to pos, fwhm and sigma
    dshape = np.zeros((3, nx))
    val = np.empty(4)
    dval = np.empty(4) # derivative of val wrt the free parameter

    ## lines
    for iline in range(line_nb):
        # full set of parameters from the free parameters
        for ipar in range(4):
            val[ipar] = fixed[iline, ipar]
            dval[ipar] = 0.
            if kinds[iline, ipar] == FREE:
                val[ipar] = p[indexes[iline, ipar]]
                dval[ipar] = 1.
            elif kinds[iline, ipar] == COVARYING:
                ifree = p[indexes[iline, ipar]]
                if ipar == 0:
                    dval[ipar] = val[ipar]
                    val[ipar] *= ifree
                elif ipar == 1 and wavenumber:
                    beta = ifree / LIGHT_VEL_KMS
                    shift = math.sqrt((1. - beta) / (1. + beta))
                    dval[ipar] = -val[ipar] / (
                        LIGHT_VEL_KMS * (1. + beta)**2 * shift)
                    val[ipar] *= shift
                else:
                    dval[ipar] = 1.
                    val[ipar] += ifree
        amp, pos, fwhm, sigma = val

        # conversion to channels
        dsigma_dpos = 0.
        if wavenumber:
            if fmodel == 2:
                coeff = pos / LIGHT_VEL_KMS / axis_step
                dsigma_dpos = sigma / LIGHT_VEL_KMS / axis_step * dval[1]
                sigma *= coeff
                dval[3] *= coeff
                if sigma < 0:
                    sigma *= -1.
                    dval[3] *= -1.
                    dsigma_dpos *= -1.
            pos = (pos - axis_min) / axis_step
            dval[1] /= axis_step
            if pos < 0:
                pos *= -1.
                dval[1] *= -1.
            fwhm /= axis_step
            dval[2] /= axis_step

        if fmodel == 0:
            _fill_sinc(xmin, pos, fwhm, shape, dshape[0], dshape[1])
        elif fmodel == 1:
            _fill_gaussian(xmin, pos, fwhm, shape, dshape[0], dshape[1])
        else:
            _fill_sincgauss(xmin, pos, fwhm, sigma, shape, dshape[0],
                            dshape[1], dshape[2])

        # a line is multiplied by the value of the filter at its center
        transmission, slope = 1., 0.
        if dofilter:
            if not (0 <= pos <= filter_function.size - 1):
                return False
            # the shifted filter is sampled on the channels and
            # interpolated at the position of the line
            ipos = min(int(pos), filter_function.size - 2)
            left, dleft = _interp_filter(
                filter_function, ipos + filter_shift)
            right, dright = _interp_filter(
                filter_function, ipos + 1 + filter_shift)
            slope = right - left
            transmission = left + (pos - ipos) * slope
            if dojac and filter_index >= 0:
                dtrans = dleft + (pos - ipos) * (dright - dleft)
                for i in range(nx):
                    jac[i, filter_index] += amp * dtrans * shape[i]

        for i in range(nx):
            model[i] += amp * transmission * shape[i]
        if domodels:
            for i in range(nx):
                models[iline, i] = amp * transmission * shape[i]

        if dojac:
            ampt = amp * transmission
            if kinds[iline, 0] != FIXED:
                k = indexes[iline, 0]
                for i in range(nx):
                    jac[i, k] += dval[0] * transmission * shape[i]
            if kinds[iline, 1] != FIXED:
                k = indexes[iline, 1]
                for i in range(nx):
                    jac[i, k] += (
                        ampt * (dval[1] * dshape[0, i]
                                + dsigma_dpos * dshape[2, i])
                        + amp * slope * dval[1] * shape[i])
            if kinds[iline, 2] != FIXED:
                k = indexes[iline, 2]
                for i in range(nx):
                    jac[i, k] += ampt * dval[2] * dshape[1, i]
            if fmodel == 2 and kinds[iline, 3] != FIXED:
                k = indexes[iline, 3]
                for i in range(nx):
                    jac[i, k] += ampt * dval[3] * dshape[2, i]

    ## continuum
    order_nb = cont_indexes.size
    for i in range(nx):
        x = float(xmin + i)
        transmission, slope = 1., 0.
        if dofilter:
            transmission, slope = _interp_filter(
                filter_function, x + filter_shift)
        cont = 0.
        xpow = 1.
        for iorder in range(order_nb):
            k = cont_indexes[iorder]
            if k >= 0:
                cont += p[k] * xpow
                if dojac:
                    jac[i, k] += xpow * transmission
            else:
                cont += cont_fixed[iorder] * xpow
            xpow *= x
        model[i] += cont * transmission
        if domodels:
            models[line_nb, i] = cont * transmission
        if dojac and filter_index >= 0:
            jac[i, filter_index] += cont * slope

    return True


class CompiledModel(object):
    """Combination of the lines, continuum and filter models which can be
    evaluated directly from an array of free parameters."""

    def __init__(self, step_nb, fmodel, kinds, indexes, fixed, axis,
                 cont_indexes, cont_fixed, filter_function, filter_index,
                 filter_shift):
        """Use :py:func:`compile_model` to create an instance.

        :param step_nb: Size of the fitted vector

        :param axis: None if the parameters of the lines are in
          channels or a tuple (axis_min, axis_step) if they are in cm-1.

        The other parameters are described in _evaluate().
        """
        self.step_nb = int(step_nb)
        wavenumber = axis is not None
        if not wavenumber:
            axis = (0., 1.)
        self.args = (fmodel, kinds, indexes, fixed, wavenumber,
                     float(axis[0]), float(axis[1]),
                     cont_indexes, cont_fixed,
                     filter_function, filter_index, filter_shift)
        self.line_nb = kinds.shape[0]

    def _run(self, p, xrange, model, jac, models):
        """Evaluate the model and, if asked, its derivatives and components.

        :param p: Array of the free parameters

        :param xrange: Tuple (first channel, last channel) of the evaluated
          part of the vector.

        :param model: Output array for the model

        :param jac: Output array for the derivatives

        :param models: Output array for the components of the model

        .. note:: The output arrays are filled in place. A ValueError is
          raised if a line falls outside of the range of the filter. See
          :py:func:`_evaluate`.
        """
        if not _evaluate(p, xrange[0], xrange[1], *self.args,
                         model, jac, models):
            raise ValueError('at least one line is out of the filter range')

    def get_model(self, p, xrange):
        """Return the model.

        :param p: Array of free parameters

        :param xrange: tuple (xmin, xmax) giving the computed channels
          (xmax is excluded).
        """
        model = np.empty(xrange[1] - xrange[0])
        self._run(p, xrange, model, np.empty((0, 0)), np.empty((0, 0)))
        return model

    def get_jacobian(self, p, xrange):
        """Return the derivatives of the model with respect to the free
        parameters as an array of shape (channels, parameters).

        :param p: Array of free parameters

        :param xrange: tuple (xmin, xmax) giving the computed channels
          (xmax is excluded).
        """
        size = xrange[1] - xrange[0]
        jac = np.empty((size, p.size))
        self._run(p, xrange, np.empty(size), jac, np.empty((0, 0)))
        return jac

    def get_components(self, p):
        """Return the whole model and its components.

        :param p: Array of free parameters

        :return: a tuple (model, lines, continuum), lines is an array of
          shape (line_nb, step_nb)
        """
        model = np.empty(self.step_nb)
        models = np.empty((self.line_nb + 1, self.step_nb))
        self._run(p, (0, self.step_nb), model, np.empty((0, 0)), models)
        return model, models[:-1], models[-1]


def compile_model(models, operations, step_nb, keys_index):
    """Translate the models of a :py:class:`orb.fit.FitVector`.

    :param models: List of the initialized models

    :param operations: List of the operation of each model ('add' or
      'mult')

    :param step_nb: Size of the fitted vector

    :param keys_index: dict giving the index of each free parameter in
      the array of free parameters.

    :return: A :py:class:`CompiledModel` instance or None if the
      models cannot be compiled.
    """
    import orb.fit

    lines, cont, filt = None, None, None
    for imodel, ioperation in zip(models, operations):
        # the exact class is checked because a child class may redefine
        # anything
        itype = type(imodel)
        if itype in (orb.fit.LinesModel, orb.fit.Cm1LinesModel):
            if lines is not None or ioperation != 'add': return None
            lines = imodel
        elif itype is orb.fit.ContinuumModel:
            if cont is not None or ioperation != 'add': return None
            cont = imodel
        elif itype is orb.fit.FilterModel:
            if filt is not None or ioperation != 'mult': return None
            filt = imodel
        else: return None

    if lines is None or cont is None: return None
    fmodel = lines._get_fmodel()
    if fmodel not in FMODELS: return None

    ## lines
    line_nb = lines._get_line_nb()
    kinds = np.zeros((line_nb, len(LINE_PARAMS)), dtype=np.int64)
    indexes = np.full_like(kinds, -1)
    fixed = np.zeros(kinds.shape, dtype=float)
    for iline in range(line_nb):
        for ipar, name in enumerate(LINE_PARAMS):
            if name == 'sigma' and fmodel != 'sincgauss': continue
            key = lines._get_ikey(name, iline)
            definition = lines.p_def[key]
            if definition == 'free':
                kinds[iline, ipar] = FREE
                indexes[iline, ipar] = keys_index[key]
            else:
                if definition != 'fixed':
                    kinds[iline, ipar] = COVARYING
                    indexes[iline, ipar] = keys_index[definition]
                fixed[iline, ipar] = lines.p_fixed[key]
    if type(lines) is orb.fit.Cm1LinesModel:
        axis = (lines.axis_min, lines.axis_step)
    else:
        axis = None

    ## continuum
    cont_indexes = np.full(cont.poly_order + 1, -1, dtype=np.int64)
    cont_fixed = np.zeros(cont.poly_order + 1, dtype=float)
    for iorder in range(cont.poly_order + 1):
        # cont_p0 is the coefficient of the highest power of x (see
        # numpy.polyval)
        key = cont._get_ikey(cont.poly_order - iorder)
        if cont.p_def[key] == 'free':
            cont_indexes[iorder] = keys_index[key]
        elif cont.p_def[key] == 'fixed':
            cont_fixed[iorder] = cont.p_fixed[key]
        else: return None

    ## filter
    filter_function = np.empty(0, dtype=float)
    filter_index = -1
    filter_shift = 0.
    if filt is not None:
        # when it is fixed the shift is not used by FilterModel
        filter_function = filt.filter_function(filt.filter_axis).astype(float)
        filter_index = keys_index.get('filter_shift', -1)
        if np.all(filter_function == 1.) or filter_function.size != step_nb:
            return None

    return CompiledModel(step_nb, FMODELS[fmodel], kinds, indexes, fixed,
                         axis, cont_indexes, cont_fixed, filter_function,
                         filter_index, filter_shift)
