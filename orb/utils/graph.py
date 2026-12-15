#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: image.py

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


import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter, FixedLocator
from matplotlib import gridspec
import matplotlib.cm
import matplotlib.colors

import astropy.wcs
import numpy as np
import orb.utils.io
import orb.utils.stats
import orb.utils.validate

def imshow(data, figsize=(7,7), perc=99, cmap='viridis', wcs=None, alpha=1, ncolors=None,
           vmin=None, vmax=None, autofit=False, fig=None, interpolation=None, **kwargs):
    """Convenient image plotting function

    :param data: 2d array to show. Can be a path to a fits file.

    :param figsize: size of the figure (same as pyplot.figure's figsize keyword)

    :param perc: percentile of the data distribution used to scale
      the colorbar. Can be a tuple (min, max) or a scalar in which
      case the min percentile will be 100-perc.

    :param cmap: colormap

    :param wcs: if a astropy.WCS instance show celestial coordinates,
      Else, pixel coordinates are shown.

    :param alpha: image opacity (if another image is displayed above)

    :param ncolors: if an integer is passed, the colorbar is
      discretized to this number of colors.

    :param vmin: min value used to scale the colorbar. If set the
      perc parameter is not used.

    :param vmax: max value used to scale the colorbar. If set the
      perc parameter is not used.

    :param fig: You can pass an instance of matplotlib.Figure instead
      of creating a new one. Note that figsize will not be used in
      this case.

    :param interpolation: Interpolation method (same as pyplot.figure
      parameter)

    """
    if isinstance(data, str):
        data = orb.utils.io.read_fits(data)
    assert data.ndim == 2, 'array must have 2 dimensions'

    if np.iscomplexobj(data):
        data = data.real
    
    try:
        iter(perc)
    except Exception:
        perc = np.clip(float(perc), 50, 100)
        perc = 100-perc, perc

    else:
        if len(list(perc)) != 2:
            raise Exception('perc should be a tuple of len 2 or a single float')

    if vmin is None: vmin = np.nanpercentile(data, perc[0])
    if vmax is None: vmax = np.nanpercentile(data, perc[1])

    if ncolors is not None:
        cmap = getattr(matplotlib.cm, cmap)
        norm = matplotlib.colors.BoundaryNorm(np.linspace(vmin, vmax, ncolors),
                                              cmap.N, clip=True)
        vmin = None # must be set to None if norm is passed
        vmax = None # must be set to None if norm is passed
    else:
        norm = None

    if fig is None:
        fig = plt.figure(figsize=figsize)
        
    if wcs is not None:
        assert isinstance(wcs, astropy.wcs.WCS), 'wcs must be an astropy.wcs.WCS instance'
        
        ax = fig.add_subplot(111, projection=wcs)
        ax.coords[0].set_major_formatter('d.dd')
        ax.coords[1].set_major_formatter('d.dd')
    plt.imshow(data.T, vmin=vmin, vmax=vmax, cmap=cmap, origin='lower', alpha=alpha,norm=norm,
              interpolation=interpolation, **kwargs)

    if autofit:
        xbounds = np.arange(data.shape[0]) * np.where(np.any(~np.isnan(data), axis=1), 1, np.nan) # x
        ybounds = np.arange(data.shape[1]) * np.where(np.any(~np.isnan(data), axis=0), 1, np.nan) # y
        xmin = np.nanmin(xbounds)
        xmax = np.nanmax(xbounds)+1
        ymin = np.nanmin(ybounds)
        ymax = np.nanmax(ybounds)+1
        plt.xlim(xmin, xmax)
        plt.ylim(ymin, ymax)

def moments(a, plot=True, median=True, **kwargs):
    if median:
        mean = orb.utils.stats.unbiased_mean(a)
    else:
        mean = np.nanmean(a)
    std = orb.utils.stats.unbiased_std(a)
    if plot:
        plt.hist(a, **kwargs)
        plt.axvline(mean, c='red', alpha=1, label='mean: {:.2e}'.format(mean))
        plt.axvline(mean+std, c='red', alpha=0.5, label='std: {:.2e}'.format(std))
        plt.axvline(mean-std, c='red', alpha=0.5)
        plt.legend()
        print(mean, std)
    return mean, std

def scatter(x, y, c=None, vmin=None, vmax=None, perc=95, **kwargs):
    if c is not None:
        if orb.utils.validate.is_iterable(c, raise_exception=False):
            if vmin is None: vmin = np.nanpercentile(c, 100-perc)
            if vmax is None: vmax = np.nanpercentile(c, perc)
    plt.scatter(x, y, c=c, vmin=vmin, vmax=vmax, **kwargs)



def plot_emission_lines(ax, wavelengths,
                       color='crimson',
                       linewidth=1.,
                       text_pad=0.05,
                       dx_min=5.0,
                       step_pad=0.25,
                       angle_base=40,
                       angle_step=15,
                       angle_max=85,
                       fmt="{:.1f} nm",
                       lines_in_wavenumber=False):
    """
    Draw multiple emission lines with automatic label collision handling
    and adaptive label angle.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes containing the spectrum.
    wavelengths : array-like
        Emission line wavelengths.
    color : str
        Color of lines and labels.
    linewidth : float
        Width of vertical lines.
    text_pad : float
        Base vertical offset (fraction of y-range).
    dx_min : float
        Minimum x separation to trigger label stacking.
    step_pad : float
        Extra vertical offset per collision level.
    angle_base : float
        Base rotation angle (degrees).
    angle_step : float
        Angle increment per collision level.
    angle_max : float
        Maximum allowed rotation angle.
    fmt : str
        Format string for wavelength labels.
    """

    wavelengths = np.sort(np.asarray(wavelengths))

    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min

    last_wl = None
    level = 0
    max_level = 0

    for wl in wavelengths:
        # Collision detection
        if last_wl is not None and abs(wl - last_wl) < dx_min:
            level += 1
        else:
            level = 0

        max_level = max(max_level, level)

        # Adaptive angle
        angle = min(angle_max, angle_base + level * angle_step)

        # Vertical emission line
        ax.vlines(
            wl,
            y_min,
            y_max,
            color=color,
            linewidth=linewidth,
            alpha=0.9
        )

        # Label position
        y_text = y_max + (text_pad + level * step_pad) * y_range

        if lines_in_wavenumber:
            wl_text = 1e7/wl
        else:
            wl_text = wl
            
        ax.text(
            wl,
            y_text,
            fmt.format(wl_text),
            rotation=angle,
            ha='left',
            va='bottom',
            fontsize=12,
            color=color
        )

        last_wl = wl

    # Extend y-limits to fit highest label
    ax.set_ylim(
        y_min,
        y_max + (text_pad + (max_level + 1) * step_pad) * y_range
    )



def wavenumber_to_wavelength(sigma_cm):
    """Convert wavenumber (cm^-1) to wavelength (nm), safely."""
    sigma_cm = np.asarray(sigma_cm, dtype=float)
    lambda_nm = np.full_like(sigma_cm, np.inf)
    mask = sigma_cm > 0
    lambda_nm[mask] = 1e7 / sigma_cm[mask]
    return lambda_nm

def wavelength_to_wavenumber(lambda_nm):
    """Convert wavelength (nm) to wavenumber (cm^-1)."""
    lambda_nm = np.asarray(lambda_nm, dtype=float)
    return 1e7 / lambda_nm


def add_wavelength_axis(ax):
    """
    Add a secondary x-axis in wavelength (nm)
    """

    # --- Enforce strictly positive wavenumber domain ---
    sigma_min, sigma_max = ax.get_xlim()
    sigma_min = max(sigma_min, 1e-6)
    ax.set_xlim(sigma_min, sigma_max)

    # --- Create secondary axis ---
    secax = ax.secondary_xaxis(
        'top',
        functions=(wavenumber_to_wavelength,
                   wavelength_to_wavenumber)
    )
    secax.set_xlabel("Wavelength (nm)")

    # --- Define wavelength range (finite) ---
    lambda_max = 1e7 / sigma_min
    lambda_min = 1e7 / sigma_max

    ax_xticks = np.array(ax.get_xticks())
    ticks_lambda = np.full_like(ax_xticks, np.inf)
    ticks_lambda[ax_xticks > 0] = 1e7/(ax_xticks[ax_xticks > 0])

    secax.xaxis.set_major_locator(FixedLocator(ticks_lambda))

    # --- Formatter (∞ only as label) ---
    def formatter(x, pos):
        if x > 1e4:
            return "∞"
        return f"{x:.0f}"

    secax.xaxis.set_major_formatter(FuncFormatter(formatter))

    return secax


def plot_spectrum(
        spec,
        lines=None,
        visible_range=False,
        ylabel='Flux (arb. unit)',
        lines_color='gray',
        zoom_on_lines=False,
        zoom_range=1000,  # cm-1 or nm depending on axis
        fitted_spectrum=None,
        fit_color='crimson',
        fit_lw=1.5,
        fit_alpha=0.7,
        title='Spectrum', **kwargs):

    if isinstance(visible_range, bool):
        visible_range_nm = 300, 800
    elif len(visible_range) == 2:
        visible_range_nm = [1e7/max(visible_range), 1e7/min(visible_range)]
        visible_range = True
    
    # ------------------------------------------------------------
    # Figure & layout
    # ------------------------------------------------------------
    if zoom_on_lines and lines is not None:
        n_lines = len(lines)
        fig = plt.figure(figsize=(20, 2.5 + 1.2 * n_lines))
        gs = gridspec.GridSpec(
            nrows=1,
            ncols=n_lines+1,
            width_ratios=[3.5,] + list([1,]*n_lines),
            wspace=0.25,
            hspace=0.4
        )
        ax_main = fig.add_subplot(gs[0])
    else:
        fig, ax_main = plt.subplots(figsize=(8, 4))

    x = spec.axis.data
    y = np.abs(spec.data)

    # ------------------------------------------------------------
    # Main spectrum
    # ------------------------------------------------------------
    ax_main.plot(x, y, zorder=1000, label='Spectrum', **kwargs)

    if fitted_spectrum is not None:
        ax_main.plot(x, fitted_spectrum.data, c=fit_color, lw=fit_lw, label='Fitted spectrum', zorder=1001, alpha=fit_alpha)
        ax_main.legend()

    if lines is not None:
        plot_emission_lines(
            ax_main,
            lines,
            color=lines_color,
            lines_in_wavenumber=spec.params.wavenumber
        )

    ax_main.set_ylabel(ylabel)
    ax_main.set_title(title)


    if not visible_range:
        ax_main.set_xlim(np.min(spec.axis.data), np.max(spec.axis.data))
    else:
        if spec.params.wavenumber:
            ax_main.set_xlim(1e7/max(visible_range_nm[1], np.min(spec.axis.data)),
                             1e7/min(visible_range_nm[0], np.max(spec.axis.data)))
        else:
            ax_main.set_xlim(max(visible_range_nm[0], np.min(spec.axis.data)),
                             min(visible_range_nm[1], np.max(spec.axis.data)))

    if spec.params.wavenumber:
        ax_main.set_xlabel(r'Wavenumber (cm$^{-1}$)')
        add_wavelength_axis(ax_main)
    else:
        ax_main.set_xlabel("Wavelength (nm)")
        
    # ------------------------------------------------------------
    # Zoom panels
    # ------------------------------------------------------------
    if zoom_on_lines and lines is not None:
        lines_sorted = np.sort(np.asarray(lines))

        for i, line_pos in enumerate(lines_sorted):
            axz = fig.add_subplot(gs[i+1])

            axz.plot(x, y, **kwargs)
            if fitted_spectrum is not None:
                axz.plot(x, fitted_spectrum.data, c=fit_color, lw=1., alpha=fit_alpha)

            # Zoom window
            half = zoom_range / 2
            xmin = line_pos - half
            xmax = line_pos + half
            axz.set_xlim(xmin, xmax)

            # ------------------------------------------------------------------
            # Adaptive y-limits from local maximum
            # ------------------------------------------------------------------
            mask = (x >= xmin) & (x <= xmax)
            if np.any(mask):
                ymax = y[mask].max()
                axz.set_ylim(0, 1.15 * ymax)

            # Highlight line
            axz.axvline(line_pos, color=lines_color, lw=1.)

            # Title
            if spec.params.wavenumber:
                title = f"{1e7/line_pos:.1f} nm"
            else:
                title = f"{line_pos:.1f} nm"

            axz.set_title(title, fontsize=14)

            # Cosmetics
            #axz.tick_params(labelsize=8)
            #axz.grid(alpha=0.2)

            #if i < len(lines_sorted) - 1:
            #    axz.set_xticklabels([])
            #else:
            #axz.set_xlabel(ax_main.get_xlabel())


def plot_interferogram(
        interf,
        ylabel="Intensity (arb. unit)",
        zoom=False,
        zoom_range=(0, 300),
        title='Interferogram',
        figsize=(12,4), **kwargs):
    """Plot an interferogram with optional zoom on a specific step range.
    """

    zpd_index = interf.params.zpd_index
    opd_per_step = interf.params.step
    steps = range(len(interf.data))

    # Conversion step <-> OPD
    def step_to_opd(step):
        return (step - zpd_index) * opd_per_step

    def opd_to_step(opd):
        return opd / opd_per_step + zpd_index

    # --- Layout ---
    if zoom:
        fig, (ax, ax_zoom) = plt.subplots(
            1, 2, figsize=figsize, sharey=True,
            gridspec_kw={"width_ratios": [2, 1]}
        )
    else:
        fig, ax = plt.subplots(figsize=figsize)

    # --- Plot principal ---
    ax.plot(steps, interf.data, **kwargs)
    ax.set_xlabel("Step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    secax = ax.secondary_xaxis(
        "top",
        functions=(step_to_opd, opd_to_step)
    )
    secax.set_xlabel("OPD (nm)")

    # --- Plot zoom ---
    if zoom:
        i0, i1 = zoom_range

        ax_zoom.plot(
            range(i0, i1),
            interf.data[i0:i1],
            marker='s',
            ms=3,
            **kwargs,
        )

        ax_zoom.set_xlim(i0, i1)
        ax_zoom.set_xlabel("Step")
        ax_zoom.set_title("Zoom")

        secax_zoom = ax_zoom.secondary_xaxis(
            "top",
            functions=(step_to_opd, opd_to_step)
        )
        secax_zoom.set_xlabel("OPD (nm)")


