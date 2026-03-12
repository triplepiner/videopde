"""Plotting utilities for VideoPDE.

Provides standardized visualization functions for velocity fields,
PDE coefficients, error maps, and energy spectra. All plots use
matplotlib with a consistent style.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import matplotlib.figure


def plot_velocity_field(
    u: np.ndarray,
    v: np.ndarray,
    domain_size: tuple[float, float] = (1.0, 1.0),
    title: str = "Velocity Field",
    quiver_skip: int = 4,
    save_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Plot a 2D velocity field as quiver + magnitude colormap.

    Args:
        u: (Ny, Nx) x-velocity component.
        v: (Ny, Nx) y-velocity component.
        domain_size: Physical domain extent (Ly, Lx).
        title: Plot title.
        quiver_skip: Subsample factor for quiver arrows.
        save_path: Optional path to save the figure.

    Returns:
        Matplotlib Figure object.
    """
    # TODO: Implement velocity field visualization:
    #   1. Create figure with colorbar showing velocity magnitude
    #   2. Overlay quiver plot (subsampled by quiver_skip)
    #   3. Set axis labels, title, aspect ratio
    #   4. Optionally save to save_path
    raise NotImplementedError


def plot_vorticity(
    vorticity: np.ndarray,
    domain_size: tuple[float, float] = (1.0, 1.0),
    title: str = "Vorticity",
    cmap: str = "RdBu_r",
    save_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Plot a 2D vorticity field.

    Args:
        vorticity: (Ny, Nx) vorticity field.
        domain_size: Physical domain extent.
        title: Plot title.
        cmap: Colormap name.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure object.
    """
    # TODO: pcolormesh plot with symmetric colorbar limits
    raise NotImplementedError


def plot_error_map(
    error: np.ndarray,
    domain_size: tuple[float, float] = (1.0, 1.0),
    title: str = "Pointwise Error",
    save_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Plot a spatial error map.

    Args:
        error: (Ny, Nx) pointwise error field.
        domain_size: Physical domain extent.
        title: Plot title.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure object.
    """
    # TODO: pcolormesh with sequential colormap and colorbar
    raise NotImplementedError


def plot_energy_spectrum(
    wavenumbers: np.ndarray,
    spectrum: np.ndarray,
    reference_spectrum: np.ndarray | None = None,
    title: str = "Energy Spectrum",
    save_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Plot kinetic energy spectrum E(k) on log-log axes.

    Args:
        wavenumbers: (K,) wavenumber array.
        spectrum: (K,) energy spectrum.
        reference_spectrum: Optional reference spectrum for comparison.
        title: Plot title.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure object.
    """
    # TODO: Log-log plot with optional -5/3 reference slope
    raise NotImplementedError


def plot_coefficient_comparison(
    discovered_coeffs: np.ndarray,
    true_coeffs: np.ndarray,
    term_names: list[str],
    title: str = "PDE Coefficients",
    save_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Bar chart comparing discovered vs true PDE coefficients.

    Args:
        discovered_coeffs: (L,) discovered coefficient values.
        true_coeffs: (L,) ground-truth coefficient values.
        term_names: List of L term names for x-axis labels.
        title: Plot title.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure object.
    """
    # TODO: Grouped bar chart with discovered vs. true side-by-side
    raise NotImplementedError


def plot_loss_curves(
    losses: dict[str, list[float]],
    title: str = "Training Loss",
    save_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Plot training loss curves.

    Args:
        losses: Dict mapping loss names to lists of values per epoch/iteration.
        title: Plot title.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure object.
    """
    # TODO: Multi-line plot with legend, log-scale y-axis
    raise NotImplementedError
