"""FFT-based spectral derivative operators.

Provides ``SpectralDerivatives`` with the same public API as
``FiniteDifferenceOperators`` in ``derivatives.py`` (``gradient``,
``laplacian``, ``divergence``, ``curl``, ``partial``), but using
spectral differentiation on uniform periodic grids.

For periodic, well-resolved fields, spectral derivatives are
exponentially accurate in the number of grid points — the typical
quoted error of order ``ε ≲ 1e-10`` at moderate resolution is achieved
for smooth fields, whereas 2nd-order central FD plateaus at error
``O(dx²)`` (~1e-2 at N=64 for a single sinusoid).

Implementation notes
--------------------
* Each spatial axis gets its own physical wavenumber vector
  ``k_axis = 2π · fftfreq(N_axis, d=1/N_axis) / L_axis``.
* For derivatives along axis ``a`` we reshape ``k_axis`` to broadcast
  against the field's leading spatial axes.
* Multidimensional FFT is taken over the spatial axes only — trailing
  axes (time, channels) are preserved by ``np.fft.fftn(..., axes=...)``.
* For a real input the result of a Hermitian-symmetric spectrum is
  taken via ``.real`` (we don't use ``rfft`` because it complicates
  axis-by-axis derivative composition; the cost is acceptable here).

The interface deliberately mirrors ``FiniteDifferenceOperators`` so a
single drop-in replacement is possible inside any SINDy driver — see
``scripts/run_burgers.py`` and the NS / spectral-vs-FD experiment for
examples.

This module does NOT modify ``videopde/utils/derivatives.py``.  It is
fully additive.
"""

from __future__ import annotations

import numpy as np


class SpectralDerivatives:
    """FFT spectral derivative operators on uniform periodic grids.

    Args:
        *spacings: Grid spacings ``(dx,)`` for 1D, ``(dx, dy)`` for 2D,
            ``(dx, dy, dz)`` for 3D.  The grid is assumed to start at 0
            and end just before ``N_axis · dx_axis`` (periodic).
    """

    def __init__(self, *spacings: float) -> None:
        if len(spacings) == 0:
            raise ValueError("At least one grid spacing is required.")
        self.spacings = tuple(float(s) for s in spacings)
        self.ndim = len(spacings)
        # Wavenumber caches keyed by (axis, N_axis)
        self._k_cache: dict[tuple[int, int], np.ndarray] = {}

    # ------------------------------------------------------------------
    # Wavenumber helpers
    # ------------------------------------------------------------------

    def _wavenumbers_1d(self, N: int, dx: float) -> np.ndarray:
        """Physical wavenumbers k = 2π · fftfreq(N, 1/N) / L  with L = N·dx."""
        k_int = np.fft.fftfreq(N, d=1.0 / N)
        L = N * dx
        return 2.0 * np.pi * k_int / L

    def _k_axis(self, axis: int, field: np.ndarray) -> np.ndarray:
        """1D wavenumber array along ``axis``, broadcast-shaped to field.ndim."""
        N = field.shape[axis]
        dx = self.spacings[axis]
        key = (axis, N)
        cached = self._k_cache.get(key)
        if cached is None or cached.size != N:
            cached = self._wavenumbers_1d(N, dx)
            self._k_cache[key] = cached
        # Reshape to broadcast: shape = [1]*field.ndim except [N] at `axis`.
        shape = [1] * field.ndim
        shape[axis] = N
        return cached.reshape(shape)

    # ------------------------------------------------------------------
    # Core derivative
    # ------------------------------------------------------------------

    def partial(self, field: np.ndarray, axis: int, order: int = 1) -> np.ndarray:
        """Spectral derivative of ``field`` along ``axis``.

        Implements
            ∂_x f  =  IFFT( i·k · FFT(f) )
            ∂²_x f =  IFFT( -k² · FFT(f) )
        with the FFT taken along ``axis`` only.

        Args:
            field: ``(*spatial, ...)`` array.  Leading spatial axes must
                line up with ``self.ndim``.  Trailing dimensions (time,
                batch, etc.) are preserved.
            axis: Spatial axis index (0-indexed, must be < self.ndim).
            order: Derivative order, 1 or 2.

        Returns:
            Array of the same shape as ``field``.
        """
        if axis < 0 or axis >= self.ndim:
            raise ValueError(f"axis {axis} out of range for {self.ndim}D operator.")
        if order not in (1, 2):
            raise ValueError(f"Only order 1 and 2 are supported, got {order}.")

        f_hat = np.fft.fft(field, axis=axis)
        k = self._k_axis(axis, field)
        if order == 1:
            mult = 1j * k
        else:
            mult = -(k**2)
        return np.fft.ifft(mult * f_hat, axis=axis).real

    def gradient(self, field: np.ndarray, axis: int) -> np.ndarray:
        """First spatial derivative ∂f/∂x_axis (alias for ``partial(..., 1)``)."""
        return self.partial(field, axis, order=1)

    def laplacian(self, field: np.ndarray) -> np.ndarray:
        """∇²f = Σ_i ∂²f/∂x_i² computed in Fourier space in one pass.

        For 2D and 3D this is more efficient than summing individual
        second derivatives because the FFTs are shared.
        """
        if self.ndim == 1:
            return self.partial(field, 0, order=2)

        f_hat = np.fft.fftn(field, axes=tuple(range(self.ndim)))
        mult = np.zeros_like(f_hat, dtype=np.float64)
        for i in range(self.ndim):
            k = self._k_axis(i, field)
            mult = mult + (k**2)
        out = np.fft.ifftn(-mult * f_hat, axes=tuple(range(self.ndim))).real
        return out

    # ------------------------------------------------------------------
    # Vector operators (match FiniteDifferenceOperators interface)
    # ------------------------------------------------------------------

    def divergence(self, *components: np.ndarray) -> np.ndarray:
        """∇·u = ∂u₁/∂x₁ + ∂u₂/∂x₂ [+ ∂u₃/∂x₃]."""
        if len(components) != self.ndim:
            raise ValueError(
                f"Expected {self.ndim} velocity components, got {len(components)}."
            )
        result = np.zeros_like(components[0])
        for i, comp in enumerate(components):
            result = result + self.gradient(comp, i)
        return result

    def curl(self, *components: np.ndarray):
        """Curl.  Scalar in 2D, vector tuple in 3D — matches FD interface."""
        if self.ndim == 2:
            if len(components) != 2:
                raise ValueError("2D curl requires exactly 2 components (u, v).")
            u, v = components
            return self.gradient(v, 0) - self.gradient(u, 1)
        if self.ndim == 3:
            if len(components) != 3:
                raise ValueError("3D curl requires exactly 3 components (u, v, w).")
            u, v, w = components
            omega_x = self.gradient(w, 1) - self.gradient(v, 2)
            omega_y = self.gradient(u, 2) - self.gradient(w, 0)
            omega_z = self.gradient(v, 0) - self.gradient(u, 1)
            return (omega_x, omega_y, omega_z)
        raise ValueError(f"Curl is only defined for 2D and 3D, got {self.ndim}D.")
