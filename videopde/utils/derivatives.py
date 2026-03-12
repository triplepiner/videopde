"""Finite-difference derivative operators for gridded fields.

Provides two parallel implementations with identical interfaces:
    FiniteDifferenceOperators  — numpy, for offline analysis and SINDy.
    TorchFiniteDifferenceOperators — torch, for differentiable losses (denoiser).

Both use 2nd-order central differences with periodic boundary conditions
(np.roll / torch.roll). The ``axis`` parameter always refers to spatial
axes, not time or batch dimensions. Fields are assumed to have spatial
dimensions first: (*spatial, ...) where trailing dims are time, batch,
channels, etc.

Supported operations:
    gradient(field, axis)         — ∂f/∂x_axis
    laplacian(field)              — ∇²f
    divergence(*components)       — ∇·u
    curl(*components)             — ω (scalar in 2D, vector in 3D)
    partial(field, axis, order)   — general derivative, order 1 or 2
"""

from __future__ import annotations

import numpy as np
import torch


# ======================================================================
# Numpy implementation
# ======================================================================


class FiniteDifferenceOperators:
    """Finite-difference operators on regular grids using numpy.

    Constructor auto-detects spatial dimensionality from the number of
    grid spacings provided.

    Args:
        *spacings: Grid spacings (dx,) for 1D, (dx, dy) for 2D,
            (dx, dy, dz) for 3D.
    """

    def __init__(self, *spacings: float) -> None:
        if len(spacings) == 0:
            raise ValueError("At least one grid spacing is required.")
        self.spacings = spacings
        self.ndim = len(spacings)

    def partial(self, field: np.ndarray, axis: int, order: int = 1) -> np.ndarray:
        """Compute spatial derivative of given order along one axis.

        Uses 2nd-order accurate central differences with periodic BCs.

        Args:
            field: (*spatial, ...) array. Spatial dims come first.
            axis: Spatial axis (0-indexed, must be < self.ndim).
            order: Derivative order, 1 or 2.

        Returns:
            Same shape as field.
        """
        if axis < 0 or axis >= self.ndim:
            raise ValueError(f"axis {axis} out of range for {self.ndim}D operator.")

        dx = self.spacings[axis]

        if order == 1:
            return (
                np.roll(field, -1, axis=axis) - np.roll(field, 1, axis=axis)
            ) / (2.0 * dx)
        elif order == 2:
            return (
                np.roll(field, -1, axis=axis)
                - 2.0 * field
                + np.roll(field, 1, axis=axis)
            ) / (dx * dx)
        else:
            raise ValueError(f"Only order 1 and 2 are supported, got {order}.")

    def gradient(self, field: np.ndarray, axis: int) -> np.ndarray:
        """First spatial derivative ∂f/∂x_axis.

        Alias for ``partial(field, axis, order=1)``.
        """
        return self.partial(field, axis, order=1)

    def laplacian(self, field: np.ndarray) -> np.ndarray:
        """Laplacian ∇²f = Σ_i ∂²f/∂x_i².

        Sums second derivatives along all spatial axes.

        Args:
            field: (*spatial, ...) array.

        Returns:
            Same shape as field.
        """
        result = np.zeros_like(field)
        for i in range(self.ndim):
            result += self.partial(field, i, order=2)
        return result

    def divergence(self, *components: np.ndarray) -> np.ndarray:
        """Divergence ∇·u = ∂u₁/∂x₁ + ∂u₂/∂x₂ [+ ∂u₃/∂x₃].

        Args:
            *components: One (*spatial, ...) array per spatial dimension,
                representing the velocity component along that axis.

        Returns:
            (*spatial, ...) divergence field.
        """
        if len(components) != self.ndim:
            raise ValueError(
                f"Expected {self.ndim} components, got {len(components)}."
            )
        result = np.zeros_like(components[0])
        for i, comp in enumerate(components):
            result += self.gradient(comp, i)
        return result

    def curl(self, *components: np.ndarray) -> np.ndarray | tuple[np.ndarray, ...]:
        """Curl (vorticity).

        In 2D: scalar ω = ∂v/∂x - ∂u/∂y.
        In 3D: vector (∂w/∂y - ∂v/∂z, ∂u/∂z - ∂w/∂x, ∂v/∂x - ∂u/∂y).

        Args:
            *components: Velocity components (u, v) for 2D or (u, v, w) for 3D.

        Returns:
            2D: scalar vorticity array (*spatial, ...).
            3D: tuple of 3 arrays (omega_x, omega_y, omega_z).
        """
        if self.ndim == 2:
            if len(components) != 2:
                raise ValueError("2D curl requires exactly 2 components (u, v).")
            u, v = components
            # ω = ∂v/∂x - ∂u/∂y
            return self.gradient(v, 0) - self.gradient(u, 1)

        elif self.ndim == 3:
            if len(components) != 3:
                raise ValueError("3D curl requires exactly 3 components (u, v, w).")
            u, v, w = components
            omega_x = self.gradient(w, 1) - self.gradient(v, 2)  # ∂w/∂y - ∂v/∂z
            omega_y = self.gradient(u, 2) - self.gradient(w, 0)  # ∂u/∂z - ∂w/∂x
            omega_z = self.gradient(v, 0) - self.gradient(u, 1)  # ∂v/∂x - ∂u/∂y
            return (omega_x, omega_y, omega_z)

        else:
            raise ValueError(f"Curl is only defined for 2D and 3D, got {self.ndim}D.")


# ======================================================================
# Torch implementation (differentiable, for denoiser losses)
# ======================================================================


class TorchFiniteDifferenceOperators:
    """Finite-difference operators on regular grids using torch.

    Identical interface to FiniteDifferenceOperators but uses torch.roll,
    making all operations differentiable for use in loss functions.

    Args:
        *spacings: Grid spacings (dx, dy) or (dx, dy, dz).
    """

    def __init__(self, *spacings: float) -> None:
        if len(spacings) == 0:
            raise ValueError("At least one grid spacing is required.")
        self.spacings = spacings
        self.ndim = len(spacings)

    def partial(
        self, field: torch.Tensor, axis: int, order: int = 1
    ) -> torch.Tensor:
        """Spatial derivative along one axis (periodic BCs, central differences).

        Args:
            field: (*spatial, ...) tensor.
            axis: Spatial axis index (< self.ndim).
            order: 1 or 2.

        Returns:
            Same shape as field.
        """
        if axis < 0 or axis >= self.ndim:
            raise ValueError(f"axis {axis} out of range for {self.ndim}D operator.")

        dx = self.spacings[axis]

        if order == 1:
            return (
                torch.roll(field, -1, dims=axis) - torch.roll(field, 1, dims=axis)
            ) / (2.0 * dx)
        elif order == 2:
            return (
                torch.roll(field, -1, dims=axis)
                - 2.0 * field
                + torch.roll(field, 1, dims=axis)
            ) / (dx * dx)
        else:
            raise ValueError(f"Only order 1 and 2 are supported, got {order}.")

    def gradient(self, field: torch.Tensor, axis: int) -> torch.Tensor:
        """First spatial derivative ∂f/∂x_axis."""
        return self.partial(field, axis, order=1)

    def laplacian(self, field: torch.Tensor) -> torch.Tensor:
        """Laplacian ∇²f = Σ_i ∂²f/∂x_i²."""
        result = torch.zeros_like(field)
        for i in range(self.ndim):
            result = result + self.partial(field, i, order=2)
        return result

    def divergence(self, *components: torch.Tensor) -> torch.Tensor:
        """Divergence ∇·u = ∂u₁/∂x₁ + ∂u₂/∂x₂ [+ ∂u₃/∂x₃]."""
        if len(components) != self.ndim:
            raise ValueError(
                f"Expected {self.ndim} components, got {len(components)}."
            )
        result = torch.zeros_like(components[0])
        for i, comp in enumerate(components):
            result = result + self.gradient(comp, i)
        return result

    def curl(
        self, *components: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Curl (vorticity). 2D → scalar, 3D → tuple of 3 tensors."""
        if self.ndim == 2:
            if len(components) != 2:
                raise ValueError("2D curl requires exactly 2 components (u, v).")
            u, v = components
            return self.gradient(v, 0) - self.gradient(u, 1)

        elif self.ndim == 3:
            if len(components) != 3:
                raise ValueError("3D curl requires exactly 3 components (u, v, w).")
            u, v, w = components
            omega_x = self.gradient(w, 1) - self.gradient(v, 2)
            omega_y = self.gradient(u, 2) - self.gradient(w, 0)
            omega_z = self.gradient(v, 0) - self.gradient(u, 1)
            return (omega_x, omega_y, omega_z)

        else:
            raise ValueError(f"Curl is only defined for 2D and 3D, got {self.ndim}D.")
