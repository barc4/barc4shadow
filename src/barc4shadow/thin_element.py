# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""
Thin phase/transmission helpers for Shadow4 beams.
"""

from __future__ import annotations

from numpy.typing import ArrayLike
from shadow4.beam.s4_beam import S4Beam
import numpy


def apply_thin_transmission_element(
    beam: S4Beam,
    thickness: dict,
    k: ArrayLike,
    delta: ArrayLike,
    beta: ArrayLike,
    *,
    flag_lost_value: float = -1.0,
    apply_to_lost: bool = True,
    duplicate: bool = True,
) -> S4Beam:
    """
    Apply a thin refractive/transmitting phase element to a Shadow4 beam.

    Parameters
    ----------
    beam : shadow4.beam.s4_beam.S4Beam
        Input Shadow4 beam. Columns 1, 2, and 3 (X, Y, Z) are not changed.
    thickness : dict
        Dictionary with keys ``"profile"``, ``"x_axis"`` and ``"y_axis"``.
        ``profile`` is a 2D array ``profile[y, x]`` containing the projected
        thickness in meters. ``x_axis`` samples Shadow4 X (column 1) and
        ``y_axis`` samples Shadow4 Z (column 3); the name ``y_axis`` is kept
        for compatibility with map dictionaries.
    k : scalar or array_like
        Vacuum wavenumber, ``2*pi/wavelength``, in m^-1. If array-like, it
        must have one value per ray.
    delta, beta : scalar or array_like
        Refractive index decrement and absorption index per ray, with
        ``n = 1 - delta + 1j * beta``. If array-like, they must have one value
        per ray.
    flag_lost_value : float, optional
        Negative Shadow4 flag assigned to rays newly lost by this element.
    apply_to_lost : bool, optional
        If True, apply kicks, OPD, phase and attenuation to all stored rays
        with valid thickness support, including rays already marked lost
        with a negative Shadow4 flag. Their existing negative flags are
        preserved. If False, already-lost rays are left unchanged.
    duplicate : bool, optional
        If True, operate on a duplicate of ``beam``. If False, modify ``beam``
        in place.

    Returns
    -------
    shadow4.beam.s4_beam.S4Beam
        Beam with columns 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17 and 18
        updated as needed. Columns 1, 2 and 3 are left untouched.

    Notes
    -----
    The complex field factor is

    ``exp(-k * beta * t) * exp(-1j * k * delta * t)``.

    Therefore the relative OPD added to column 13 is ``-delta * t`` and the
    phase added to columns 14 and 15 is ``-k * delta * t``.

    The angular kick is the thin-phase gradient:

    ``dVx = -delta * dt/dx`` and ``dVz = -delta * dt/dz``.

    Shadow4 lost-ray flags are used throughout: column 10 > 0 means alive,
    column 10 < 0 means lost. This function does not use the barc4beams
    ``0 = alive, 1 = lost`` convention. Rays that are already lost are still
    propagated through the thin-element calculation when they land on valid
    thickness support if ``apply_to_lost`` is True; their negative flag is
    preserved.
    """
    if flag_lost_value >= 0.0:
        raise ValueError("flag_lost_value must be negative for Shadow4 beams.")

    profile, x_axis, y_axis = _validate_thickness_map(thickness)

    out = beam.duplicate() if duplicate else beam
    rays = out.rays
    n_rays = rays.shape[0]

    k_ray = _as_ray_array("k", k, n_rays)
    delta_ray = _as_ray_array("delta", delta, n_rays)
    beta_ray = _as_ray_array("beta", beta, n_rays)

    valid_support = numpy.isfinite(profile) & (profile >= 0.0)
    if not numpy.any(valid_support):
        raise ValueError("No valid thickness support remains after masking.")

    thickness_map = numpy.where(valid_support, profile, numpy.nan)
    dt_dy, dt_dx = numpy.gradient(thickness_map, y_axis, x_axis)

    x_ray = rays[:, 0]
    z_ray = rays[:, 2]

    thickness_ray = _interp2d_regular(x_axis, y_axis, thickness_map, x_ray, z_ray)
    dt_dx_ray = _interp2d_regular(x_axis, y_axis, dt_dx, x_ray, z_ray)
    dt_dz_ray = _interp2d_regular(x_axis, y_axis, dt_dy, x_ray, z_ray)

    inside = (
        (x_ray >= min(x_axis[0], x_axis[-1]))
        & (x_ray <= max(x_axis[0], x_axis[-1]))
        & (z_ray >= min(y_axis[0], y_axis[-1]))
        & (z_ray <= max(y_axis[0], y_axis[-1]))
    )

    phase = -k_ray * delta_ray * thickness_ray
    opd = -delta_ray * thickness_ray
    amplitude = numpy.exp(-k_ray * beta_ray * thickness_ray)

    kick_x = -delta_ray * dt_dx_ray
    kick_z = -delta_ray * dt_dz_ray

    vx = rays[:, 3].copy()
    vy = rays[:, 4].copy()
    vz = rays[:, 5].copy()

    vx_new = vx + kick_x
    vz_new = vz + kick_z
    vy2_new = 1.0 - vx_new * vx_new - vz_new * vz_new

    valid_through_element = (
        inside
        & numpy.isfinite(thickness_ray)
        & numpy.isfinite(dt_dx_ray)
        & numpy.isfinite(dt_dz_ray)
        & numpy.isfinite(k_ray)
        & (k_ray > 0.0)
        & numpy.isfinite(delta_ray)
        & numpy.isfinite(beta_ray)
        & (beta_ray >= 0.0)
        & numpy.isfinite(phase)
        & numpy.isfinite(opd)
        & numpy.isfinite(amplitude)
        & (amplitude > 0.0)
        & numpy.isfinite(vx_new)
        & numpy.isfinite(vz_new)
        & (vy2_new >= 0.0)
    )

    alive_in = rays[:, 9] > 0.0
    rays_to_apply = numpy.ones(n_rays, dtype=bool) if apply_to_lost else alive_in
    valid = rays_to_apply & valid_through_element
    newly_lost = alive_in & ~valid_through_element
    invalid = rays_to_apply & ~valid_through_element

    sign_vy = numpy.where(vy >= 0.0, 1.0, -1.0)
    vy_new = sign_vy * numpy.sqrt(numpy.maximum(vy2_new, 0.0))

    rays[valid, 3] = vx_new[valid]
    rays[valid, 4] = vy_new[valid]
    rays[valid, 5] = vz_new[valid]

    rays[valid, 12] += opd[valid]
    rays[valid, 13] += phase[valid]
    rays[valid, 14] += phase[valid]

    for column_index in (6, 7, 8, 15, 16, 17):
        rays[valid, column_index] *= amplitude[valid]
        rays[invalid, column_index] = 0.0

    rays[newly_lost, 9] = flag_lost_value

    return out


def _validate_thickness_map(thickness: dict):
    """
    Validate and unpack a regular thin-element thickness map.

    Parameters
    ----------
    thickness : dict
        Dictionary with keys ``"profile"``, ``"x_axis"`` and ``"y_axis"``.
        ``profile`` must be a 2D array with shape ``(ny, nx)`` in metres.
        The axes must be finite, one-dimensional and strictly monotonic.

    Returns
    -------
    profile, x_axis, y_axis
        NumPy arrays containing the validated thickness profile and axes.

    Raises
    ------
    KeyError
        If one of the required keys is missing.
    ValueError
        If the profile shape, axis dimensions, monotonicity or finite-value
        requirements are not satisfied.
    """
    for key in ("profile", "x_axis", "y_axis"):
        if key not in thickness:
            raise KeyError(f"thickness missing key: {key!r}")

    profile = numpy.asarray(thickness["profile"], dtype=float)
    x_axis = numpy.asarray(thickness["x_axis"], dtype=float)
    y_axis = numpy.asarray(thickness["y_axis"], dtype=float)

    if profile.ndim != 2:
        raise ValueError("thickness['profile'] must be 2D with shape (ny, nx).")
    if x_axis.ndim != 1 or y_axis.ndim != 1:
        raise ValueError("thickness['x_axis'] and thickness['y_axis'] must be 1D arrays.")
    if x_axis.size != profile.shape[1] or y_axis.size != profile.shape[0]:
        raise ValueError("Axis lengths must match thickness profile shape (ny, nx).")
    if x_axis.size < 2 or y_axis.size < 2:
        raise ValueError("thickness axes must contain at least two points.")
    if numpy.any(~numpy.isfinite(x_axis)) or numpy.any(~numpy.isfinite(y_axis)):
        raise ValueError("thickness axes must contain finite values.")
    if not (numpy.all(numpy.diff(x_axis) > 0.0) or numpy.all(numpy.diff(x_axis) < 0.0)):
        raise ValueError("thickness['x_axis'] must be strictly monotonic.")
    if not (numpy.all(numpy.diff(y_axis) > 0.0) or numpy.all(numpy.diff(y_axis) < 0.0)):
        raise ValueError("thickness['y_axis'] must be strictly monotonic.")
    if numpy.any(profile[numpy.isfinite(profile)] < 0.0):
        raise ValueError("thickness['profile'] must be non-negative where finite.")

    return profile, x_axis, y_axis


def _as_ray_array(name: str, values, n_rays: int):
    """
    Convert a scalar or per-ray value sequence to a ray-aligned array.

    Parameters
    ----------
    name : str
        Name used in validation error messages.
    values : scalar or array_like
        Scalar value broadcast to all rays, or one-dimensional array with one
        value per ray.
    n_rays : int
        Number of rays expected in the output array.

    Returns
    -------
    numpy.ndarray
        One-dimensional float array with length ``n_rays``.

    Raises
    ------
    ValueError
        If ``values`` is not scalar or one-dimensional, or if its length does
        not match ``n_rays``.
    """
    arr = numpy.asarray(values, dtype=float)
    if arr.ndim == 0:
        return numpy.full(n_rays, float(arr), dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name!r} must be scalar or a 1D array.")
    if arr.size != n_rays:
        raise ValueError(f"{name!r} must have length equal to the number of rays ({n_rays}).")
    return arr


def _interp2d_regular(x_axis, y_axis, values, xs, ys):
    """
    Bilinearly interpolate values on a regular rectilinear grid.

    Parameters
    ----------
    x_axis, y_axis : array_like
        One-dimensional grid axes. Either increasing or decreasing order is
        accepted.
    values : array_like
        2D array with shape ``(len(y_axis), len(x_axis))``.
    xs, ys : array_like
        Query coordinates in the same units as ``x_axis`` and ``y_axis``.

    Returns
    -------
    numpy.ndarray
        Interpolated values at ``(xs, ys)``. Points outside the grid, or cells
        touching non-finite corner values, are returned as ``nan``.

    Raises
    ------
    ValueError
        If ``values`` does not have shape ``(len(y_axis), len(x_axis))``.
    """
    x_axis = numpy.asarray(x_axis, dtype=float)
    y_axis = numpy.asarray(y_axis, dtype=float)
    values = numpy.asarray(values, dtype=float)
    xs = numpy.asarray(xs, dtype=float)
    ys = numpy.asarray(ys, dtype=float)

    if values.shape != (y_axis.size, x_axis.size):
        raise ValueError("values shape must be (len(y_axis), len(x_axis)).")

    if x_axis[0] > x_axis[-1]:
        x_axis = x_axis[::-1]
        values = values[:, ::-1]
    if y_axis[0] > y_axis[-1]:
        y_axis = y_axis[::-1]
        values = values[::-1, :]

    ix1 = numpy.searchsorted(x_axis, xs, side="right")
    iy1 = numpy.searchsorted(y_axis, ys, side="right")

    ix1 = numpy.clip(ix1, 1, x_axis.size - 1)
    iy1 = numpy.clip(iy1, 1, y_axis.size - 1)

    ix0 = ix1 - 1
    iy0 = iy1 - 1

    x0 = x_axis[ix0]
    x1 = x_axis[ix1]
    y0 = y_axis[iy0]
    y1 = y_axis[iy1]

    tx = (xs - x0) / (x1 - x0)
    ty = (ys - y0) / (y1 - y0)

    v00 = values[iy0, ix0]
    v10 = values[iy0, ix1]
    v01 = values[iy1, ix0]
    v11 = values[iy1, ix1]

    out = (
        (1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11
    )

    bad = (
        (xs < x_axis[0])
        | (xs > x_axis[-1])
        | (ys < y_axis[0])
        | (ys > y_axis[-1])
        | ~numpy.isfinite(v00)
        | ~numpy.isfinite(v10)
        | ~numpy.isfinite(v01)
        | ~numpy.isfinite(v11)
    )
    out[bad] = numpy.nan
    return out
