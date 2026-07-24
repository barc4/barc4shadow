# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Shadow4 thin phase/transmission optical element and numerical helpers."""

from __future__ import annotations

import os

from numpy.typing import ArrayLike
from syned.beamline.element_coordinates import ElementCoordinates
from syned.beamline.optical_elements.absorbers.absorber import Absorber
from syned.beamline.shape import Ellipse, NumericalMesh, Rectangle

from dabax.dabax_xraylib import DabaxXraylib

from shadow4.beam.s4_beam import S4Beam
from shadow4.beamline.s4_beamline_element import S4BeamlineElement
from shadow4.beamline.s4_beamline_element_movements import S4BeamlineElementMovements
from shadow4.beamline.s4_optical_element_decorators import S4OpticalElementDecorator
from shadow4.physical_models.prerefl.prerefl import PreRefl
import numpy


class S4ThinTransmission(Absorber, S4OpticalElementDecorator):
    """
    Shadow4 thin refractive/transmission element.

    The public mesh API follows the Shadow4 numerical mesh elements:
    ``thickness_mesh`` contains a 2D projected thickness map in metres. The
    element is thin and normal-incidence only; it applies attenuation,
    OPD/phase and phase-gradient angular kicks.
    """

    def __init__(
        self,
        name="Undefined",
        boundary_shape=None,
        thickness_mesh=None,
        material="",
        density=1.0,
        ri_calculation_mode=0,
        prerefl_file=None,
        refraction_index=1.0,
        attenuation_coefficient=0.0,
        dabax=None,
        apply_to_lost=True,
        shift_thickness_to_zero=False,
        thickness_scaling=1.0,
        coordinate_scaling=1.0,
        invert_surface=False,
    ):
        Absorber.__init__(self, name=name, boundary_shape=boundary_shape)

        if thickness_mesh is not None and not isinstance(thickness_mesh, NumericalMesh):
            raise TypeError("thickness_mesh must be a syned NumericalMesh or None.")
        if not numpy.isfinite(thickness_scaling):
            raise ValueError("thickness_scaling must be finite.")
        if not numpy.isfinite(coordinate_scaling) or coordinate_scaling <= 0.0:
            raise ValueError("coordinate_scaling must be finite and strictly positive.")

        self._thickness_mesh = thickness_mesh
        self._material = material
        self._density = density
        self._ri_calculation_mode = ri_calculation_mode
        self._prerefl_file = prerefl_file
        self._refraction_index = refraction_index
        self._attenuation_coefficient = attenuation_coefficient
        self._dabax = dabax
        self._apply_to_lost = apply_to_lost
        self._shift_thickness_to_zero = shift_thickness_to_zero
        self._thickness_scaling = float(thickness_scaling)
        self._coordinate_scaling = float(coordinate_scaling)
        self._invert_surface = bool(invert_surface)

        self.__inputs = {
            "name": name,
            "boundary_shape": boundary_shape,
            "thickness_mesh": thickness_mesh,
            "material": material,
            "density": density,
            "ri_calculation_mode": ri_calculation_mode,
            "prerefl_file": prerefl_file,
            "refraction_index": refraction_index,
            "attenuation_coefficient": attenuation_coefficient,
            "dabax": self._get_dabax_txt(),
            "apply_to_lost": apply_to_lost,
            "shift_thickness_to_zero": shift_thickness_to_zero,
            "thickness_scaling": thickness_scaling,
            "coordinate_scaling": coordinate_scaling,
            "invert_surface": invert_surface,
        }

    def get_info(self):
        txt = "\n\n"
        txt += "THIN TRANSMISSION ELEMENT\n"
        txt += "  Thin projected-thickness map with refraction and attenuation\n"
        txt += "  Normal-incidence element: angle_radial=0, angle_radial_out=pi\n"
        txt += "  Material: %s\n" % self._material
        txt += "  Density: %g g/cm^3\n" % self._density
        txt += "  ri_calculation_mode: %d\n" % self._ri_calculation_mode
        txt += "  apply_to_lost: %s\n" % self._apply_to_lost
        txt += "  shift_thickness_to_zero: %s\n" % self._shift_thickness_to_zero
        txt += "  Thickness scaling: %g\n" % self._thickness_scaling
        txt += "  Coordinate scaling: %g\n" % self._coordinate_scaling
        txt += "  Invert surface: %s\n" % self._invert_surface

        thickness_mesh = self._thickness_mesh
        if thickness_mesh is not None and thickness_mesh.has_surface_data_file():
            txt += "  Thickness data file: %s\n" % thickness_mesh._surface_data_file
        elif thickness_mesh is not None and thickness_mesh.has_surface_data():
            txt += "  Thickness data: arrays\n"
        else:
            txt += "  Thickness data: undefined\n"

        boundary = self.get_boundary_shape()
        if not isinstance(boundary, (Rectangle, Ellipse)):
            txt += "  Boundaries not considered (infinite)\n"
        else:
            txt += "  Boundary shape: %s\n" % boundary.__class__.__name__
            txt += "    Limits: " + repr(boundary.get_boundaries()) + "\n"
        return txt

    def get_thickness_map(self, validate=True):
        """
        Return the internal thickness dictionary used by the numerical kernel.

        Set ``validate=False`` to inspect the transformed map without rejecting
        negative values. This is intended for previews; tracing always uses the
        validated default.
        """
        thickness_mesh = self._thickness_mesh
        if thickness_mesh is None:
            raise ValueError("No thickness_mesh supplied.")

        if thickness_mesh.has_surface_data():
            x_axis, y_axis, profile = _mesh_arrays_to_thickness(
                thickness_mesh._xx,
                thickness_mesh._yy,
                thickness_mesh._zz,
            )
        elif thickness_mesh.has_surface_data_file() and thickness_mesh._surface_data_file:
            x_axis, y_axis, profile = _read_thickness_mesh_file(
                thickness_mesh._surface_data_file
            )
        else:
            raise ValueError(
                "thickness_mesh must contain xx/yy/zz arrays or a surface_data_file."
            )

        x_axis = numpy.asarray(x_axis, dtype=float) * self._coordinate_scaling
        y_axis = numpy.asarray(y_axis, dtype=float) * self._coordinate_scaling
        profile = numpy.asarray(profile, dtype=float) * self._thickness_scaling
        if self._invert_surface:
            profile = -profile

        if self._shift_thickness_to_zero:
            finite = numpy.isfinite(profile)
            if numpy.any(finite):
                profile = profile - numpy.nanmin(profile)
        elif validate and numpy.any(profile[numpy.isfinite(profile)] < 0.0):
            raise ValueError(
                "Thickness profile contains negative values. Use "
                "shift_thickness_to_zero=True to subtract the finite minimum."
            )

        return {
            "profile": profile,
            "x_axis": x_axis,
            "y_axis": y_axis,
        }

    def get_optical_constants(self, photon_energy_eV, k):
        """
        Return per-ray ``delta`` and ``beta`` for the material.
        """
        if self._ri_calculation_mode == 0:
            n_real = self._refraction_index
            mu = self._attenuation_coefficient
        elif self._ri_calculation_mode == 1:
            pr = PreRefl()
            pr.read_preprocessor_file(self._prerefl_file)
            n_real = pr.get_refraction_index(photon_energy_eV).real
            mu = pr.get_attenuation_coefficient(photon_energy_eV) * 100.0
        elif self._ri_calculation_mode == 2:
            n_real = PreRefl.get_refraction_index_real_external_xraylib(
                material=self._material,
                photon_energy_ev=photon_energy_eV,
                density=self._density,
            )
            mu = PreRefl.get_attenuation_coefficient_external_xraylib(
                photon_energy_ev=photon_energy_eV,
                material=self._material,
                density=self._density,
            ) * 100.0
        elif self._ri_calculation_mode == 3:
            n_real = PreRefl.get_refraction_index_real_external_dabax(
                material=self._material,
                photon_energy_ev=photon_energy_eV,
                density=self._density,
                dabax=self._dabax,
            )
            mu = PreRefl.get_attenuation_coefficient_external_dabax(
                photon_energy_ev=photon_energy_eV,
                material=self._material,
                density=self._density,
                dabax=self._dabax,
            ) * 100.0
        else:
            raise ValueError("ri_calculation_mode must be 0, 1, 2 or 3.")

        n_real = numpy.asarray(n_real, dtype=float)
        mu = numpy.asarray(mu, dtype=float)
        delta = 1.0 - n_real
        beta = mu / (2.0 * numpy.asarray(k, dtype=float))
        return delta, beta

    def to_python_code_boundary_shape(self):
        txt = ""
        bs = self._boundary_shape
        if bs is None:
            txt += "\nboundary_shape = None"
        elif isinstance(bs, Rectangle):
            txt += "\nfrom syned.beamline.shape import Rectangle"
            txt += "\nboundary_shape = Rectangle(x_left=%g, x_right=%g, y_bottom=%g, y_top=%g)" % bs.get_boundaries()
        elif isinstance(bs, Ellipse):
            txt += "\nfrom syned.beamline.shape import Ellipse"
            txt += "\nboundary_shape = Ellipse(a_axis_min=%g, a_axis_max=%g, b_axis_min=%g, b_axis_max=%g)" % bs.get_boundaries()
        else:
            txt += "\nboundary_shape = None"
        return txt

    def to_python_code(self, **kwargs):
        txt = self.to_python_code_boundary_shape()
        thickness_mesh = self.__inputs["thickness_mesh"]
        surface_data_file = (
            None if thickness_mesh is None else thickness_mesh._surface_data_file
        )
        txt += "\nfrom syned.beamline.shape import NumericalMesh"
        txt += (
            "\nthickness_mesh = NumericalMesh(xx=None, yy=None, zz=None, "
            "surface_data_file=%r)" % surface_data_file
        )
        txt += "\nfrom barc4shadow.s4_thin_element import S4ThinTransmission"
        txt += "\noptical_element = S4ThinTransmission(name='%s', boundary_shape=boundary_shape," % self.__inputs["name"]
        txt += "\n    thickness_mesh=thickness_mesh,"
        txt += "\n    material='%s', density=%g," % (self.__inputs["material"], self.__inputs["density"])
        txt += "\n    ri_calculation_mode=%d, # 0=user, 1=prerefl, 2=xraylib, 3=dabax" % self.__inputs["ri_calculation_mode"]
        txt += "\n    prerefl_file='%s'," % self.__inputs["prerefl_file"]
        txt += "\n    refraction_index=%.10g," % self.__inputs["refraction_index"]
        txt += "\n    attenuation_coefficient=%g," % self.__inputs["attenuation_coefficient"]
        txt += "\n    dabax=%s," % self.__inputs["dabax"]
        txt += "\n    apply_to_lost=%s," % repr(self.__inputs["apply_to_lost"])
        txt += "\n    shift_thickness_to_zero=%s," % repr(self.__inputs["shift_thickness_to_zero"])
        txt += "\n    thickness_scaling=%g," % self.__inputs["thickness_scaling"]
        txt += "\n    coordinate_scaling=%g," % self.__inputs["coordinate_scaling"]
        txt += "\n    invert_surface=%s," % repr(self.__inputs["invert_surface"])
        txt += "\n    )"
        return txt

    def _get_dabax_txt(self):
        if self._ri_calculation_mode == 3:
            if isinstance(self._dabax, DabaxXraylib):
                return 'DabaxXraylib(file_f1f2="%s", file_CrossSec="%s")' % (
                    self._dabax.get_file_f1f2(),
                    self._dabax.get_file_CrossSec(),
                )
            return "DabaxXraylib()"
        return "None"


class S4ThinTransmissionElement(S4BeamlineElement):
    """
    Shadow4 beamline element wrapper for :class:`S4ThinTransmission`.
    """

    def __init__(
        self,
        optical_element: S4ThinTransmission = None,
        coordinates: ElementCoordinates = None,
        movements: S4BeamlineElementMovements = None,
        input_beam: S4Beam = None,
    ):
        super().__init__(
            optical_element=optical_element if optical_element is not None else S4ThinTransmission(),
            coordinates=coordinates if coordinates is not None else ElementCoordinates(),
            movements=movements,
            input_beam=input_beam,
        )
        self.__stored_optical_constants = None

    def get_stored_optical_constants(self):
        return self.__stored_optical_constants

    def trace_beam(self, **params):
        flag_lost_value = params.get("flag_lost_value", -1.0)
        apply_to_lost = params.get("apply_to_lost", None)
        reused_stored_optical_constants = params.get("reused_stored_optical_constants", None)
        angle_tolerance = params.get("angle_tolerance", 1e-9)

        p, q, angle_radial, angle_radial_out, angle_azimuthal = self.get_coordinates().get_positions()
        if not numpy.isclose(angle_radial, 0.0, rtol=0.0, atol=angle_tolerance):
            raise NotImplementedError("S4ThinTransmission supports only angle_radial=0.")
        if not numpy.isclose(angle_radial_out, numpy.pi, rtol=0.0, atol=angle_tolerance):
            raise NotImplementedError("S4ThinTransmission supports only angle_radial_out=pi.")

        footprint = self.get_input_beam().duplicate()
        optical_element = self.get_optical_element()

        movements = self.get_movements()
        if movements is not None:
            if movements.f_move:
                raise NotImplementedError("S4ThinTransmission movements are not implemented yet.")

        if not numpy.isclose(angle_azimuthal, 0.0, rtol=0.0, atol=angle_tolerance):
            raise NotImplementedError("S4ThinTransmission angle_azimuthal rotations are not implemented yet.")

        if p != 0.0:
            footprint.retrace(p, resetY=True)

        boundary_shape = optical_element.get_boundary_shape()
        if isinstance(boundary_shape, Rectangle):
            x_left, x_right, z_bottom, z_top = boundary_shape.get_boundaries()
            footprint.crop_rectangle(
                1,
                x_left,
                x_right,
                3,
                z_bottom,
                z_top,
                flag_lost_value=flag_lost_value,
            )
        elif isinstance(boundary_shape, Ellipse):
            a_axis_min, a_axis_max, b_axis_min, b_axis_max = boundary_shape.get_boundaries()
            footprint.crop_ellipse(
                1,
                a_axis_min,
                a_axis_max,
                3,
                b_axis_min,
                b_axis_max,
                flag_lost_value=flag_lost_value,
            )

        k = footprint.get_column(11) * 100.0
        energy = footprint.get_photon_energy_eV()

        if reused_stored_optical_constants is not None:
            delta, beta = reused_stored_optical_constants
        else:
            delta, beta = optical_element.get_optical_constants(energy, k)
            self.__stored_optical_constants = (delta, beta)

        apply_thin_transmission_element(
            footprint,
            optical_element.get_thickness_map(),
            k,
            delta,
            beta,
            flag_lost_value=flag_lost_value,
            apply_to_lost=optical_element._apply_to_lost if apply_to_lost is None else apply_to_lost,
            duplicate=False,
        )

        output_beam = footprint.duplicate()
        if q != 0.0:
            output_beam.retrace(q, resetY=True)

        return output_beam, footprint

    def to_python_code(self, **kwargs):
        txt = "\n\n# optical element number XX"
        txt += self.get_optical_element().to_python_code()
        txt += self.to_python_code_coordinates()
        txt += self.to_python_code_movements()
        txt += "\nfrom barc4shadow.s4_thin_element import S4ThinTransmissionElement"
        txt += "\nbeamline_element = S4ThinTransmissionElement(optical_element=optical_element, coordinates=coordinates, movements=movements, input_beam=beam)"
        txt += "\n\nbeam, footprint = beamline_element.trace_beam()"
        return txt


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


def _mesh_arrays_to_thickness(xx, yy, zz):
    """
    Convert Shadow-style mesh arrays to the internal thickness convention.
    """
    if xx is None or yy is None or zz is None:
        raise ValueError("xx, yy and zz must all be provided for array-based thickness data.")

    x_axis = numpy.asarray(xx, dtype=float)
    y_axis = numpy.asarray(yy, dtype=float)
    z_values = numpy.asarray(zz, dtype=float)

    if z_values.shape == (x_axis.size, y_axis.size):
        profile = z_values.T.copy()
    elif z_values.shape == (y_axis.size, x_axis.size):
        profile = z_values.copy()
    else:
        raise ValueError(
            "zz must have shape (len(xx), len(yy)) following Shadow mesh convention "
            "or (len(yy), len(xx)) following internal profile convention."
        )

    return x_axis, y_axis, profile


def _read_thickness_mesh_file(filename):
    """
    Read an OASYS/DABAM-style thickness mesh file.
    """
    _, file_extension = os.path.splitext(filename)

    if file_extension.lower() not in [".h5", ".hdf", ".hdf5"]:
        raise NotImplementedError("Only HDF5 thickness mesh files are supported for now.")

    import h5py

    with h5py.File(filename, "r") as file:
        x_axis = file["/surface_file/X"][()]
        y_axis = file["/surface_file/Y"][()]
        z_values = file["/surface_file/Z"][()]

    return _mesh_arrays_to_thickness(x_axis, y_axis, z_values)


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
