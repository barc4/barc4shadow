# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Shadow4 refractor composed of a plane and a numerical mesh interface."""

from __future__ import annotations

import numpy

from syned.beamline.element_coordinates import ElementCoordinates
from syned.beamline.optical_elements.absorbers.absorber import Absorber

from dabax.dabax_xraylib import DabaxXraylib

from shadow4.beam.s4_beam import S4Beam
from shadow4.beamline.s4_beamline_element import S4BeamlineElement
from shadow4.beamline.s4_beamline_element_movements import S4BeamlineElementMovements
from shadow4.beamline.s4_optical_element_decorators import S4OpticalElementDecorator
from shadow4.beamline.optical_elements.refractors.s4_numerical_mesh_interface import (
    S4NumericalMeshInterface,
    S4NumericalMeshInterfaceElement,
)

from barc4shadow.thin_element import (
    _mesh_arrays_to_thickness,
    _read_thickness_mesh_file,
    _validate_thickness_map,
)


_SURFACE_ORDERS = ("plane_first", "mesh_first")


class S4MeshRefractor(Absorber, S4OpticalElementDecorator):
    """Refract a beam through plane and numerical-mesh material interfaces.

    The input mesh is a projected physical thickness map in metres, with the
    same conventions as :class:`barc4shadow.thin_element.S4ThinTransmission`.
    The two internal interface reference planes are separated by the thickness
    interpolated at the optical axis, ``t(0, 0)``. The numerical interface
    stores the remaining surface sag.

    Parameters
    ----------
    name : str, optional
        Name of the optical element.
    boundary_shape : BoundaryShape, optional
        Shared entrance and exit aperture.
    xx, yy : numpy.ndarray, optional
        Mesh axes in metres. They correspond to local Shadow4 X and Z.
    zz : numpy.ndarray, optional
        Projected thickness in metres, using either Shadow mesh orientation
        ``(len(xx), len(yy))`` or profile orientation ``(len(yy), len(xx))``.
    surface_data_file : str, optional
        OASYS/DABAM HDF5 thickness-map file.
    material : str, optional
        Material symbol or formula for xraylib and dabax modes.
    density : float, optional
        Material density in g/cm3.
    ri_calculation_mode : {0, 1, 2, 3}, optional
        Optical-constant source: user, prerefl, xraylib, or dabax.
    prerefl_file : str, optional
        PREREFL file used in mode 1.
    refraction_index : float, optional
        Material real refractive index used in mode 0.
    attenuation_coefficient : float, optional
        Material linear attenuation coefficient in m-1 used in mode 0.
    dabax : DabaxXraylib, optional
        DABAX instance used in mode 3.
    surface_order : {"plane_first", "mesh_first"}, optional
        Order in which the incident beam encounters the two surfaces.
    shift_thickness_to_zero : bool, optional
        If True, subtract the finite profile minimum before constructing the
        surfaces. Otherwise negative finite thickness is rejected.
    """

    def __init__(
        self,
        name="Undefined",
        boundary_shape=None,
        xx=None,
        yy=None,
        zz=None,
        surface_data_file="",
        material="",
        density=1.0,
        ri_calculation_mode=0,
        prerefl_file=None,
        refraction_index=1.0,
        attenuation_coefficient=0.0,
        dabax=None,
        surface_order="plane_first",
        shift_thickness_to_zero=False,
    ):
        Absorber.__init__(self, name=name, boundary_shape=boundary_shape)

        if surface_order not in _SURFACE_ORDERS:
            raise ValueError(
                "surface_order must be 'plane_first' or 'mesh_first'."
            )
        if ri_calculation_mode not in (0, 1, 2, 3):
            raise ValueError("ri_calculation_mode must be 0, 1, 2 or 3.")

        self._xx = xx
        self._yy = yy
        self._zz = zz
        self._surface_data_file = surface_data_file
        self._material = material
        self._density = density
        self._ri_calculation_mode = ri_calculation_mode
        self._prerefl_file = prerefl_file
        self._refraction_index = refraction_index
        self._attenuation_coefficient = attenuation_coefficient
        self._dabax = dabax
        self._surface_order = surface_order
        self._shift_thickness_to_zero = shift_thickness_to_zero

        self.__thickness_map = None
        self.__on_axis_thickness = None
        self.__inputs = {
            "name": name,
            "surface_data_file": surface_data_file,
            "material": material,
            "density": density,
            "ri_calculation_mode": ri_calculation_mode,
            "prerefl_file": prerefl_file,
            "refraction_index": refraction_index,
            "attenuation_coefficient": attenuation_coefficient,
            "dabax": self._get_dabax_txt(),
            "surface_order": surface_order,
            "shift_thickness_to_zero": shift_thickness_to_zero,
        }

    def get_thickness_map(self):
        """Return the validated projected-thickness map."""
        if self.__thickness_map is None:
            if self._zz is not None:
                x_axis, y_axis, profile = _mesh_arrays_to_thickness(
                    self._xx, self._yy, self._zz
                )
            elif self._surface_data_file:
                x_axis, y_axis, profile = _read_thickness_mesh_file(
                    self._surface_data_file
                )
            else:
                raise ValueError(
                    "No thickness mesh supplied. Use xx/yy/zz or "
                    "surface_data_file."
                )

            profile = numpy.asarray(profile, dtype=float).copy()
            finite = numpy.isfinite(profile)
            if not numpy.any(finite):
                raise ValueError("Thickness profile contains no finite values.")
            if self._shift_thickness_to_zero:
                profile[finite] -= numpy.min(profile[finite])

            profile, x_axis, y_axis = _validate_thickness_map(
                {"profile": profile, "x_axis": x_axis, "y_axis": y_axis}
            )
            if not (
                min(x_axis[0], x_axis[-1]) <= 0.0 <= max(x_axis[0], x_axis[-1])
                and min(y_axis[0], y_axis[-1])
                <= 0.0
                <= max(y_axis[0], y_axis[-1])
            ):
                raise ValueError(
                    "The thickness mesh must contain the optical axis (0, 0)."
                )

            on_axis = _interpolate_on_axis(x_axis, y_axis, profile)
            if not numpy.isfinite(on_axis):
                raise ValueError("Thickness at the optical axis (0, 0) is invalid.")
            if on_axis < 0.0:
                raise ValueError("Thickness at the optical axis must be non-negative.")

            self.__thickness_map = {
                "profile": profile,
                "x_axis": x_axis,
                "y_axis": y_axis,
            }
            self.__on_axis_thickness = float(on_axis)

        return self.__thickness_map

    def get_thickness(self):
        """Return the projected thickness at the optical axis in metres."""
        self.get_thickness_map()
        return self.__on_axis_thickness

    def interthickness(self):
        """Return the separation of the two interface reference planes."""
        return self.get_thickness()

    def get_surface_order(self):
        """Return ``plane_first`` or ``mesh_first``."""
        return self._surface_order

    def get_refractor_interfaces(self):
        """Build and return the entrance and exit mesh interfaces."""
        from syned.beamline.shape import BoundaryShape, Rectangle

        thickness = self.get_thickness_map()
        profile = thickness["profile"]
        x_axis = thickness["x_axis"]
        y_axis = thickness["y_axis"]
        residual = profile - self.get_thickness()
        zeros = numpy.zeros_like(profile)
        boundary_shape = self.get_boundary_shape()
        if boundary_shape is None or type(boundary_shape) is BoundaryShape:
            boundary_shape = Rectangle(
                x_left=min(x_axis[0], x_axis[-1]),
                x_right=max(x_axis[0], x_axis[-1]),
                y_bottom=min(y_axis[0], y_axis[-1]),
                y_top=max(y_axis[0], y_axis[-1]),
            )

        if self._surface_order == "plane_first":
            surface_1 = zeros
            surface_2 = -residual
        else:
            surface_1 = residual
            surface_2 = zeros

        interface_1 = S4NumericalMeshInterface(
            name=f"{self.get_name()} entrance interface",
            boundary_shape=boundary_shape,
            xx=x_axis,
            yy=y_axis,
            zz=surface_1,
            **self._interface_material_kwargs(entering=True),
        )
        interface_2 = S4NumericalMeshInterface(
            name=f"{self.get_name()} exit interface",
            boundary_shape=boundary_shape,
            xx=x_axis,
            yy=y_axis,
            zz=surface_2,
            **self._interface_material_kwargs(entering=False),
        )
        return interface_1, interface_2

    def get_info(self):
        """Return a human-readable description of the refractor."""
        return (
            "\n\nMESH REFRACTOR\n"
            f"  Material: {self._material}\n"
            f"  Density: {self._density:g} g/cm3\n"
            f"  ri_calculation_mode: {self._ri_calculation_mode}\n"
            f"  Surface order: {self._surface_order}\n"
            f"  On-axis thickness: {self.get_thickness():g} m\n"
            f"  shift_thickness_to_zero: {self._shift_thickness_to_zero}\n"
        )

    def to_python_code_boundary_shape(self):
        """Create Python code defining the shared boundary shape."""
        from syned.beamline.shape import Circle, Ellipse, Rectangle

        txt = ""
        boundary = self.get_boundary_shape()
        if boundary is None:
            return "\nboundary_shape = None"
        if isinstance(boundary, Rectangle):
            txt += "\nfrom syned.beamline.shape import Rectangle"
            txt += (
                "\nboundary_shape = Rectangle(x_left=%g, x_right=%g, "
                "y_bottom=%g, y_top=%g)" % boundary.get_boundaries()
            )
        elif isinstance(boundary, Ellipse):
            txt += "\nfrom syned.beamline.shape import Ellipse"
            txt += (
                "\nboundary_shape = Ellipse(a_axis_min=%g, a_axis_max=%g, "
                "b_axis_min=%g, b_axis_max=%g)" % boundary.get_boundaries()
            )
        elif isinstance(boundary, Circle):
            txt += "\nfrom syned.beamline.shape import Circle"
            txt += (
                "\nboundary_shape = Circle(radius=%g, x_center=%g, y_center=%g)"
                % boundary.get_boundaries()
            )
        else:
            txt += "\nboundary_shape = None"
        return txt

    def to_python_code(self, **kwargs):
        """Create Python code defining the optical element."""
        txt = self.to_python_code_boundary_shape()
        txt += "\nfrom barc4shadow.s4_mesh_refractor import S4MeshRefractor"
        txt += "\noptical_element = S4MeshRefractor("
        txt += "name=%r, boundary_shape=boundary_shape," % self.__inputs["name"]
        txt += (
            "\n    xx=None, yy=None, zz=None, surface_data_file=%r,"
            % self.__inputs["surface_data_file"]
        )
        txt += "\n    material=%r, density=%g," % (
            self.__inputs["material"],
            self.__inputs["density"],
        )
        txt += "\n    ri_calculation_mode=%d," % self.__inputs[
            "ri_calculation_mode"
        ]
        txt += " prerefl_file=%r," % self.__inputs["prerefl_file"]
        txt += "\n    refraction_index=%.10g," % self.__inputs["refraction_index"]
        txt += " attenuation_coefficient=%g," % self.__inputs[
            "attenuation_coefficient"
        ]
        txt += "\n    dabax=%s," % self.__inputs["dabax"]
        txt += " surface_order=%r," % self.__inputs["surface_order"]
        txt += "\n    shift_thickness_to_zero=%r)" % self.__inputs[
            "shift_thickness_to_zero"
        ]
        return txt

    def _interface_material_kwargs(self, *, entering):
        common = {
            "material_object": "",
            "material_image": "",
            "density_object": 1.0,
            "density_image": 1.0,
            "r_ind_obj": 1.0,
            "r_ind_ima": 1.0,
            "r_attenuation_obj": 0.0,
            "r_attenuation_ima": 0.0,
            "file_r_ind_obj": "",
            "file_r_ind_ima": "",
            "dabax": self._dabax,
        }

        if self._ri_calculation_mode == 0:
            common["f_r_ind"] = 0
            side = "ima" if entering else "obj"
            common[f"r_ind_{side}"] = self._refraction_index
            common[f"r_attenuation_{side}"] = self._attenuation_coefficient
        elif self._ri_calculation_mode == 1:
            common["f_r_ind"] = 2 if entering else 1
            common["file_r_ind_ima" if entering else "file_r_ind_obj"] = (
                self._prerefl_file
            )
        elif self._ri_calculation_mode == 2:
            common["f_r_ind"] = 5 if entering else 4
            common["material_image" if entering else "material_object"] = (
                self._material
            )
            common["density_image" if entering else "density_object"] = (
                self._density
            )
        else:
            common["f_r_ind"] = 8 if entering else 7
            common["material_image" if entering else "material_object"] = (
                self._material
            )
            common["density_image" if entering else "density_object"] = (
                self._density
            )
        return common

    def _get_dabax_txt(self):
        if self._ri_calculation_mode == 3:
            if isinstance(self._dabax, DabaxXraylib):
                return 'DabaxXraylib(file_f1f2="%s", file_CrossSec="%s")' % (
                    self._dabax.get_file_f1f2(),
                    self._dabax.get_file_CrossSec(),
                )
            return "DabaxXraylib()"
        return "None"


class S4MeshRefractorElement(S4BeamlineElement):
    """Shadow4 beamline wrapper for :class:`S4MeshRefractor`."""

    def __init__(
        self,
        optical_element: S4MeshRefractor = None,
        coordinates: ElementCoordinates = None,
        movements: S4BeamlineElementMovements = None,
        input_beam: S4Beam = None,
    ):
        super().__init__(
            optical_element=(
                optical_element if optical_element is not None else S4MeshRefractor()
            ),
            coordinates=(
                coordinates if coordinates is not None else ElementCoordinates()
            ),
            movements=movements,
            input_beam=input_beam,
        )

    def trace_beam(self, **params):
        """Trace the input beam through the entrance and exit interfaces."""
        input_beam = self.get_input_beam().duplicate()
        movements = self.get_movements()
        optical_element = self.get_optical_element()
        interface_1, interface_2 = optical_element.get_refractor_interfaces()

        p, q, angle_radial, angle_radial_out, angle_azimuthal = (
            self.get_coordinates().get_positions()
        )
        half_thickness = optical_element.get_thickness() * 0.5
        coordinates_1 = ElementCoordinates(
            p=p,
            q=half_thickness,
            angle_radial=angle_radial,
            angle_radial_out=numpy.pi,
            angle_azimuthal=angle_azimuthal,
        )
        coordinates_2 = ElementCoordinates(
            p=half_thickness,
            q=q,
            angle_radial=0.0,
            angle_radial_out=angle_radial_out,
            angle_azimuthal=0.0,
        )

        interface_element_1 = S4NumericalMeshInterfaceElement(
            optical_element=interface_1,
            coordinates=coordinates_1,
            movements=movements,
            input_beam=input_beam,
        )
        beam_1, footprint_1 = interface_element_1.trace_beam(**params)

        interface_element_2 = S4NumericalMeshInterfaceElement(
            optical_element=interface_2,
            coordinates=coordinates_2,
            movements=movements,
            input_beam=beam_1,
        )
        beam_2, footprint_2 = interface_element_2.trace_beam(**params)
        return beam_2, [footprint_1, footprint_2]

    def to_python_code(self, **kwargs):
        """Create Python code defining and tracing the beamline element."""
        txt = "\n\n# optical element number XX"
        txt += self.get_optical_element().to_python_code()
        txt += "\nimport numpy"
        txt += self.to_python_code_coordinates()
        txt += self.to_python_code_movements()
        txt += (
            "\nfrom barc4shadow.s4_mesh_refractor import "
            "S4MeshRefractorElement"
        )
        txt += (
            "\nbeamline_element = S4MeshRefractorElement("
            "optical_element=optical_element, coordinates=coordinates, "
            "movements=movements, input_beam=beam)"
        )
        txt += "\n\nbeam, footprint = beamline_element.trace_beam()"
        return txt


def _interpolate_on_axis(x_axis, y_axis, profile):
    """Bilinearly interpolate a regular profile at ``(0, 0)``."""
    from scipy.interpolate import RegularGridInterpolator

    if x_axis[0] > x_axis[-1]:
        x_axis = x_axis[::-1]
        profile = profile[:, ::-1]
    if y_axis[0] > y_axis[-1]:
        y_axis = y_axis[::-1]
        profile = profile[::-1, :]
    interpolator = RegularGridInterpolator(
        (y_axis, x_axis), profile, bounds_error=True
    )
    return float(interpolator((0.0, 0.0)))


__all__ = ["S4MeshRefractor", "S4MeshRefractorElement"]
