# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""Shadow4 refractor composed of two numerical-mesh interfaces."""

from __future__ import annotations

import numpy

from syned.beamline.element_coordinates import ElementCoordinates
from syned.beamline.optical_elements.absorbers.absorber import Absorber
from syned.beamline.shape import BoundaryShape, NumericalMesh, Rectangle

from dabax.dabax_xraylib import DabaxXraylib

from shadow4.beam.s4_beam import S4Beam
from shadow4.beamline.s4_beamline_element import S4BeamlineElement
from shadow4.beamline.s4_beamline_element_movements import S4BeamlineElementMovements
from shadow4.beamline.s4_optical_element_decorators import S4OpticalElementDecorator
from shadow4.beamline.optical_elements.refractors.s4_numerical_mesh_interface import (
    S4NumericalMeshInterface,
    S4NumericalMeshInterfaceElement,
)

from barc4shadow.s4_thin_element import (
    _interp2d_regular,
    _mesh_arrays_to_thickness,
    _read_thickness_mesh_file,
)


class S4MeshRefractor(Absorber, S4OpticalElementDecorator):
    """Refract a beam through independent entrance and exit mesh surfaces.

    ``entrance_surface`` and ``exit_surface`` use the native Shadow numerical
    surface-height convention. Either may be ``None``, which represents a
    plane. The local material separation is

    ``thickness + entrance_height - exit_height``.

    Parameters
    ----------
    name : str, optional
        Name of the optical element.
    boundary_shape : BoundaryShape, optional
        Shared entrance and exit aperture.
    entrance_surface, exit_surface : NumericalMesh, optional
        Entrance and exit surface meshes. ``None`` represents a plane.
    thickness : float, optional
        Separation of the two interface reference planes in metres.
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
    shift_thickness_to_zero : bool, optional
        If True, adjust the reference-plane separation so that the minimum
        local material thickness over the common mesh support is zero.
        Otherwise crossing surfaces are rejected.
    """

    def __init__(
        self,
        name="Undefined",
        boundary_shape=None,
        entrance_surface=None,
        exit_surface=None,
        thickness=0.0,
        material="",
        density=1.0,
        ri_calculation_mode=0,
        prerefl_file=None,
        refraction_index=1.0,
        attenuation_coefficient=0.0,
        dabax=None,
        shift_thickness_to_zero=False,
        entrance_thickness_scaling=1.0,
        entrance_coordinate_scaling=1.0,
        entrance_invert_surface=False,
        exit_thickness_scaling=1.0,
        exit_coordinate_scaling=1.0,
        exit_invert_surface=False,
    ):
        Absorber.__init__(self, name=name, boundary_shape=boundary_shape)

        for label, surface in (
            ("entrance_surface", entrance_surface),
            ("exit_surface", exit_surface),
        ):
            if surface is not None and not isinstance(surface, NumericalMesh):
                raise TypeError(f"{label} must be a syned NumericalMesh or None.")
        if thickness < 0.0:
            raise ValueError("thickness must be non-negative.")
        if ri_calculation_mode not in (0, 1, 2, 3):
            raise ValueError("ri_calculation_mode must be 0, 1, 2 or 3.")
        for label, value in (
            ("entrance_thickness_scaling", entrance_thickness_scaling),
            ("exit_thickness_scaling", exit_thickness_scaling),
        ):
            if not numpy.isfinite(value):
                raise ValueError(f"{label} must be finite.")
        for label, value in (
            ("entrance_coordinate_scaling", entrance_coordinate_scaling),
            ("exit_coordinate_scaling", exit_coordinate_scaling),
        ):
            if not numpy.isfinite(value) or value <= 0.0:
                raise ValueError(f"{label} must be finite and strictly positive.")

        self._entrance_surface = entrance_surface
        self._exit_surface = exit_surface
        self._thickness = float(thickness)
        self._material = material
        self._density = density
        self._ri_calculation_mode = ri_calculation_mode
        self._prerefl_file = prerefl_file
        self._refraction_index = refraction_index
        self._attenuation_coefficient = attenuation_coefficient
        self._dabax = dabax
        self._shift_thickness_to_zero = shift_thickness_to_zero
        self._entrance_thickness_scaling = float(entrance_thickness_scaling)
        self._entrance_coordinate_scaling = float(entrance_coordinate_scaling)
        self._entrance_invert_surface = bool(entrance_invert_surface)
        self._exit_thickness_scaling = float(exit_thickness_scaling)
        self._exit_coordinate_scaling = float(exit_coordinate_scaling)
        self._exit_invert_surface = bool(exit_invert_surface)

        self.__surface_data = None
        self.__effective_thickness = None
        self.__inputs = {
            "name": name,
            "entrance_surface": entrance_surface,
            "exit_surface": exit_surface,
            "thickness": thickness,
            "material": material,
            "density": density,
            "ri_calculation_mode": ri_calculation_mode,
            "prerefl_file": prerefl_file,
            "refraction_index": refraction_index,
            "attenuation_coefficient": attenuation_coefficient,
            "dabax": self._get_dabax_txt(),
            "shift_thickness_to_zero": shift_thickness_to_zero,
            "entrance_thickness_scaling": entrance_thickness_scaling,
            "entrance_coordinate_scaling": entrance_coordinate_scaling,
            "entrance_invert_surface": entrance_invert_surface,
            "exit_thickness_scaling": exit_thickness_scaling,
            "exit_coordinate_scaling": exit_coordinate_scaling,
            "exit_invert_surface": exit_invert_surface,
        }

    def get_entrance_surface(self):
        """Return the entrance ``NumericalMesh`` or ``None`` for a plane."""
        return self._entrance_surface

    def get_exit_surface(self):
        """Return the exit ``NumericalMesh`` or ``None`` for a plane."""
        return self._exit_surface

    def get_thickness(self):
        """Return the effective interface reference-plane separation."""
        self._prepare_surface_data()
        return self.__effective_thickness

    def interthickness(self):
        """Return the effective interface reference-plane separation."""
        return self.get_thickness()

    def get_surface_separation(self):
        """Return the validated local-thickness map over common support."""
        self._prepare_surface_data()
        return self.__surface_data["separation"]

    def get_entrance_surface_data(self):
        """Return the transformed entrance surface data, or ``None``."""
        return _read_surface(
            self._entrance_surface,
            "entrance_surface",
            thickness_scaling=self._entrance_thickness_scaling,
            coordinate_scaling=self._entrance_coordinate_scaling,
            invert_surface=self._entrance_invert_surface,
        )

    def get_exit_surface_data(self):
        """Return the transformed exit surface data, or ``None``."""
        return _read_surface(
            self._exit_surface,
            "exit_surface",
            thickness_scaling=self._exit_thickness_scaling,
            coordinate_scaling=self._exit_coordinate_scaling,
            invert_surface=self._exit_invert_surface,
        )

    def get_refractor_interfaces(self):
        """Build and return the entrance and exit numerical interfaces."""
        self._prepare_surface_data()
        entrance = self.__surface_data["entrance"]
        exit_surface = self.__surface_data["exit"]
        boundary_shape = self._effective_boundary_shape()

        interface_1 = self._build_interface(
            name=f"{self.get_name()} entrance interface",
            surface=entrance,
            boundary_shape=boundary_shape,
            entering=True,
        )
        interface_2 = self._build_interface(
            name=f"{self.get_name()} exit interface",
            surface=exit_surface,
            boundary_shape=boundary_shape,
            entering=False,
        )
        return interface_1, interface_2

    def get_info(self):
        """Return a human-readable description of the refractor."""
        entrance_kind = "Plane" if self._entrance_surface is None else "NumericalMesh"
        exit_kind = "Plane" if self._exit_surface is None else "NumericalMesh"
        return (
            "\n\nMESH REFRACTOR\n"
            f"  Material: {self._material}\n"
            f"  Density: {self._density:g} g/cm3\n"
            f"  ri_calculation_mode: {self._ri_calculation_mode}\n"
            f"  Entrance surface: {entrance_kind}\n"
            f"  Exit surface: {exit_kind}\n"
            f"  Input thickness: {self._thickness:g} m\n"
            f"  Effective interthickness: {self.get_thickness():g} m\n"
            f"  shift_thickness_to_zero: {self._shift_thickness_to_zero}\n"
            f"  Entrance thickness scaling: {self._entrance_thickness_scaling:g}\n"
            f"  Entrance coordinate scaling: {self._entrance_coordinate_scaling:g}\n"
            f"  Entrance invert surface: {self._entrance_invert_surface}\n"
            f"  Exit thickness scaling: {self._exit_thickness_scaling:g}\n"
            f"  Exit coordinate scaling: {self._exit_coordinate_scaling:g}\n"
            f"  Exit invert surface: {self._exit_invert_surface}\n"
        )

    def to_python_code_boundary_shape(self):
        """Create Python code defining the shared boundary shape."""
        from syned.beamline.shape import Circle, Ellipse

        txt = ""
        boundary = self.get_boundary_shape()
        if boundary is None or type(boundary) is BoundaryShape:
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
        """Create file-oriented Python code defining the optical element."""
        txt = self.to_python_code_boundary_shape()
        txt += "\nfrom syned.beamline.shape import NumericalMesh"
        txt += _surface_to_python_code(
            "entrance_surface", self.__inputs["entrance_surface"]
        )
        txt += _surface_to_python_code("exit_surface", self.__inputs["exit_surface"])
        txt += "\nfrom barc4shadow.s4_mesh_refractor import S4MeshRefractor"
        txt += "\noptical_element = S4MeshRefractor("
        txt += "name=%r, boundary_shape=boundary_shape," % self.__inputs["name"]
        txt += "\n    entrance_surface=entrance_surface, exit_surface=exit_surface,"
        txt += " thickness=%g," % self.__inputs["thickness"]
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
        txt += " shift_thickness_to_zero=%r," % self.__inputs[
            "shift_thickness_to_zero"
        ]
        txt += "\n    entrance_thickness_scaling=%g," % self.__inputs[
            "entrance_thickness_scaling"
        ]
        txt += " entrance_coordinate_scaling=%g," % self.__inputs[
            "entrance_coordinate_scaling"
        ]
        txt += " entrance_invert_surface=%r," % self.__inputs[
            "entrance_invert_surface"
        ]
        txt += "\n    exit_thickness_scaling=%g," % self.__inputs[
            "exit_thickness_scaling"
        ]
        txt += " exit_coordinate_scaling=%g," % self.__inputs[
            "exit_coordinate_scaling"
        ]
        txt += " exit_invert_surface=%r)" % self.__inputs[
            "exit_invert_surface"
        ]
        return txt

    def _prepare_surface_data(self):
        if self.__surface_data is not None:
            return

        entrance = _read_surface(
            self._entrance_surface,
            "entrance_surface",
            thickness_scaling=self._entrance_thickness_scaling,
            coordinate_scaling=self._entrance_coordinate_scaling,
            invert_surface=self._entrance_invert_surface,
        )
        exit_surface = _read_surface(
            self._exit_surface,
            "exit_surface",
            thickness_scaling=self._exit_thickness_scaling,
            coordinate_scaling=self._exit_coordinate_scaling,
            invert_surface=self._exit_invert_surface,
        )

        if entrance is None and exit_surface is None:
            x_axis = numpy.linspace(-1.0, 1.0, 5)
            y_axis = numpy.linspace(-1.0, 1.0, 5)
            entrance = _zero_surface(x_axis, y_axis)
            exit_surface = _zero_surface(x_axis, y_axis)
        elif entrance is None:
            entrance = _zero_surface(exit_surface["x_axis"], exit_surface["y_axis"])
        elif exit_surface is None:
            exit_surface = _zero_surface(entrance["x_axis"], entrance["y_axis"])

        common_x, common_y = _common_validation_axes(entrance, exit_surface)
        X, Y = numpy.meshgrid(common_x, common_y)
        entrance_common = _interp2d_regular(
            entrance["x_axis"],
            entrance["y_axis"],
            entrance["profile"],
            X.ravel(),
            Y.ravel(),
        ).reshape(Y.shape)
        exit_common = _interp2d_regular(
            exit_surface["x_axis"],
            exit_surface["y_axis"],
            exit_surface["profile"],
            X.ravel(),
            Y.ravel(),
        ).reshape(Y.shape)
        separation = self._thickness + entrance_common - exit_common
        if numpy.any(~numpy.isfinite(separation)):
            raise ValueError("Surface separation contains invalid values.")

        minimum = float(numpy.min(separation))
        if self._shift_thickness_to_zero:
            effective_thickness = self._thickness - minimum
            if effective_thickness < 0.0:
                raise ValueError(
                    "Shifting the minimum separation to zero would produce a "
                    "negative interthickness. Rebase the surface mesh pistons."
                )
            separation = separation - minimum
        else:
            if minimum < 0.0:
                raise ValueError(
                    "Entrance and exit surfaces cross. Increase thickness or "
                    "use shift_thickness_to_zero=True."
                )
            effective_thickness = self._thickness

        self.__effective_thickness = float(effective_thickness)
        self.__surface_data = {
            "entrance": entrance,
            "exit": exit_surface,
            "separation": {
                "profile": separation,
                "x_axis": common_x,
                "y_axis": common_y,
            },
        }

    def _effective_boundary_shape(self):
        boundary = self.get_boundary_shape()
        if boundary is not None and type(boundary) is not BoundaryShape:
            return boundary

        separation = self.__surface_data["separation"]
        x_axis = separation["x_axis"]
        y_axis = separation["y_axis"]
        if self._entrance_surface is None and self._exit_surface is None:
            return None
        return Rectangle(
            x_left=float(min(x_axis[0], x_axis[-1])),
            x_right=float(max(x_axis[0], x_axis[-1])),
            y_bottom=float(min(y_axis[0], y_axis[-1])),
            y_top=float(max(y_axis[0], y_axis[-1])),
        )

    def _build_interface(self, *, name, surface, boundary_shape, entering):
        interface = S4NumericalMeshInterface(
            name=name,
            boundary_shape=boundary_shape,
            xx=surface["x_axis"],
            yy=surface["y_axis"],
            zz=surface["profile"],
            **self._interface_material_kwargs(entering=entering),
        )
        if boundary_shape is None:
            interface._boundary_shape = None
        return interface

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


def _read_surface(
    surface,
    label,
    thickness_scaling=1.0,
    coordinate_scaling=1.0,
    invert_surface=False,
):
    if surface is None:
        return None
    if surface.has_surface_data():
        x_axis, y_axis, profile = _mesh_arrays_to_thickness(
            surface._xx, surface._yy, surface._zz
        )
    elif surface.has_surface_data_file() and surface._surface_data_file:
        x_axis, y_axis, profile = _read_thickness_mesh_file(
            surface._surface_data_file
        )
    else:
        raise ValueError(
            f"{label} must contain xx/yy/zz arrays or a surface_data_file."
        )

    profile = numpy.asarray(profile, dtype=float) * float(thickness_scaling)
    if invert_surface:
        profile = -profile
    x_axis = numpy.asarray(x_axis, dtype=float) * float(coordinate_scaling)
    y_axis = numpy.asarray(y_axis, dtype=float) * float(coordinate_scaling)
    if profile.shape != (y_axis.size, x_axis.size):
        raise ValueError(f"{label} profile shape does not match its axes.")
    if x_axis.size < 4 or y_axis.size < 4:
        raise ValueError(f"{label} axes must contain at least four points.")
    if numpy.any(~numpy.isfinite(profile)):
        raise ValueError(f"{label} must contain only finite surface heights.")
    if numpy.any(~numpy.isfinite(x_axis)) or numpy.any(~numpy.isfinite(y_axis)):
        raise ValueError(f"{label} axes must contain only finite values.")
    if not (
        numpy.all(numpy.diff(x_axis) > 0.0)
        or numpy.all(numpy.diff(x_axis) < 0.0)
    ):
        raise ValueError(f"{label} x axis must be strictly monotonic.")
    if not (
        numpy.all(numpy.diff(y_axis) > 0.0)
        or numpy.all(numpy.diff(y_axis) < 0.0)
    ):
        raise ValueError(f"{label} y axis must be strictly monotonic.")
    return {"profile": profile, "x_axis": x_axis, "y_axis": y_axis}


def _zero_surface(x_axis, y_axis):
    return {
        "profile": numpy.zeros((y_axis.size, x_axis.size)),
        "x_axis": numpy.asarray(x_axis, dtype=float),
        "y_axis": numpy.asarray(y_axis, dtype=float),
    }


def _common_validation_axes(entrance, exit_surface):
    x_low = max(numpy.min(entrance["x_axis"]), numpy.min(exit_surface["x_axis"]))
    x_high = min(numpy.max(entrance["x_axis"]), numpy.max(exit_surface["x_axis"]))
    y_low = max(numpy.min(entrance["y_axis"]), numpy.min(exit_surface["y_axis"]))
    y_high = min(numpy.max(entrance["y_axis"]), numpy.max(exit_surface["y_axis"]))
    if x_low >= x_high or y_low >= y_high:
        raise ValueError("Entrance and exit surface meshes have no common 2D support.")

    x_axis = _merged_axis(
        entrance["x_axis"], exit_surface["x_axis"], x_low, x_high
    )
    y_axis = _merged_axis(
        entrance["y_axis"], exit_surface["y_axis"], y_low, y_high
    )
    return x_axis, y_axis


def _merged_axis(axis_1, axis_2, lower, upper):
    values = numpy.concatenate(
        (
            numpy.asarray(axis_1)[
                (numpy.asarray(axis_1) >= lower) & (numpy.asarray(axis_1) <= upper)
            ],
            numpy.asarray(axis_2)[
                (numpy.asarray(axis_2) >= lower) & (numpy.asarray(axis_2) <= upper)
            ],
            numpy.array([lower, upper]),
        )
    )
    return numpy.unique(values)


def _surface_to_python_code(variable_name, surface):
    if surface is None:
        return f"\n{variable_name} = None"
    return (
        f"\n{variable_name} = NumericalMesh(xx=None, yy=None, zz=None, "
        f"surface_data_file={surface._surface_data_file!r})"
    )


__all__ = ["S4MeshRefractor", "S4MeshRefractorElement"]
