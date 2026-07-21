# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""
beamline.py - SHADOW4 beamline layout extraction helpers.
"""

from __future__ import annotations

import numpy as np
from shadow4.beamline.s4_beamline import S4Beamline


_LAYOUT_DISPLAY_EPS = 1e-6


def _layout_display_value(value: float) -> float:
    """Round a layout value while suppressing signed numerical zero."""
    value = float(value)
    if abs(value) < _LAYOUT_DISPLAY_EPS:
        return 0.0
    return round(value, 6)


def _s4_element_kind(oe, *, verbose: bool = False) -> str:
    """
    Return a compact or verbose SHADOW4 optical element kind.
    """
    from barc4shadow.s4_thin_element import S4ThinTransmission
    from shadow4.beamline.optical_elements.absorbers.s4_screen import S4Screen
    from shadow4.beamline.optical_elements.compound.s4_compound import S4Compound
    from shadow4.beamline.optical_elements.crystals.s4_crystal import S4Crystal
    from shadow4.beamline.optical_elements.gratings.s4_grating import S4Grating
    from shadow4.beamline.optical_elements.ideal_elements.s4_empty import S4Empty
    from shadow4.beamline.optical_elements.ideal_elements.s4_ideal_lens import (
        S4IdealLens,
    )
    from shadow4.beamline.optical_elements.mirrors.s4_mirror import S4Mirror
    from shadow4.beamline.optical_elements.multilayers.s4_multilayer import S4Multilayer
    from shadow4.beamline.optical_elements.refractors.s4_crl import S4CRL
    from shadow4.beamline.optical_elements.refractors.s4_lens import S4Lens
    from shadow4.beamline.optical_elements.refractors.s4_transfocator import (
        S4Transfocator,
    )

    if isinstance(oe, S4Empty):
        return "Empty" if verbose else "E"
    if isinstance(oe, S4Multilayer):
        return _s4_class_name(oe) if verbose else "ML"
    if isinstance(oe, S4Mirror):
        return _s4_class_name(oe) if verbose else "M"
    if isinstance(oe, S4Crystal):
        return _s4_class_name(oe) if verbose else "C"
    if isinstance(oe, S4Grating):
        return _s4_class_name(oe) if verbose else "G"
    if isinstance(oe, S4ThinTransmission):
        return "Thin element" if verbose else "TT"
    if isinstance(oe, S4Screen):
        boundary_shape = oe.get_boundary_shape()
        if oe._i_abs > 0:
            return "Filter" if verbose else "F"
        if boundary_shape is None:
            return "Screen" if verbose else "O"
        if oe._i_stop == 0:
            return "Slit" if verbose else "SL"
        if oe._i_stop == 1:
            return "Beam stopper" if verbose else "BS"
        return "Screen" if verbose else "O"
    if isinstance(oe, S4CRL):
        return "CRL" if verbose else "CRL"
    if isinstance(oe, S4Transfocator):
        return "Transfocator" if verbose else "CRL"
    if isinstance(oe, (S4Lens, S4IdealLens)):
        return _s4_class_name(oe) if verbose else "L"
    if isinstance(oe, S4Compound):
        return _s4_class_name(oe) if verbose else "CMP"
    return _s4_class_name(oe) if verbose else "O"


def _s4_class_name(oe) -> str:
    """
    Return a readable class name without the SHADOW4 ``S4`` prefix.
    """
    name = oe.__class__.__name__
    if name.startswith("S4"):
        name = name[2:]

    words = []
    current = ""
    for char in name:
        if current and char.isupper() and not current[-1].isupper():
            words.append(current)
            current = char
        else:
            current += char
    if current:
        words.append(current)

    return " ".join(words)


def _get_layout_beamline(beamline):
    """
    Return the beamline object that should be used for layout extraction.
    """
    from shadow4.sources.s4_light_source_from_beamlines import (
        S4LightSourceFromBeamlines,
    )

    light_source = beamline.get_light_source()

    if isinstance(light_source, S4LightSourceFromBeamlines):
        beamlines = light_source._beamlines

        if len(beamlines) == 0:
            raise ValueError("Accumulated beamline has no child beamlines.")

        return beamlines[0]

    return beamline


def s4_beamline_to_layout(beamline: S4Beamline) -> dict:
    """
    Convert a SHADOW4 S4Beamline into a normalized beamline layout dictionary.

    Parameters
    ----------
    beamline : shadow4.beamline.s4_beamline.S4Beamline
        SHADOW4 beamline to inspect. Accumulated beamlines generated from
        ``S4LightSourceFromBeamlines`` are resolved to their first child
        beamline before extracting the layout.

    Returns
    -------
    dict
        Layout dictionary with keys ``"x"``, ``"y"``, ``"z"``, ``"elements"``
        and ``"meta"``. Coordinates are NumPy arrays in metres along the
        optical axis. ``elements`` contains matching ``"labels"`` and
        ``"kinds"`` lists.

    Raises
    ------
    ValueError
        If an accumulated beamline contains no child beamlines.

    Notes
    -----
    Element kinds use compact plotting labels such as ``"SRC"``, ``"M"``,
    ``"ML"``, ``"C"``, ``"G"``, ``"SL"``, ``"BS"``, ``"F"``, ``"TT"``,
    ``"L"``, ``"CRL"``, ``"CMP"``, ``"E"`` and ``"O"``.
    """
    beamline = _get_layout_beamline(beamline)

    positions = beamline.syspositions()
    n_oe = beamline.get_beamline_elements_number()

    if n_oe == 0:
        return {
            "x": np.array([0.0]),
            "y": np.array([0.0]),
            "z": np.array([0.0]),
            "elements": {
                "labels": ["Source"],
                "kinds": ["SRC"],
            },
            "meta": {
                "source": "shadow4",
                "n_oe": 0,
                "has_final_image": False,
            },
        }

    labels = ["Source"]
    kinds = ["SRC"]

    for i, element in enumerate(beamline.get_beamline_elements()):
        oe = element.get_optical_element()

        try:
            label = str(oe.get_name()).strip()
        except Exception:
            label = f"OE {i + 1}"

        labels.append(label if label else f"OE {i + 1}")
        kinds.append(_s4_element_kind(oe))

    x = np.asarray(positions["optical_axis_x"], dtype=float)
    y = np.asarray(positions["optical_axis_y"], dtype=float)
    z = np.asarray(positions["optical_axis_z"], dtype=float)

    mirr = np.asarray(positions["mirr"], dtype=float)
    star = np.asarray(positions["star"], dtype=float)

    last_mirr = mirr[:, -1]
    last_star = star[:, -1]

    append_final_image = not np.allclose(last_mirr, last_star)

    if append_final_image:
        labels.append("Final image")
        kinds.append("O")
    else:
        x = x[:-1]
        y = y[:-1]
        z = z[:-1]

    return {
        "x": x,
        "y": y,
        "z": z,
        "elements": {
            "labels": labels,
            "kinds": kinds,
        },
        "meta": {
            "source": "shadow4",
            "n_oe": n_oe,
            "has_final_image": append_final_image,
        },
    }


def layout_information(beamline: S4Beamline, *, verbose: bool = True) -> str:
    """
    Print SHADOW4 beamline distances, orientation angles, and deflection sums.

    Distances are measured along the optical axis from the source to each
    optical element position. SHADOW4 ``angle_azimuthal`` is reported as
    ``alpha`` and accumulated as ``sum alpha`` to track the current local
    vertical orientation. The incident grazing angle is computed as
    ``pi / 2 - angle_radial``.

    Parameters
    ----------
    beamline : shadow4.beamline.s4_beamline.S4Beamline
        SHADOW4 beamline to inspect. Accumulated beamlines generated from
        ``S4LightSourceFromBeamlines`` are resolved to their first child
        beamline before extracting layout information.
    verbose : bool, default True
        If True, print the formatted information table.

    Returns
    -------
    str
        Formatted information table.

    Raises
    ------
    ValueError
        If an accumulated beamline contains no child beamlines.

    Notes
    -----
    The signed deflection sums use ``pi - angle_radial - angle_radial_out``.
    This is zero for straight-through elements using the common SHADOW4
    coordinates ``angle_radial=0`` and ``angle_radial_out=pi``.
    """
    beamline = _get_layout_beamline(beamline)
    n_oe = beamline.get_beamline_elements_number()
    elements = beamline.get_beamline_elements()
    kinds = [
        _s4_element_kind(element.get_optical_element(), verbose=True)
        for element in elements
    ]

    lines = [">>>>> Beamline layout information:"]

    KIND_W = max([len("kind"), 24] + [len(kind) for kind in kinds])
    ORIENT_W = 3
    DIST_W = 17
    CUM_W = 17
    THETA_W = 12
    ALPHA_W = 12
    SUM_ALPHA_W = 15
    H_W = 16
    V_W = 16

    lines.append(
        f"{'OE':>{KIND_W}} "
        f"{'':^{ORIENT_W}} "
        f"{'dist f/ oe [m]':>{DIST_W}} "
        f"{'dist f/ src [m]':>{CUM_W}} "
        f"{'θ [°]':>{THETA_W}} "
        f"{'α [°]':>{ALPHA_W}} "
        f"{'Σ α [°]':>{SUM_ALPHA_W}} "
        f"{'Σ defl H [°]':>{H_W}} "
        f"{'Σ defl V [°]':>{V_W}}"
    )

    if n_oe == 0:
        text = "\n".join(lines)
        if verbose:
            print(text)
        return text

    positions = beamline.syspositions()
    axis = np.column_stack(
        (
            np.asarray(positions["optical_axis_x"], dtype=float),
            np.asarray(positions["optical_axis_y"], dtype=float),
            np.asarray(positions["optical_axis_z"], dtype=float),
        )
    )

    oe_axis = axis[: n_oe + 1]
    segment_lengths = np.linalg.norm(np.diff(oe_axis, axis=0), axis=1)
    source_distances = np.cumsum(segment_lengths)

    sum_defl_h = 0.0
    sum_defl_v = 0.0
    sum_alpha_rad = 0.0
    arrows = {"up": "↑", "left": "←", "right": "→", "down": "↓"}

    for i, element in enumerate(elements):
        oe = element.get_optical_element()
        coordinates = element.get_coordinates()

        alpha_rad = float(coordinates.angle_azimuthal())
        alpha_deg = np.degrees(alpha_rad)
        sum_alpha_rad += alpha_rad
        sum_alpha_deg = np.degrees(sum_alpha_rad)
        local_alpha = sum_alpha_rad % (2 * np.pi)

        if local_alpha < np.pi / 4 or local_alpha >= 7 * np.pi / 4:
            arrow = arrows["up"]
            axis_name = "V"
            sign = +1
        elif local_alpha < 3 * np.pi / 4:
            arrow = arrows["left"]
            axis_name = "H"
            sign = -1
        elif local_alpha < 5 * np.pi / 4:
            arrow = arrows["down"]
            axis_name = "V"
            sign = -1
        else:
            arrow = arrows["right"]
            axis_name = "H"
            sign = +1

        theta_grazing_deg = np.degrees(np.pi / 2 - float(coordinates.angle_radial()))
        deflection_deg = np.degrees(
            np.pi
            - float(coordinates.angle_radial())
            - float(coordinates.angle_radial_out())
        )

        if axis_name == "V":
            sum_defl_v += sign * deflection_deg
        else:
            sum_defl_h += sign * deflection_deg

        kind = kinds[i]
        d_prev = segment_lengths[i]
        d_cum = source_distances[i]

        lines.append(
            f"{kind:>{KIND_W}}:"
            f"{arrow:^{ORIENT_W}} "
            f"{_layout_display_value(d_prev):>{DIST_W}} "
            f"{_layout_display_value(d_cum):>{CUM_W}} "
            f"{_layout_display_value(theta_grazing_deg):>{THETA_W}} "
            f"{_layout_display_value(alpha_deg):>{ALPHA_W}} "
            f"{_layout_display_value(sum_alpha_deg):>{SUM_ALPHA_W}} "
            f"{_layout_display_value(sum_defl_h):>{H_W}} "
            f"{_layout_display_value(sum_defl_v):>{V_W}}"
        )

    text = "\n".join(lines)
    if verbose:
        print(text)
    return text


def throw(layout: dict) -> float:
    """
    Return the optical path length of the axial ray represented by a layout.

    Parameters
    ----------
    layout : dict
        Layout dictionary returned by ``s4_beamline_to_layout``.

    Returns
    -------
    float
        Optical path length in metres, excluding the optional final image
        point.

    Raises
    ------
    ValueError
        If ``layout["x"]``, ``layout["y"]`` and ``layout["z"]`` do not have
        the same shape.
    """
    x = np.asarray(layout["x"], dtype=float)
    y = np.asarray(layout["y"], dtype=float)
    z = np.asarray(layout["z"], dtype=float)

    if x.shape != y.shape or x.shape != z.shape:
        raise ValueError("layout x, y, and z arrays must have the same shape.")

    if x.size <= 1:
        return 0.0

    has_final_image = bool(layout.get("meta", {}).get("has_final_image", False))
    axis = np.column_stack((x, y, z))

    if has_final_image:
        axis = axis[:-1]

    if axis.shape[0] <= 1:
        return 0.0

    segments = np.diff(axis, axis=0)

    return float(np.sum(np.linalg.norm(segments, axis=1)))
