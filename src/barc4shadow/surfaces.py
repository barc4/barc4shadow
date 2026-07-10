"""
Conic meridional mirror surfaces.

The coordinate convention follows Sanchez del Rio and Goldberg
(arXiv:2406.04079):

    x : sagittal coordinate
    y : meridional/tangential coordinate, along the mirror
    z : surface height, normal to the tangent plane at the mirror centre

For the 1D profiles returned here, x = 0 and the sampled profile is z(y).
All distances are in metres and all angles are in radians.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

INF_DISTANCE = 1e23


_CONIC_KEYS = ("cxx", "cyy", "czz", "cxy", "cyz", "cxz", "cx", "cy", "cz", "c0")


def _zero_conic(kind: str) -> dict:
    conic = {key: 0.0 for key in _CONIC_KEYS}
    conic["type"] = kind
    return conic


def _validate_theta_l_n(theta: float, L: float, n: int) -> tuple[float, float, int]:
    if theta is None or L is None:
        raise ValueError("theta and L must be specified.")

    theta = float(theta)
    L = float(L)
    n = int(n)

    if L <= 0:
        raise ValueError("L must be positive.")
    if n < 3:
        raise ValueError("n must be >= 3.")

    return theta, L, n


def _profile_from_conic(conic: dict, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve F(0, y, z) = 0 and return z(y), dz/dy.

    The root continuously connected to z=0 at y=0 is selected by choosing
    the solution with the smallest absolute height at each y.
    """

    cyy = conic["cyy"]
    czz = conic["czz"]
    cyz = conic["cyz"]
    cy = conic["cy"]
    cz = conic["cz"]
    c0 = conic["c0"]

    A = np.full_like(y, czz, dtype=float)
    B = cyz * y + cz
    C = cyy * y**2 + cy * y + c0

    z = np.empty_like(y, dtype=float)

    quadratic = np.abs(A) > 0.0
    linear = ~quadratic

    if np.any(quadratic):
        Aq = A[quadratic]
        Bq = B[quadratic]
        Cq = C[quadratic]
        disc = Bq**2 - 4.0 * Aq * Cq

        if np.any(disc < -1e-12):
            raise ValueError("Conic profile has no real z root for some y values.")

        disc = np.maximum(disc, 0.0)
        sqrt_disc = np.sqrt(disc)
        z1 = (-Bq + sqrt_disc) / (2.0 * Aq)
        z2 = (-Bq - sqrt_disc) / (2.0 * Aq)
        z[quadratic] = np.where(np.abs(z1) <= np.abs(z2), z1, z2)

    if np.any(linear):
        Bl = B[linear]
        Cl = C[linear]
        if np.any(np.abs(Bl) == 0.0):
            raise ValueError("Degenerate conic: cannot solve for z.")
        z[linear] = -Cl / Bl

    dFdy = 2.0 * cyy * y + cyz * z + cy
    dFdz = 2.0 * czz * z + cyz * y + cz

    if np.any(np.abs(dFdz) == 0.0):
        raise ValueError("Degenerate conic: vertical tangent in z(y).")

    dzdy = -dFdy / dFdz
    return z, dzdy


def _source_and_image(p: float, q: float, theta: float) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    c = np.cos(theta)
    s = np.sin(theta)

    source = None if p >= 0.5 * INF_DISTANCE else (-p * c, p * s)
    image = None if q >= 0.5 * INF_DISTANCE else (q * c, q * s)

    return source, image


def _incidence_from_source(y: np.ndarray, z: np.ndarray, dzdy: np.ndarray, source: tuple[float, float] | None, theta: float) -> np.ndarray:
    slope_angle = np.arctan(dzdy)

    if source is None:
        ray_angle = np.full_like(y, theta, dtype=float)
    else:
        sy, sz = source
        ray_angle = np.arctan2(z - sz, y - sy)

    theta_local = np.abs(ray_angle - slope_angle)

    theta_local = np.mod(theta_local, np.pi)
    theta_local = np.minimum(theta_local, np.pi - theta_local)

    if abs(theta_local[len(theta_local) // 2] - theta) > abs((np.pi / 2 - theta_local[len(theta_local) // 2]) - theta):
        theta_local = np.pi / 2 - theta_local

    return np.abs(theta_local)


def _assemble_output(
    *,
    kind: str,
    conic: dict,
    y: np.ndarray,
    z: np.ndarray,
    dzdy: np.ndarray,
    p: float,
    q: float,
    theta: float,
    L: float,
    parameters: dict | None = None,
) -> dict:
    slope_angle = np.arctan(dzdy)
    source, image = _source_and_image(p, q, theta)

    if source is None:
        p_local = np.full_like(y, p, dtype=float)
    else:
        sy, sz = source
        p_local = np.hypot(y - sy, z - sz)

    if image is None:
        q_local = np.full_like(y, q, dtype=float)
    else:
        iy, iz = image
        q_local = np.hypot(y - iy, z - iz)

    theta_local = _incidence_from_source(y, z, dzdy, source, theta)
    sin_theta_local = np.sin(theta_local)

    c = np.cos(theta)
    s = np.sin(theta)

    # Laboratory-like meridional coordinate. The local mirror centre is p from the source.
    y_lab = p + y * c - z * s if p < 0.5 * INF_DISTANCE else y * c - z * s
    z_lab = y * s + z * c

    return {
        "local": {
            "y": y,
            "z": z,
            "dzdy": dzdy,
            "slope_angle": slope_angle,
        },
        "lab": {
            "y": y_lab,
            "z": z_lab,
        },
        "distances": {
            "p": p_local,
            "q": q_local,
            "optical_path": p_local + q_local,
        },
        "incidence": {
            "theta": theta_local,
            "sin_theta": sin_theta_local,
        },
        "conic": conic,
        "parameters": {} if parameters is None else parameters,
        "design": {
            "type": kind,
            "p": p,
            "q": q,
            "theta": theta,
            "L": L,
        },
    }


def plane(p: float, theta: float, L: float, n: int = 1001) -> dict:
    """
    Meridional plane mirror profile.

    The conic is represented as -z = 0, i.e. cz = -1.
    """
    theta, L, n = _validate_theta_l_n(theta, L, n)
    p = float(p)
    q = INF_DISTANCE

    conic = _zero_conic("plane")
    conic["cz"] = -1.0

    y = np.linspace(-L / 2.0, L / 2.0, n)
    z, dzdy = _profile_from_conic(conic, y)

    return _assemble_output(
        kind="plane",
        conic=conic,
        y=y,
        z=z,
        dzdy=dzdy,
        p=p,
        q=q,
        theta=theta,
        L=L,
        parameters={"q_effective": q},
    )


def parabola(p: float | None = None, q: float | None = None, theta: float | None = None, L: float | None = None, n: int = 1001) -> dict:
    """
    Meridional parabolic mirror profile.

    Pass exactly one of p or q.
    If p is given, the mirror collimates a point source.
    If q is given, the mirror focuses a collimated beam.
    """
    if (p is None) == (q is None):
        raise ValueError("Pass exactly one of p or q.")

    theta, L, n = _validate_theta_l_n(theta, L, n)
    s = np.sin(theta)
    c = np.cos(theta)

    conic = _zero_conic("parabola")
    conic["cxx"] = 1.0
    conic["cyy"] = s**2
    conic["czz"] = c**2

    if p is not None:
        p_design = float(p)
        q_design = INF_DISTANCE
        mode = "collimating"
        ap = p_design * s**2
        conic["cyz"] = -2.0 * s * c
        conic["cz"] = -4.0 * p_design * s
    else:
        p_design = INF_DISTANCE
        q_design = float(q)
        mode = "focusing"
        ap = q_design * s**2
        conic["cyz"] = 2.0 * s * c
        conic["cz"] = -4.0 * q_design * s

    y = np.linspace(-L / 2.0, L / 2.0, n)
    z, dzdy = _profile_from_conic(conic, y)

    return _assemble_output(
        kind="parabola",
        conic=conic,
        y=y,
        z=z,
        dzdy=dzdy,
        p=p_design,
        q=q_design,
        theta=theta,
        L=L,
        parameters={"mode": mode, "ap": ap},
    )


def ellipse(p: float, q: float, theta: float, L: float, n: int = 1001) -> dict:
    """
    Meridional ellipsoidal mirror profile.

    p, q and theta define a point-to-point focusing ellipsoid.
    """
    theta, L, n = _validate_theta_l_n(theta, L, n)
    p = float(p)
    q = float(q)

    if p <= 0 or q <= 0:
        raise ValueError("p and q must be positive.")

    s = np.sin(theta)

    ae = 0.5 * (p + q)
    be = np.sqrt(p * q) * s
    ce2 = ae**2 - be**2

    if ce2 <= 0:
        raise ValueError("Invalid ellipse parameters: ae**2 - be**2 must be positive.")

    ce = np.sqrt(ce2)
    yc = (p**2 - q**2) / (4.0 * ce)
    zc = -p * q * np.sin(2.0 * theta) / (2.0 * ce)

    Ny = -2.0 * yc / ae**2
    Nz = -2.0 * zc / be**2
    norm = np.hypot(Ny, Nz)
    ny = Ny / norm
    nz = Nz / norm

    ratio = be**2 / ae**2

    conic = _zero_conic("ellipse")
    conic["cxx"] = 1.0
    conic["cyy"] = ny**2 + ratio * nz**2
    conic["czz"] = nz**2 + ratio * ny**2
    conic["cyz"] = -2.0 * ny * nz * (1.0 - ratio)
    conic["cz"] = 2.0 * (nz * zc + ratio * ny * yc)

    y = np.linspace(-L / 2.0, L / 2.0, n)
    z, dzdy = _profile_from_conic(conic, y)

    return _assemble_output(
        kind="ellipse",
        conic=conic,
        y=y,
        z=z,
        dzdy=dzdy,
        p=p,
        q=q,
        theta=theta,
        L=L,
        parameters={
            "a": ae,
            "b": be,
            "c": ce,
            "eccentricity": ce / ae,
            "yc": yc,
            "zc": zc,
            "normal": (0.0, ny, nz),
        },
    )


def hyperbola(p: float, q: float, theta: float, L: float, n: int = 1001) -> dict:
    """
    Meridional hyperboloidal mirror profile.

    p, q and theta define the hyperbola. The implementation branches
    automatically for p > q and q > p.
    """
    theta, L, n = _validate_theta_l_n(theta, L, n)
    p = float(p)
    q = float(q)

    if p <= 0 or q <= 0:
        raise ValueError("p and q must be positive.")
    if np.isclose(p, q):
        raise ValueError("Hyperbolic mirror requires p != q.")

    ah = 0.5 * abs(p - q)
    ch = 0.5 * np.sqrt(p**2 + q**2 - 2.0 * p * q * np.cos(2.0 * theta))
    bh2 = ch**2 - ah**2

    if bh2 <= 0:
        raise ValueError("Invalid hyperbola parameters: ch**2 - ah**2 must be positive.")

    bh = np.sqrt(bh2)
    yc = (p**2 - q**2) / (4.0 * ch)
    root_arg = (yc / ah) ** 2 - 1.0

    if root_arg < -1e-12:
        raise ValueError("Invalid hyperbola centre: (yc / ah)**2 - 1 must be non-negative.")

    zc = bh * np.sqrt(max(root_arg, 0.0))

    if p > q:
        branch = "large_p"
        Ny = -2.0 * yc / ah**2
        Nz = 2.0 * zc / bh**2
    else:
        branch = "large_q"
        Ny = 2.0 * yc / ah**2
        Nz = -2.0 * zc / bh**2

    norm = np.hypot(Ny, Nz)
    ny = Ny / norm
    nz = Nz / norm

    ratio = bh**2 / ah**2

    conic = _zero_conic("hyperbola")
    conic["cxx"] = 1.0
    conic["cyy"] = ny**2 - ratio * nz**2
    conic["czz"] = nz**2 - ratio * ny**2
    conic["cyz"] = -2.0 * ny * nz * (1.0 + ratio)
    conic["cz"] = 2.0 * (nz * zc - ratio * ny * yc)

    y = np.linspace(-L / 2.0, L / 2.0, n)
    z, dzdy = _profile_from_conic(conic, y)

    return _assemble_output(
        kind="hyperbola",
        conic=conic,
        y=y,
        z=z,
        dzdy=dzdy,
        p=p,
        q=q,
        theta=theta,
        L=L,
        parameters={
            "branch": branch,
            "a": ah,
            "b": bh,
            "c": ch,
            "yc": yc,
            "zc": zc,
            "normal": (0.0, ny, nz),
        },
    )


def evaluate_conic(conic: dict, x: float | np.ndarray, y: float | np.ndarray, z: float | np.ndarray) -> np.ndarray:
    """Evaluate F(x, y, z) for a conic coefficient dictionary."""
    return (
        conic["cxx"] * np.asarray(x) ** 2
        + conic["cyy"] * np.asarray(y) ** 2
        + conic["czz"] * np.asarray(z) ** 2
        + conic["cxy"] * np.asarray(x) * np.asarray(y)
        + conic["cyz"] * np.asarray(y) * np.asarray(z)
        + conic["cxz"] * np.asarray(x) * np.asarray(z)
        + conic["cx"] * np.asarray(x)
        + conic["cy"] * np.asarray(y)
        + conic["cz"] * np.asarray(z)
        + conic["c0"]
    )


def local_curvature(
    y,
    z,
    *,
    smooth=False,
    window_length=31,
    polyorder=3,
    edge_order=2,
):
    """
    Return local signed curvature kappa(y) and radius of curvature R(y).

    Parameters
    ----------
    y, z : array_like
        1D arrays describing the meridional surface profile z(y).
    smooth : bool, default False
        If True, apply Savitzky-Golay smoothing before differentiating.
    window_length : int, default 31
        Window length for Savitzky-Golay filter. Must be odd.
    polyorder : int, default 3
        Polynomial order for Savitzky-Golay filter.
    edge_order : int, default 2
        Edge order passed to numpy.gradient.

    Returns
    -------
    kappa : ndarray
        Signed curvature [1 / y-unit].
    R : ndarray
        Signed radius of curvature [y-unit].
    """
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    if y.ndim != 1 or z.ndim != 1:
        raise ValueError("y and z must be 1D arrays.")
    if y.size != z.size:
        raise ValueError("y and z must have the same length.")

    if smooth:
        z = savgol_filter(
            z,
            window_length=window_length,
            polyorder=polyorder,
            mode="interp",
        )

    dzdy = np.gradient(z, y, edge_order=edge_order)
    d2zdy2 = np.gradient(dzdy, y, edge_order=edge_order)

    kappa = d2zdy2 / (1.0 + dzdy**2) ** 1.5

    R = np.full_like(kappa, np.inf)
    mask = np.abs(kappa) > 0.0
    R[mask] = 1.0 / kappa[mask]

    return kappa, R


def round_to_upper_10mm(length: float) -> float:
    """
    Round a length in metres up to the next multiple of 10 mm.

    Examples
    --------
    >>> round_to_upper_10mm(0.173)
    0.18
    >>> round_to_upper_10mm(0.180)
    0.18
    >>> round_to_upper_10mm(0.181)
    0.19
    """
    return np.ceil(float(length) * 100.0) / 100.0


