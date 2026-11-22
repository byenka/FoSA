"""Canonical retinal frame and the 14 soft anatomical zones (usulan3 sections 3.2-3.3).

Pixel coordinates are (x, y) = (column, row) with rows increasing downwards. They are
converted to Cartesian coordinates (y up) before any geometry, so that +y is superior
when the photograph is upright.

Canonical frame: origin at the fovea, +x towards the optic disc (nasal), unit length =
disc-fovea distance d_OF, +y superior for both eyes (left eyes are mirrored).

Invariance (Proposition P1, exact scope): canonical coordinates do not change under an
in-plane rotation with |angle| < 90 degrees, isotropic scaling, translation, or a
horizontal mirror of the photograph (which maps a right eye onto a left eye). A rotation
by 180 degrees is not covered: it is indistinguishable from an upside-down fellow eye, so
the laterality step cannot resolve it. Real fundus photographs are not upside down.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

D_NOM_MM = 4.5                      # nominal disc-fovea distance; sensitivity +-20%
ETDRS_RADII_MM = (0.5, 1.5, 3.0)    # central subfield, inner ring, outer ring radii
PERIPH_OUTER = 1.5                  # outer bound (d_OF units) used only for zone areas
PERIPAPILLARY_FACTOR = 3.0          # within 1 disc diameter of the disc margin = 3 r_OD

ZONE_NAMES = (
    "C",                                  # Z1  central subfield
    "IS", "IN", "II", "IT",               # Z2-Z5 inner ring S, N, I, T
    "OS", "ON", "OI", "OT",               # Z6-Z9 outer ring S, N, I, T
    "P_SN", "P_ST", "P_IN", "P_IT",       # Z10-Z13 peripheral quadrants
    "PP",                                 # Z14 peripapillary (NVD region)
)
NUM_ZONES = len(ZONE_NAMES)

_SECTOR_CENTRES = (np.pi / 2, 0.0, -np.pi / 2, np.pi)                        # S, N, I, T
_QUADRANT_CENTRES = (np.pi / 4, 3 * np.pi / 4, -np.pi / 4, -3 * np.pi / 4)   # SN, ST, IN, IT
_HALF_WIDTH = np.pi / 4


@dataclass(frozen=True)
class Landmarks:
    """Optic disc centre, optic disc radius and fovea, all in pixels (x=col, y=row)."""

    od_xy: tuple[float, float]
    od_radius: float
    fovea_xy: tuple[float, float]


@dataclass(frozen=True)
class FrameTransform:
    origin: np.ndarray   # fovea, Cartesian pixels
    rot: np.ndarray      # 2x2: Cartesian pixel offsets -> canonical axes (mirror included)
    d_of: float          # disc-fovea distance in pixels
    mirrored: bool

    def apply(self, xy_px) -> np.ndarray:
        """Pixel points (..., 2) -> canonical coordinates in d_OF units."""
        return ((to_cartesian(xy_px) - self.origin) @ self.rot.T) / self.d_of

    def apply_vectors(self, v_px) -> np.ndarray:
        """Pixel direction vectors (..., 2) -> canonical directions (no scaling)."""
        return to_cartesian(v_px) @ self.rot.T

    def inverse(self, q) -> np.ndarray:
        """Canonical coordinates (..., 2) -> pixel (x=col, y=row). Used for overlays."""
        return to_cartesian(np.asarray(q, dtype=np.float64) * self.d_of @ self.rot + self.origin)


def to_cartesian(xy_px) -> np.ndarray:
    xy = np.array(xy_px, dtype=np.float64, copy=True)
    xy[..., 1] = -xy[..., 1]
    return xy


def frame_from_landmarks(lm: Landmarks) -> FrameTransform:
    f = to_cartesian(lm.fovea_xy)
    o = to_cartesian(lm.od_xy)
    u = o - f
    d = float(np.hypot(u[0], u[1]))
    if d < 1e-6:
        raise ValueError("optic disc and fovea coincide; cannot define the retinal frame")
    psi = np.arctan2(u[1], u[0])
    c, s = np.cos(-psi), np.sin(-psi)
    rot = np.array([[c, -s], [s, c]])
    mirrored = bool(u[0] < 0)
    if mirrored:
        rot = np.diag([1.0, -1.0]) @ rot
    return FrameTransform(origin=f, rot=rot, d_of=d, mirrored=mirrored)


def polar(q) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(q, dtype=np.float64)
    return np.hypot(q[..., 0], q[..., 1]), np.arctan2(q[..., 1], q[..., 0])


def etdrs_radii(d_nom_mm: float = D_NOM_MM) -> tuple[float, float, float]:
    return tuple(r / d_nom_mm for r in ETDRS_RADII_MM)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def zone_membership(q, q_od, od_radius: float, d_nom_mm: float = D_NOM_MM,
                    tau_r: float = 0.02, tau_phi: float = 0.05) -> np.ndarray:
    """Soft membership of canonical points q (N, 2) in the 14 zones -> (N, 14) in [0, 1].

    od_radius and q_od are in canonical units. Z14 (peripapillary) may overlap other zones.
    """
    q = np.atleast_2d(np.asarray(q, dtype=np.float64))
    rho, phi = polar(q)
    r1, r2, r3 = etdrs_radii(d_nom_mm)

    def inside(r):
        return _sig((r - rho) / tau_r)

    def outside(r):
        return _sig((rho - r) / tau_r)

    def angular(centre):
        return _sig((np.cos(phi - centre) - np.cos(_HALF_WIDTH)) / tau_phi)

    w = np.empty((q.shape[0], NUM_ZONES))
    w[:, 0] = inside(r1)
    inner, outer, periph = outside(r1) * inside(r2), outside(r2) * inside(r3), outside(r3)
    for k, c in enumerate(_SECTOR_CENTRES):
        a = angular(c)
        w[:, 1 + k] = inner * a
        w[:, 5 + k] = outer * a
    for k, c in enumerate(_QUADRANT_CENTRES):
        w[:, 9 + k] = periph * angular(c)
    dist_od = np.hypot(q[:, 0] - q_od[0], q[:, 1] - q_od[1])
    w[:, 13] = _sig((PERIPAPILLARY_FACTOR * od_radius - dist_od) / tau_r)
    return w


def zone_areas(od_radius: float, d_nom_mm: float = D_NOM_MM) -> np.ndarray:
    """Nominal zone areas in canonical units^2 (peripheral zones bounded at PERIPH_OUTER)."""
    r1, r2, r3 = etdrs_radii(d_nom_mm)
    a = np.empty(NUM_ZONES)
    a[0] = np.pi * r1 ** 2
    a[1:5] = np.pi * (r2 ** 2 - r1 ** 2) / 4
    a[5:9] = np.pi * (r3 ** 2 - r2 ** 2) / 4
    a[9:13] = np.pi * (PERIPH_OUTER ** 2 - r3 ** 2) / 4
    a[13] = np.pi * (PERIPAPILLARY_FACTOR * od_radius) ** 2
    return a
