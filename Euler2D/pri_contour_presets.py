"""Fixed Riemann contour limits at t=0.25 for primitive 2D Euler comparison plots."""

from __future__ import annotations

import math

LEGACY_PRI_TIME = 0.25
LEGACY_PRI_RIEMANN_IDS = {
    "riemann_01": "riemann_01",
    "riemann_02": "riemann_03",
    "riemann_03": "riemann_04",
    "riemann_04": "riemann_05",
}

LEGACY_PRI_CONTOUR_LIMITS = {
    "riemann_01": {
        "rho": (0.0808444635987, 1.25547028183),
        "u": (-1.02455022998, 0.933737256718),
        "v": (-0.991599616633, 0.179188655505),
        "p": (0.0732103963039, 1.01917299943),
    },
    "riemann_02": {
        "rho": (0.178242467710, 2.23153351823),
        "u": (-0.997788209655, 0.387263770353),
        "v": (-0.866231173815, 0.363853548278),
        "p": (0.116881942894, 1.00667943620),
    },
    "riemann_03": {
        "rho": (0.0348867530427, 2.40176029667),
        "u": (-0.637676502352, 1.12939334786),
        "v": (-0.635920253535, 0.982973722300),
        "p": (0.110672460980, 1.08420820781),
    },
    "riemann_04": {
        "rho": (0.499430809013, 2.08109375255),
        "u": (-0.796296090863, 1.08513176162),
        "v": (-0.962796222687, 1.23370115516),
        "p": (0.350065927190, 2.22997504695),
    },
}


def legacy_pri_contour_limits(demo: str, final_time: float) -> dict[str, tuple[float, float]] | None:
    """Return the old physical-time ranges only for the t=0.25 snapshot."""
    if not math.isfinite(final_time) or abs(final_time - LEGACY_PRI_TIME) > 1e-10:
        return None
    limits = LEGACY_PRI_CONTOUR_LIMITS.get(demo)
    return dict(limits) if limits is not None else None
