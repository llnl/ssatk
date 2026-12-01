"""Mission-target checks for bound launch orbits."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import acos, pi

import numpy as np

from ..constants import EARTH_MU, EARTH_RADIUS

__all__ = [
    "LaunchOrbitTarget",
    "assess_orbit_insertion",
    "launch_target_from_contract",
]

_METRICS = (
    "perigee_altitude_m",
    "apogee_altitude_m",
    "eccentricity",
    "inclination_rad",
)


def _target_shape_consistency(target, reference_radius):
    """Check whether target apsis/eccentricity tolerance intervals overlap."""
    perigee_tolerance = target.tolerances["perigee_altitude_m"]
    apogee_tolerance = target.tolerances["apogee_altitude_m"]
    eccentricity_tolerance = target.tolerances["eccentricity"]
    perigee_min = max(0.0, target.perigee_altitude_m-perigee_tolerance)
    perigee_max = target.perigee_altitude_m+perigee_tolerance
    apogee_min = max(0.0, target.apogee_altitude_m-apogee_tolerance)
    apogee_max = target.apogee_altitude_m+apogee_tolerance
    eccentricity_min = max(0.0, target.eccentricity-eccentricity_tolerance)
    eccentricity_max = min(1.0, target.eccentricity+eccentricity_tolerance)
    if apogee_max < perigee_min:
        possible_eccentricity = None
        consistent = False
    else:
        minimum_eccentricity = (
            0.0 if apogee_min <= perigee_max
            else (apogee_min-perigee_max)
            / (2.0*reference_radius+apogee_min+perigee_max)
        )
        maximum_eccentricity = (
            (apogee_max-perigee_min)
            / (2.0*reference_radius+apogee_max+perigee_min)
        )
        possible_eccentricity = [
            float(minimum_eccentricity), float(maximum_eccentricity),
        ]
        consistent = (
            max(minimum_eccentricity, eccentricity_min)
            <= min(maximum_eccentricity, eccentricity_max)
        )
    return {
        "metric": "target_orbit_consistency",
        "status": "PASS" if consistent else "FAIL",
        "possible_eccentricity_from_apsides": possible_eccentricity,
        "allowed_eccentricity": [float(eccentricity_min), float(eccentricity_max)],
        "unit": "1",
        "reference_radius_m": float(reference_radius),
        "reason": (
            None if consistent
            else "perigee, apogee and eccentricity tolerance intervals admit no common ellipse"
        ),
    }


@dataclass(frozen=True)
class LaunchOrbitTarget:
    """Toleranced apsides, eccentricity and inclination for orbit shape.

    Perigee, apogee and eccentricity are linked constraints. This contract does
    not specify RAAN, argument of periapsis or orbital phase.
    """

    perigee_altitude_m: float
    apogee_altitude_m: float
    eccentricity: float
    inclination_rad: float
    tolerances: Mapping[str, float]

    def __post_init__(self):
        values = {}
        for key in _METRICS:
            raw = getattr(self, key)
            if isinstance(raw, bool):
                raise ValueError("orbit target values must be finite")
            try:
                values[key] = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError("orbit target values must be finite") from exc
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError("orbit target values must be finite")
        if (
            values["perigee_altitude_m"] < 0.0
            or values["apogee_altitude_m"] < values["perigee_altitude_m"]
            or not 0.0 <= values["eccentricity"] < 1.0
            or not 0.0 <= values["inclination_rad"] <= pi
        ):
            raise ValueError("orbit target must describe a non-impacting bound ellipse")
        for key, value in values.items():
            object.__setattr__(self, key, value)
        if not isinstance(self.tolerances, Mapping) or set(self.tolerances) != set(_METRICS):
            raise ValueError(f"tolerances must define exactly {', '.join(_METRICS)}")
        limits = {}
        for key in _METRICS:
            raw = self.tolerances[key]
            if isinstance(raw, bool):
                raise ValueError("orbit tolerances must be finite and nonnegative")
            try:
                limits[key] = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError("orbit tolerances must be finite and nonnegative") from exc
        if any(not np.isfinite(value) or value < 0.0 for value in limits.values()):
            raise ValueError("orbit tolerances must be finite and nonnegative")
        object.__setattr__(self, "tolerances", limits)

    @classmethod
    def from_contract(cls, contract):
        """Build a bound LEO or GTO injection target from a mission contract."""
        requirements = contract.get("requirements") if isinstance(contract, Mapping) else None
        if not isinstance(requirements, Mapping):
            raise ValueError("mission contract must contain a requirements object")
        profile = contract.get("profile")
        if profile == "LEO":
            names = {
                "target_perigee_altitude": ("perigee_altitude_m", "m", 1.0),
                "target_apogee_altitude": ("apogee_altitude_m", "m", 1.0),
                "target_eccentricity": ("eccentricity", "1", 1.0),
                "target_inclination": ("inclination_rad", "deg", pi / 180.0),
            }
        elif profile == "GTO":
            names = {
                "target_gto_perigee_altitude": ("perigee_altitude_m", "m", 1.0),
                "target_gto_apogee_altitude": ("apogee_altitude_m", "m", 1.0),
                "target_gto_inclination": ("inclination_rad", "deg", pi / 180.0),
            }
        elif profile == "GEO":
            names = {
                "target_geo_altitude": ("apogee_altitude_m", "m", 1.0),
                "target_geo_eccentricity": ("eccentricity", "1", 1.0),
                "target_geo_inclination": ("inclination_rad", "deg", pi / 180.0),
            }
        else:
            raise ValueError("mission profile must be 'LEO', 'GTO' or 'GEO'")
        values, tolerances = {}, {}
        for requirement_name, (metric, unit, scale) in names.items():
            requirement = requirements.get(requirement_name)
            if not isinstance(requirement, Mapping):
                raise ValueError(f"mission contract is missing {requirement_name}")
            if requirement.get("unit") != unit:
                raise ValueError(f"{requirement_name}.unit must be {unit!r}")
            if requirement.get("comparison") != "within":
                raise ValueError(f"{requirement_name}.comparison must be 'within'")
            raw_value, raw_tolerance = requirement.get("value"), requirement.get("tolerance")
            if isinstance(raw_value, bool) or isinstance(raw_tolerance, bool):
                raise ValueError(f"{requirement_name} needs finite value and nonnegative tolerance")
            try:
                value, tolerance = float(raw_value), float(raw_tolerance)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{requirement_name} needs finite value and nonnegative tolerance"
                ) from exc
            if not np.isfinite(value) or not np.isfinite(tolerance) or tolerance < 0.0:
                raise ValueError(f"{requirement_name} needs finite value and nonnegative tolerance")
            values[metric], tolerances[metric] = float(value)*scale, float(tolerance)*scale
        if profile == "GTO":
            perigee = values["perigee_altitude_m"]
            apogee = values["apogee_altitude_m"]
            if apogee < perigee:
                raise ValueError("GTO apogee altitude must be at least its perigee altitude")
            values["eccentricity"] = (
                (apogee-perigee)
                / (2.0*EARTH_RADIUS+apogee+perigee)
            )
            perigee_low = max(0.0, perigee-tolerances["perigee_altitude_m"])
            perigee_high = perigee+tolerances["perigee_altitude_m"]
            apogee_low = max(0.0, apogee-tolerances["apogee_altitude_m"])
            apogee_high = apogee+tolerances["apogee_altitude_m"]
            eccentricity_low = (
                max(0.0, (apogee_low-perigee_high)
                    /(2.0*EARTH_RADIUS+apogee_low+perigee_high))
                if apogee_low > perigee_high else 0.0
            )
            eccentricity_high = (
                (apogee_high-perigee_low)
                /(2.0*EARTH_RADIUS+apogee_high+perigee_low)
            )
            tolerances["eccentricity"] = max(
                values["eccentricity"]-eccentricity_low,
                eccentricity_high-values["eccentricity"],
            )
        elif profile == "GEO":
            values["perigee_altitude_m"] = values["apogee_altitude_m"]
            tolerances["perigee_altitude_m"] = tolerances["apogee_altitude_m"]
        return cls(**values, tolerances=tolerances)


def assess_orbit_insertion(
    state, target: LaunchOrbitTarget, *, mu=EARTH_MU, reference_radius=EARTH_RADIUS
):
    """Assess osculating orbit shape and reject perigees below the reference sphere.

    ``state`` is the accepted ``LaunchResult.state`` or a ``Spacecraft`` at
    engine cutoff. This does not assess launch loads, reserves, dispersions,
    measured-flight agreement or qualification.
    """
    spacecraft = (
        state if hasattr(state, "r") and hasattr(state, "v")
        else getattr(state, "state", None)
    )
    if not hasattr(spacecraft, "r") or not hasattr(spacecraft, "v"):
        raise TypeError("state must be a Spacecraft or LaunchResult")
    if not isinstance(target, LaunchOrbitTarget):
        raise TypeError("target must be a LaunchOrbitTarget")
    mu, reference_radius = float(mu), float(reference_radius)
    if (
        not np.isfinite(mu) or mu <= 0.0
        or not np.isfinite(reference_radius) or reference_radius <= 0.0
    ):
        raise ValueError("mu and reference_radius must be positive and finite")
    r, v = np.asarray(spacecraft.r, dtype=float), np.asarray(spacecraft.v, dtype=float)
    if (
        r.shape != (3,) or v.shape != (3,) or not np.isfinite([r, v]).all()
        or not np.isfinite(spacecraft.t)
    ):
        raise ValueError("insertion state and epoch must be finite GCRF values")
    radius = float(np.linalg.norm(r))
    if radius <= 0.0:
        raise ValueError("insertion position must be nonzero")

    angular_momentum = np.cross(r, v)
    h_norm = float(np.linalg.norm(angular_momentum))
    energy = float(0.5*np.dot(v, v)-mu/radius)
    eccentricity_vector = np.cross(v, angular_momentum)/mu-r/radius
    eccentricity = float(np.linalg.norm(eccentricity_vector))
    inclination = (
        0.0 if h_norm == 0.0
        else acos(float(np.clip(angular_momentum[2]/h_norm, -1.0, 1.0)))
    )
    bound = energy < 0.0 and eccentricity < 1.0 and h_norm > 0.0
    actual = {
        "eccentricity": eccentricity,
        "inclination_rad": inclination,
        "specific_energy_m2_s2": energy,
        "angular_momentum_gcrf_m2_s": angular_momentum.tolist(),
    }
    checks = [_target_shape_consistency(target, reference_radius)]
    if bound:
        semimajor_axis = -mu/(2.0*energy)
        actual.update(
            semimajor_axis_m=float(semimajor_axis),
            perigee_altitude_m=float(
                semimajor_axis*(1.0-eccentricity)-reference_radius
            ),
            apogee_altitude_m=float(
                semimajor_axis*(1.0+eccentricity)-reference_radius
            ),
        )
        checks.append({
            "metric": "non_impacting_perigee",
            "status": "PASS" if actual["perigee_altitude_m"] > 0.0 else "FAIL",
            "actual": actual["perigee_altitude_m"],
            "minimum": 0.0,
            "unit": "m",
            "reference": "spherical reference_radius",
        })
        for metric in _METRICS:
            value = actual[metric]
            target_value = getattr(target, metric)
            residual = value-target_value
            tolerance = target.tolerances[metric]
            checks.append({
                "metric": metric,
                "status": "PASS" if abs(residual) <= tolerance else "FAIL",
                "actual": value,
                "target": target_value,
                "residual": residual,
                "tolerance": tolerance,
                "unit": (
                    "m" if metric.endswith("_m")
                    else "rad" if metric.endswith("_rad") else "1"
                ),
            })
    else:
        checks.append({
            "metric": "bound_orbit",
            "status": "FAIL",
            "actual": {"specific_energy_m2_s2": energy, "eccentricity": eccentricity},
            "reason": "insertion state is not a nondegenerate bound two-body orbit",
        })
    return {
        "schema": "ssatk.launch_orbit_acceptance.v1",
        "scope": "OSCULATING ORBIT INSERTION ONLY",
        "status": (
            "PASS" if checks and all(check["status"] == "PASS" for check in checks)
            else "FAIL"
        ),
        "qualification_status": "NOT RUN",
        "epoch_gps_s": float(spacecraft.t),
        "mu_m3_s2": mu,
        "reference_radius_m": reference_radius,
        "actual": actual,
        "checks": checks,
        "not_assessed": [
            "launch loads and trajectory constraints",
            "remaining propellant acceptance",
            "targeting robustness and dispersions",
            "right ascension of ascending node, argument of periapsis and orbital phase",
            "measured-flight validation",
            "mission qualification",
        ],
    }


def launch_target_from_contract(contract):
    """Build a LEO, GTO or GEO target from a validated mission contract."""
    if not isinstance(contract, Mapping):
        raise ValueError("mission contract must be a mapping")
    if contract.get("profile") not in {"LEO", "GTO", "GEO"}:
        raise ValueError("mission profile must be LEO, GTO or GEO")
    return LaunchOrbitTarget.from_contract(contract)
