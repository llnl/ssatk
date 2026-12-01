"""Orbital insertion acceptance against two-body circular-orbit identities."""

import numpy as np
import pytest

from ssatk.constants import EARTH_MU, EARTH_RADIUS
from ssatk.launch.acceptance import (
    LaunchOrbitTarget,
    assess_orbit_insertion,
)
from ssatk.propagators_6dof import Spacecraft
from ssatk.satellites import SpacecraftBody


def _requirement(value, tolerance, unit):
    return {
        "value": value,
        "tolerance": tolerance,
        "unit": unit,
        "comparison": "within",
    }


def _target(radius, inclination):
    altitude = radius-EARTH_RADIUS
    return LaunchOrbitTarget(
        perigee_altitude_m=altitude,
        apogee_altitude_m=altitude,
        eccentricity=0.0,
        inclination_rad=inclination,
        tolerances={
            "perigee_altitude_m": 1e-5,
            "apogee_altitude_m": 1e-5,
            "eccentricity": 1e-14,
            "inclination_rad": 1e-14,
        },
    )


def test_insertion_assessment_matches_analytic_inclined_circular_orbit():
    """R1: circular two-body orbit yields exact apsides, e and inclination."""
    radius, inclination = EARTH_RADIUS+400000.0, 0.73
    speed = np.sqrt(EARTH_MU/radius)
    craft = Spacecraft(
        r=[radius, 0.0, 0.0],
        v=[0.0, speed*np.cos(inclination), speed*np.sin(inclination)],
        t=1.4e9,
        body=SpacecraftBody(name="acceptance reference", mass=10.0, inertia=np.eye(3)),
    )

    report = assess_orbit_insertion(craft, _target(radius, inclination))
    assert report["scope"] == "OSCULATING ORBIT INSERTION ONLY"
    assert report["status"] == "PASS"
    assert all(check["status"] == "PASS" for check in report["checks"])
    assert report["actual"]["perigee_altitude_m"] == pytest.approx(400000.0, abs=1e-5)
    assert report["actual"]["apogee_altitude_m"] == pytest.approx(400000.0, abs=1e-5)


def test_unbound_insertion_fails_instead_of_scoring_apsides():
    """R1: positive two-body energy is not reported as a bound orbit."""
    radius = EARTH_RADIUS+400000.0
    craft = Spacecraft(
        r=[radius, 0.0, 0.0],
        v=[0.0, 1.5*np.sqrt(2.0*EARTH_MU/radius), 0.0],
        body=SpacecraftBody(name="unbound reference", mass=10.0, inertia=np.eye(3)),
    )
    report = assess_orbit_insertion(craft, _target(radius, 0.0))
    assert report["status"] == "FAIL"
    bound_check = next(check for check in report["checks"] if check["metric"] == "bound_orbit")
    assert bound_check["status"] == "FAIL"
    assert bound_check["actual"]["specific_energy_m2_s2"] > 0.0


def test_bound_impact_orbit_fails_even_when_target_tolerance_contains_perigee():
    """R1: broad target tolerance cannot make an Earth-intersecting orbit pass."""
    perigee_radius = EARTH_RADIUS-10_000.0
    apogee_radius = EARTH_RADIUS+400_000.0
    semimajor_axis = 0.5*(perigee_radius+apogee_radius)
    speed_at_perigee = np.sqrt(
        EARTH_MU*(2.0/perigee_radius-1.0/semimajor_axis)
    )
    craft = Spacecraft(
        r=[perigee_radius, 0.0, 0.0],
        v=[0.0, speed_at_perigee, 0.0],
        t=1.4e9,
        body=SpacecraftBody(name="impacting ellipse", mass=10.0, inertia=np.eye(3)),
    )
    target = LaunchOrbitTarget(
        perigee_altitude_m=100_000.0,
        apogee_altitude_m=400_000.0,
        eccentricity=300_000.0/(2.0*EARTH_RADIUS+500_000.0),
        inclination_rad=0.0,
        tolerances={
            "perigee_altitude_m": 120_000.0,
            "apogee_altitude_m": 1.0,
            "eccentricity": 0.01,
            "inclination_rad": 1e-14,
        },
    )

    report = assess_orbit_insertion(craft, target)
    perigee_check = next(
        check for check in report["checks"]
        if check["metric"] == "perigee_altitude_m"
    )
    surface_check = next(
        check for check in report["checks"]
        if check["metric"] == "non_impacting_perigee"
    )
    consistency_check = next(
        check for check in report["checks"]
        if check["metric"] == "target_orbit_consistency"
    )
    assert perigee_check["status"] == "PASS"
    assert surface_check["status"] == "FAIL"
    assert consistency_check["status"] == "PASS"


def test_gto_contract_builds_transfer_orbit_without_geo_circularization_fields():
    """The launch-terminal GTO contract requires transfer apsides, not GEO burn."""
    contract = {
        "profile": "GTO",
        "requirements": {
            "target_gto_perigee_altitude": _requirement(
                200000.0, 10000.0, "m",
            ),
            "target_gto_apogee_altitude": _requirement(
                35786000.0, 25000.0, "m",
            ),
            "target_gto_inclination": _requirement(
                28.5, 0.05, "deg",
            ),
        },
    }

    target = LaunchOrbitTarget.from_contract(contract)

    expected_eccentricity = (
        35786000.0-200000.0
    )/(2.0*EARTH_RADIUS+35786000.0+200000.0)
    assert target.perigee_altitude_m == 200000.0
    assert target.apogee_altitude_m == 35786000.0
    assert target.inclination_rad == pytest.approx(np.deg2rad(28.5))
    assert target.eccentricity == pytest.approx(expected_eccentricity)
    assert target.tolerances["eccentricity"] > 0.0


def test_geo_contract_builds_final_circular_geo_target_separately_from_gto():
    contract = {
        "profile": "GEO",
        "requirements": {
            "target_geo_altitude": _requirement(35_786_000.0, 100.0, "m"),
            "target_geo_eccentricity": _requirement(0.0, 1e-4, "1"),
            "target_geo_inclination": _requirement(0.0, 1e-4, "deg"),
        },
    }

    target = LaunchOrbitTarget.from_contract(contract)

    assert target.perigee_altitude_m == target.apogee_altitude_m == 35_786_000.0
    assert target.eccentricity == 0.0
    assert target.inclination_rad == 0.0


def test_incompatible_apsis_and_eccentricity_targets_fail():
    """R1: orbit-shape tolerance intervals must admit a common ellipse."""
    radius = EARTH_RADIUS+400_000.0
    craft = Spacecraft(
        r=[radius, 0.0, 0.0],
        v=[0.0, np.sqrt(EARTH_MU/radius), 0.0],
        t=1.4e9,
        body=SpacecraftBody(name="inconsistent target reference", mass=10.0, inertia=np.eye(3)),
    )
    target = LaunchOrbitTarget(
        perigee_altitude_m=400_000.0,
        apogee_altitude_m=400_000.0,
        eccentricity=0.1,
        inclination_rad=0.0,
        tolerances={
            "perigee_altitude_m": 10.0,
            "apogee_altitude_m": 10.0,
            "eccentricity": 0.001,
            "inclination_rad": 1e-6,
        },
    )

    report = assess_orbit_insertion(craft, target)
    consistency_check = next(
        check for check in report["checks"]
        if check["metric"] == "target_orbit_consistency"
    )
    assert consistency_check["status"] == "FAIL"
    assert consistency_check["possible_eccentricity_from_apsides"] == pytest.approx(
        [0.0, 20.0/(2.0*EARTH_RADIUS+800_000.0)], abs=1e-15,
    )
    assert report["status"] == "FAIL"


def test_target_can_be_derived_from_declared_leo_contract_units():
    """Contract check: degree inclination and its tolerance convert to radians."""
    contract = {
        "profile": "LEO",
        "requirements": {
            "target_perigee_altitude": {
                "value": 400000.0, "unit": "m", "tolerance": 1000.0, "comparison": "within",
            },
            "target_apogee_altitude": {
                "value": 400000.0, "unit": "m", "tolerance": 2000.0, "comparison": "within",
            },
            "target_eccentricity": {
                "value": 0.0, "unit": "1", "tolerance": 0.01, "comparison": "within",
            },
            "target_inclination": {
                "value": 51.6, "unit": "deg", "tolerance": 0.1, "comparison": "within",
            },
        }
    }
    target = LaunchOrbitTarget.from_contract(contract)
    assert target.inclination_rad == pytest.approx(np.deg2rad(51.6), abs=1e-15)
    assert target.tolerances["inclination_rad"] == pytest.approx(np.deg2rad(0.1), abs=1e-15)
