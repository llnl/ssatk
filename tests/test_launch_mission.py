"""Mission runner composes finite launch phases with orbit acceptance."""

import json
import numpy as np
import pytest

from ssatk.constants import EARTH_MU, EARTH_RADIUS
from ssatk.launch import LaunchOrbitTarget, LaunchPhase, run_launch_mission
from ssatk.propagators_6dof import Spacecraft
from ssatk.satellites import SpacecraftBody


def test_mission_runner_matches_analytic_circular_orbit_and_keeps_scope_explicit():
    """R1: two-body circular state remains accepted after a finite coast arc."""
    radius, inclination = EARTH_RADIUS+400000.0, 0.6
    speed = np.sqrt(EARTH_MU/radius)
    craft = Spacecraft(
        r=[radius, 0.0, 0.0],
        v=[0.0, speed*np.cos(inclination), speed*np.sin(inclination)],
        t=1.4e9,
        body=SpacecraftBody(name="synthetic mission body", mass=10.0, inertia=np.eye(3)),
    )
    target = LaunchOrbitTarget(
        perigee_altitude_m=400000.0,
        apogee_altitude_m=400000.0,
        eccentricity=0.0,
        inclination_rad=inclination,
        tolerances={
            "perigee_altitude_m": 1e-4,
            "apogee_altitude_m": 1e-4,
            "eccentricity": 1e-12,
            "inclination_rad": 1e-12,
        },
    )

    result = run_launch_mission(
        craft,
        [craft.t, craft.t+600.0],
        [LaunchPhase("mission coast")],
        initial_phase="mission coast",
        ground_condition=lambda t, y: np.linalg.norm(y[:3])-EARTH_RADIUS,
        target=target,
        mission_id="synthetic circular-orbit composition test",
        source_references=("analytic two-body circular orbit",),
        mu=EARTH_MU,
        rtol=1e-12,
        atol=1e-9,
        max_step=2.0,
    )

    assert result.report["schema"] == "ssatk.launch_mission_result.v1"
    assert result.report["status"] == "PASS"
    assert result.report["qualification_status"] == "NOT RUN"
    assert result.report["measurement_validation_status"] == "UNAVAILABLE"
    assert result.report["final_phase"] == "mission coast"
    assert result.report["final_epoch_gps_s"] == craft.t+600.0
    assert result.report["initial_state"]["position_gcrf_m"] == craft.r.tolist()
    assert result.report["initial_state"]["body"]["current_mass_kg"] == pytest.approx(craft.mass)
    assert result.report["final_state"]["epoch_gps_s"] == craft.t+600.0
    assert all(check["status"] == "PASS"
               for check in result.report["insertion_acceptance"]["checks"])
    json.dumps(result.report, allow_nan=False)
