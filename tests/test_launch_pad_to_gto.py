"""Synthetic ground-to-GTO injection against transfer and conservation references."""

import numpy as np
import pytest

from demos.launch.demo_launch_pad_to_gto import (
    CONFIGURATION,
    hohmann_injection_reference,
    run_mission,
)
from ssatk.constants import EARTH_MU, EARTH_RADIUS, STANDARD_GRAVITY


@pytest.fixture(scope="module")
def mission():
    return run_mission(max_step=10.0, output_step=60.0)


def test_hohmann_injection_velocity_matches_vis_viva_reference():
    """Circular parking to GTO perigee speed: closed form, 1e-10 m/s."""
    rp = EARTH_RADIUS + CONFIGURATION["gto_perigee_altitude_m"]
    ra = EARTH_RADIUS + CONFIGURATION["gto_apogee_altitude_m"]
    reference = hohmann_injection_reference(rp, ra)
    expected_transfer_speed = np.sqrt(
        EARTH_MU * (2.0 / rp - 2.0 / (rp + ra))
    )
    expected_parking_speed = np.sqrt(EARTH_MU / rp)
    assert reference["injection_speed_m_s"] == pytest.approx(
        expected_transfer_speed, abs=1e-10
    )
    assert reference["parking_circular_speed_m_s"] == pytest.approx(
        expected_parking_speed, abs=1e-10
    )
    assert reference["injection_delta_v_m_s"] == pytest.approx(
        expected_transfer_speed - expected_parking_speed, abs=1e-9
    )
    assert reference["ssatk_transfer_injection_speed_m_s"] == pytest.approx(
        expected_transfer_speed, abs=1e-9
    )


def test_cutoff_is_accepted_in_gto_after_parking_coast_and_restart(mission):
    """Apsis shape, named phase order and one unpowered parking revolution."""
    assert mission["status"] == "PASS"
    assert mission["final_phase"] == "injected_at_gto_cutoff"
    assert mission["termination"] == "terminal_at_injection_cutoff"
    assert mission["timing"]["event"] == "gto_injection_cutoff"
    assert mission["timing"]["elapsed_s"] == pytest.approx(
        mission["cutoff_elapsed_s"], abs=1e-9,
    )
    assert "treated as nominal liftoff" in mission["timing"]["origin"]
    assert mission["timing"]["timing_uncertainty"] == (
        "UNAVAILABLE; synthetic inputs are not calibrated"
    )
    assert mission["event_sequence"] == [
        "lower_cutoff",
        "lower_stage_separation",
        "parking_orbit_insertion",
        "upper_stage_restart",
        "gto_injection_cutoff",
        "terminal_at_injection_cutoff",
    ]
    phases = {
        phase["name"]: phase for phase in mission["phase_configuration"]
    }
    assert phases["parking_orbit_coast"]["models"] == []
    assert phases["gto_injection_burn"]["events"] == ["gto_injection_cutoff"]
    assert mission["phase_sequence"][0] == "lower_ascent"
    assert "parking_orbit_coast" in mission["phase_sequence"]
    assert mission["phase_sequence"][-1] == "injected_at_gto_cutoff"

    coast = mission["parking_orbit"]["coast_duration_s"]
    radius = EARTH_RADIUS + CONFIGURATION["parking_altitude_m"]
    circular_period = 2.0 * np.pi * np.sqrt(radius**3 / EARTH_MU)
    assert coast == pytest.approx(circular_period, rel=2e-3)

    actual = mission["insertion_acceptance"]["actual"]
    assert actual["perigee_altitude_m"] == pytest.approx(
        CONFIGURATION["gto_perigee_altitude_m"],
        abs=CONFIGURATION["perigee_tolerance_m"],
    )
    assert actual["apogee_altitude_m"] == pytest.approx(
        CONFIGURATION["gto_apogee_altitude_m"],
        abs=CONFIGURATION["apogee_tolerance_m"],
    )
    expected_eccentricity = (
        CONFIGURATION["gto_apogee_altitude_m"]
        - CONFIGURATION["gto_perigee_altitude_m"]
    ) / (
        2.0 * EARTH_RADIUS
        + CONFIGURATION["gto_apogee_altitude_m"]
        + CONFIGURATION["gto_perigee_altitude_m"]
    )
    assert actual["eccentricity"] == pytest.approx(
        expected_eccentricity,
        abs=CONFIGURATION["eccentricity_tolerance"],
    )
    assert all(
        check["status"] == "PASS"
        for check in mission["insertion_acceptance"]["checks"]
    )

    cutoff = next(
        event for event in mission["events"]
        if event["event"] == "gto_injection_cutoff"
    )
    assert cutoff["time_gps_s"] == pytest.approx(
        mission["final_state"]["epoch_gps_s"], abs=1e-7
    )
    np.testing.assert_array_equal(
        cutoff["post_state"]["position_gcrf_m"],
        mission["final_state"]["position_gcrf_m"],
    )
    np.testing.assert_array_equal(
        cutoff["post_state"]["velocity_gcrf_m_s"],
        mission["final_state"]["velocity_gcrf_m_s"],
    )
    assert "no transfer coast to apogee" in mission["terminal_boundary"]


def test_stage_separation_and_upper_propellant_mass_conservation(mission):
    """Stage ledger residuals: 1e-8 kg; upper propellant balance: 1e-5 kg."""
    separation = next(
        event for event in mission["events"]
        if event["event"] == "lower_stage_separation"
    )
    residuals = separation["conservation"]["residuals"]
    assert abs(residuals["mass_kg"]) < 1e-8
    assert np.max(np.abs(residuals["linear_momentum_kg_m_s"])) < 1e-6
    assert np.max(np.abs(residuals["angular_momentum_kg_m2_s"])) < 1e-6
    assert separation["pre_state"]["mass_kg"] == pytest.approx(
        separation["post_state"]["mass_kg"]
        + sum(child["mass_kg"] for child in separation["children"]),
        abs=1e-8,
    )

    # Commanded cutoff leaves lower_reserve_s of constant-Isp flow. The runner
    # accepts a root within 8 ulp of the GPS epoch (1.9e-6 s at 1.27e9 s), which
    # is 1.8e-3 kg at 935 kg/s; allow 1e-2 kg.
    lower_tank = separation["children"][0]["tanks"][0]
    expected_lower_reserve = (CONFIGURATION["lower_reserve_s"] * CONFIGURATION["lower_thrust_n"]
                              / (CONFIGURATION["lower_isp_s"] * STANDARD_GRAVITY))
    assert lower_tank["propellant_kg"] == pytest.approx(expected_lower_reserve, abs=1e-2)

    upper_tank = next(
        tank for tank in mission["final_state"]["body"]["tanks"]
        if tank["name"] == "synthetic upper propellant"
    )
    reserve = upper_tank["propellant_mass_kg"]
    assert reserve == pytest.approx(mission["loads"]["upper_reserve_kg"], abs=1e-8)
    assert separation["post_state"]["mass_kg"] - mission["final_state"]["mass_kg"] == pytest.approx(
        CONFIGURATION["upper_propellant_kg"] - reserve,
        abs=1e-5,
    )
    assert mission["loads"]["status"] == "PASS"
