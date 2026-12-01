"""Integrated synthetic ascent checked against mass and two-body references."""

import numpy as np
import pytest

from demos.launch.demo_launch_pad_to_orbit import run_mission
from ssatk.constants import EARTH_MU, STANDARD_GRAVITY


@pytest.fixture(scope="module")
def missions():
    return run_mission(), run_mission(max_step=2.5)


def test_integrated_burns_against_constant_isp_inventory(missions):
    """Mass balance to 1e-5 kg; separation momentum to the runner's SI budget."""
    report = missions[0]
    config = report["configuration"]
    assert report["timing"]["event"] == "orbital_cutoff"
    assert report["timing"]["elapsed_s"] == pytest.approx(
        report["cutoff_elapsed_s"], abs=1e-9,
    )
    assert "treated as nominal liftoff" in report["timing"]["origin"]
    assert report["timing"]["timing_uncertainty"] == (
        "UNAVAILABLE; synthetic inputs are not calibrated"
    )
    cutoff = next(event for event in report["events"] if event["event"] == "orbital_cutoff")
    separated = next(event for event in report["events"] if event["event"] == "lower_separation")
    burn_duration = cutoff["time_gps_s"]-separated["time_gps_s"]
    expected = config["upper_propellant_kg"] - (
        burn_duration*config["upper_thrust_n"]/(config["upper_isp_s"]*STANDARD_GRAVITY))
    assert abs(report["loads"]["upper_reserve_kg"]-expected) < 1e-5, "constant-Isp reserve in kg"
    assert abs(report["final_state"]["mass_kg"] - (
        expected+config["payload_mass_kg"]+config["upper_dry_mass_kg"])) < 1e-5
    assert [event["event"] for event in report["events"]][:2] == ["lower_cutoff", "lower_separation"]
    lower_reserve = separated["children"][0]["tanks"][0]["propellant_kg"]
    expected_lower = config["lower_reserve_s"]*config["lower_thrust_n"]/(config["lower_isp_s"]*STANDARD_GRAVITY)
    # Event roots are accepted within 8 ulp of the GPS epoch (1.9e-6 s here).
    assert abs(lower_reserve - expected_lower) < 1e-2, "commanded-cutoff lower reserve in kg"
    residuals = separated["conservation"]["residuals"]
    assert abs(residuals["mass_kg"]) < 1e-8, "separation mass in kg"
    assert np.max(np.abs(residuals["linear_momentum_kg_m_s"])) < 1e-6
    assert np.max(np.abs(residuals["angular_momentum_kg_m2_s"])) < 1e-6
    coast = report["coast"]
    assert coast is not None
    assert coast["properties"]["area"] == config["drag_area_m2"]


def test_insertion_and_kepler_coast_against_energy_and_momentum(missions):
    """Target apsides within 5 km; coast invariants within 1e-12 relative."""
    report = missions[0]
    actual = report["insertion_acceptance"]["actual"]
    height = report["configuration"]["target_altitude_m"]
    assert abs(actual["perigee_altitude_m"]-height) <= 5000.0, "perigee target in m"
    assert abs(actual["apogee_altitude_m"]-height) <= 5000.0, "apogee target in m"
    assert actual["eccentricity"] <= 0.001, "dimensionless eccentricity"
    coast = report["coast"]
    r, v = np.asarray(coast["position_gcrf_m"]), np.asarray(coast["velocity_gcrf_m_s"])
    energy = np.sum(v*v, axis=1)/2-EARTH_MU/np.linalg.norm(r, axis=1)
    momentum = np.cross(r, v)
    np.testing.assert_allclose(energy, energy[0], rtol=1e-12, atol=0.0,
                               err_msg="specific energy in m^2/s^2")
    np.testing.assert_allclose(
        np.linalg.norm(momentum, axis=1), np.linalg.norm(momentum[0]),
        rtol=1e-12, atol=0.0, err_msg="specific angular momentum in m^2/s")
    np.testing.assert_array_equal(r[0], report["final_state"]["position_gcrf_m"])
    np.testing.assert_array_equal(v[0], report["final_state"]["velocity_gcrf_m_s"])


def test_solver_refinement_against_insertion_budget(missions):
    """A 2x step refinement stays below 1 m, 0.01 m/s and 0.01 s."""
    coarse, fine = missions
    for report in missions:
        assert report["status"] == "PASS"
    for key, tolerance in (("position_gcrf_m", 1.0), ("velocity_gcrf_m_s", 0.01)):
        error = np.linalg.norm(np.asarray(coarse["final_state"][key])-fine["final_state"][key])
        assert error < tolerance, f"step refinement for {key}"
    assert abs(coarse["cutoff_elapsed_s"]-fine["cutoff_elapsed_s"]) < 0.01
