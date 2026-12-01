"""Synthetic rotating-pad to orbit mission; not an as-flown vehicle replay."""

import argparse
import hashlib
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from astropy.time import Time

from demos.launch._eop import packaged_earth_orientation
from ssatk.accelerations_6dof import SpacecraftAccelDrag, SpacecraftManeuverAccel
from ssatk.constants import EARTH_MU, EARTH_RADIUS, STANDARD_GRAVITY
from ssatk.coordinates.attitude import rotate_vector
from ssatk.environment_eop import load_packaged_eop
from ssatk.data import read_data_binary
from ssatk.launch import (
    LaunchAtmosphere, LaunchEvent, LaunchOrbitTarget, LaunchPhase,
    LaunchWeatherProfile, launch_ground_clearance, run_launch_mission,
    separate_launch_body,
)
from ssatk.launch.preflight import collect_software_baseline, launch_initial_state
from ssatk.launch.vehicles import assemble_stage_stack
from ssatk.propagators_6dof import Spacecraft
from ssatk.satellites import SpacecraftBody, Tank
import ssatk

GALLERY_INCLUDE = False

# Declared verification inputs, deliberately not named Saturn V or Falcon.
CONFIGURATION = {
    "epoch_utc": "2020-05-30T19:22:00",
    "site": "Kennedy Space Center LC-39A",
    "heading_deg": 90.0,
    "pad_height_wgs84_m": 10.0,
    "payload_mass_kg": 1000.0,
    "lower_dry_mass_kg": 8000.0,
    "lower_propellant_kg": 100000.0,
    "lower_thrust_n": 1600000.0,
    "lower_isp_s": 300.0,
    # Command lower-stage cutoff this long before the tank would empty, so the
    # timed cutoff and the runner's propellant-depletion event never coincide.
    "lower_reserve_s": 0.5,
    "upper_dry_mass_kg": 2000.0,
    "upper_propellant_kg": 25000.0,
    "upper_thrust_n": 300000.0,
    "upper_isp_s": 350.0,
    "drag_area_m2": 10.0,
    "drag_cd": 0.3,
    "density_scale_height_m": 8500.0,
    "temperature_k": 288.15,
    "sea_level_pressure_pa": 101325.0,
    "east_wind_m_s": 5.0,
    "pitch_start_s": 15.0,
    "pitch_end_s": 180.0,
    "pitch_end_rad": float(np.deg2rad(15.0)),
    "target_altitude_m": 200000.0,
    "guidance_frequency_s_1": 0.05,
    "radial_thrust_fraction_limit": 0.95,
    "maximum_duration_s": 700.0,
    "coast_duration_s": 600.0,
    "maximum_dynamic_pressure_pa": 100000.0,
    "maximum_thrust_acceleration_m_s2": 100.0,
    "minimum_upper_reserve_kg": 100.0,
}


def run_mission(*, max_step=5.0, output_step=5.0, configuration=None):
    """Integrate an ideal-steered point-inventory vehicle using the launch runner.

    All component centres and inventories are co-located: no centroid transport
    or exhaust angular momentum is implied. Attitude is propagated but steering
    is an ideal inertial force through COM, not a flown gimbal/controller.
    """
    config = {**CONFIGURATION, **(configuration or {})}
    if not np.isfinite([max_step, output_step]).all() or min(max_step, output_step) <= 0:
        raise ValueError("solver and output steps must be positive and finite")
    with packaged_earth_orientation():
        return _run(config, max_step, output_step)


def _run(config, max_step, output_step):
    epoch = Time(config["epoch_utc"], scale="utc")
    eop = load_packaged_eop()
    pad = launch_initial_state(
        config["site"], epoch, heading_deg=config["heading_deg"],
        height_m=config["pad_height_wgs84_m"],
    )
    t0 = float(epoch.gps)
    duration = config["maximum_duration_s"]
    heights = np.arange(-1000.0, 1000001.0, 1000.0)
    pressure = config["sea_level_pressure_pa"] * np.exp(
        -heights / config["density_scale_height_m"])
    wind = np.zeros((len(heights), 3))
    wind[:, 0] = config["east_wind_m_s"]
    profile = LaunchWeatherProfile(
        heights, pressure, np.full(len(heights), config["temperature_k"]), wind,
        source="Declared synthetic isothermal exponential atmosphere and constant east wind",
        valid_time_gps=(t0-1.0, t0+duration+config["coast_duration_s"]+1.0),
        latitude_range=(-90.0, 90.0), longitude_range=(-180.0, 180.0),
        gas_constant=287.05, gamma=1.4, sutherland=(1.716e-5, 273.15, 110.4),
    )
    atmosphere = LaunchAtmosphere(profile, eop=eop)
    cached_key, cached_air = None, None

    def air(t, r):
        nonlocal cached_key, cached_air
        key = (float(t), *r)
        if key != cached_key:
            cached_key, cached_air = key, atmosphere.sample(t, r)
        return cached_air

    drag = SpacecraftAccelDrag(
        density=lambda t, r, v, q, omega, spacecraft: air(t, r)["density_kg_m3"],
        atmosphere_velocity=lambda t, r, *args: air(t, r)["atmosphere_velocity_gcrf_m_s"],
        area=config["drag_area_m2"], cd=config["drag_cd"],
    )

    def body(name, dry, propellant=None):
        tanks = () if propellant is None else (
            Tank(name=name, propellant_mass=propellant, position_body=[0.0, 0.0, 0.0]),)
        return SpacecraftBody(name=name, mass=dry, inertia=np.eye(3), tanks=tanks)

    payload = body("synthetic payload", config["payload_mass_kg"])
    upper = body("synthetic upper", config["upper_dry_mass_kg"], config["upper_propellant_kg"])
    lower = body("synthetic lower", config["lower_dry_mass_kg"], config["lower_propellant_kg"])
    stack = assemble_stage_stack(payload, (upper, lower))
    initial = Spacecraft(
        r=pad["gcrf_position_m"], v=pad["gcrf_velocity_m_s"],
        q=pad["q_body_to_gcrf"], omega=pad["omega_body_rad_s"],
        t=t0, body=stack, area=config["drag_area_m2"], cd=config["drag_cd"],
    )
    target_radius = EARTH_RADIUS + config["target_altitude_m"]
    # Fix the target plane at release; Earth rotation is already in the pad state.
    up0 = initial.r / np.linalg.norm(initial.r)
    downrange = rotate_vector(initial.q, [1.0, 0.0, 0.0])
    normal = np.cross(up0, downrange)
    normal /= np.linalg.norm(normal)
    inclination = float(np.arccos(np.clip(normal[2], -1.0, 1.0)))

    def directions(r):
        up = r / np.linalg.norm(r)
        transverse = np.cross(normal, up)
        transverse /= np.linalg.norm(transverse)
        return up, transverse

    def lower_force(t, r, *args):
        up, transverse = directions(r)
        fraction = np.clip(
            (t-t0-config["pitch_start_s"]) /
            (config["pitch_end_s"]-config["pitch_start_s"]), 0.0, 1.0)
        pitch = np.pi/2 + fraction*(config["pitch_end_rad"]-np.pi/2)
        return config["lower_thrust_n"] * (np.sin(pitch)*up + np.cos(pitch)*transverse)

    def upper_force(t, r, v, q, omega, spacecraft):
        radius = np.linalg.norm(r)
        up, transverse = directions(r)
        radial_speed = np.dot(v, up)
        tangential_speed_squared = np.dot(v, v)-radial_speed**2
        frequency = config["guidance_frequency_s_1"]
        desired_radial_acceleration = (
            -frequency**2*(radius-target_radius) - 2.0*frequency*radial_speed)
        acceleration = config["upper_thrust_n"] / spacecraft.mass
        radial_fraction = np.clip(
            (desired_radial_acceleration + EARTH_MU/radius**2 - tangential_speed_squared/radius) /
            acceleration,
            -config["radial_thrust_fraction_limit"], config["radial_thrust_fraction_limit"],
        )
        return config["upper_thrust_n"] * (
            radial_fraction*up + np.sqrt(1.0-radial_fraction**2)*transverse)

    first = SpacecraftManeuverAccel(
        lower_force, frame="inertial", isp=config["lower_isp_s"], tank_name="synthetic lower")
    second = SpacecraftManeuverAccel(
        upper_force, frame="inertial", isp=config["upper_isp_s"], tank_name="synthetic upper")
    burnout = (config["lower_propellant_kg"]*config["lower_isp_s"]*STANDARD_GRAVITY/config["lower_thrust_n"]
               - config["lower_reserve_s"])

    def split(craft):
        inventories = {tank.name: tank.propellant_mass for tank in craft.body.tanks}
        retained = assemble_stage_stack(
            payload, (upper.with_tank_propellant_mass("synthetic upper", inventories["synthetic upper"]),))
        detached = lower.with_tank_propellant_mass("synthetic lower", inventories["synthetic lower"])
        # Match the runner's absolute SI conservation budget for this large stack.
        reset = separate_launch_body(craft, (retained, detached), tolerance=1e-6)
        return replace(reset, state=replace(reset.state, area=craft.area))

    def circular_speed(t, y):
        up, transverse = directions(y[:3])
        return np.dot(y[3:6], transverse) - np.sqrt(EARTH_MU/np.linalg.norm(y[:3]))

    phases = (
        LaunchPhase("lower", (drag, first),
                    (LaunchEvent("lower_cutoff", lambda t, y: t-t0-burnout,
                                 "separation", 1),), depletion_phase="separation"),
        LaunchPhase("separation", events=(
            LaunchEvent("lower_separation", lambda t, y: 0.0, "upper", reset=split),)),
        LaunchPhase("upper", (drag, second),
                    (LaunchEvent("orbital_cutoff", circular_speed, "inserted", 1),)),
        LaunchPhase("inserted", events=(
            LaunchEvent("insertion_boundary", lambda t, y: 0.0, None),)),
    )
    target = LaunchOrbitTarget(
        perigee_altitude_m=config["target_altitude_m"],
        apogee_altitude_m=config["target_altitude_m"], eccentricity=0.0,
        inclination_rad=inclination,
        tolerances={"perigee_altitude_m": 5000.0, "apogee_altitude_m": 5000.0,
                    "eccentricity": 0.001, "inclination_rad": 0.001},
    )
    times = t0 + np.unique(np.r_[np.arange(0.0, duration, output_step), duration])
    mission = run_launch_mission(
        initial, times, phases, initial_phase="lower",
        ground_condition=launch_ground_clearance(lambda lon, lat: 0.0, eop=eop),
        target=target, mission_id="synthetic-pad-to-orbit",
        source_references=("Declared synthetic inputs in demo_launch_pad_to_orbit.CONFIGURATION",),
        mu=EARTH_MU, max_step=max_step, rtol=1e-9, atol=1e-8,
    )
    launch = mission.launch
    history = []
    for phase, arc in launch.arcs:
        force = config["lower_thrust_n"] if phase == "lower" else (
            config["upper_thrust_n"] if phase == "upper" else 0.0)
        for t, r, v, mass in zip(arc.t, arc.r, arc.v, arc.mass):
            sample = air(t, r)
            relative = v-sample["atmosphere_velocity_gcrf_m_s"]
            history.append({
                "phase": phase, "time_gps_s": float(t), "position_gcrf_m": r,
                "velocity_gcrf_m_s": v, "mass_kg": float(mass),
                "height_wgs84_m": sample["height_m"],
                "dynamic_pressure_pa": float(0.5*sample["density_kg_m3"]*np.dot(relative, relative)),
                "thrust_acceleration_m_s2": float(force/mass),
            })
    insertion_event = next((event for event in launch.events
                            if event["event"] == "orbital_cutoff"), None)
    reserve = next((tank.propellant_mass for tank in launch.state.body.tanks
                    if tank.name == "synthetic upper"), 0.0)
    loads = {
        "sampled_maximum_dynamic_pressure_pa": max(row["dynamic_pressure_pa"] for row in history),
        "sampled_maximum_thrust_acceleration_m_s2": max(row["thrust_acceleration_m_s2"] for row in history),
        "upper_reserve_kg": float(reserve),
        "sampling_interval_s": output_step,
        "limits": {key: config[key] for key in (
            "maximum_dynamic_pressure_pa", "maximum_thrust_acceleration_m_s2", "minimum_upper_reserve_kg")},
    }
    loads["status"] = "PASS" if (
        loads["sampled_maximum_dynamic_pressure_pa"] <= config["maximum_dynamic_pressure_pa"]
        and loads["sampled_maximum_thrust_acceleration_m_s2"] <= config["maximum_thrust_acceleration_m_s2"]
        and reserve >= config["minimum_upper_reserve_kg"]) else "FAIL"
    coast = None
    if insertion_event is not None and mission.insertion_acceptance["status"] == "PASS":
        orbit = launch.state.to_orbit(mu=EARTH_MU)
        coast_duration = config["coast_duration_s"]
        coast_times = orbit.t + np.r_[np.arange(0.0, coast_duration, 30.0), coast_duration]
        r, v = ssatk.rv(orbit, coast_times, propagator=ssatk.KeplerianPropagator())
        # Preserve the accepted boundary, not a Kepler-element round trip.
        r[0], v[0] = launch.state.r, launch.state.v
        coast = {"scope": "TWO-BODY ORBIT HANDOFF; ATMOSPHERE OMITTED",
                 "time_gps_s": coast_times, "position_gcrf_m": r, "velocity_gcrf_m_s": v,
                 "properties": orbit.propkw}
    report = {
        **mission.report, "schema": "ssatk.synthetic_pad_to_orbit.v1",
        "scope": "SYNTHETIC PAD-TO-ORBIT NUMERICAL DEMONSTRATION",
        "configuration": config,
        "software": collect_software_baseline(
            repositories={"ssatk": Path(__file__).resolve().parents[2]}),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "eop_sha256": hashlib.sha256(read_data_binary("environment/eop/finals2000A.all")).hexdigest(),
        "pad": pad,
        "loads": loads, "history": history, "coast": coast,
        "cutoff_elapsed_s": None if insertion_event is None else insertion_event["time_gps_s"]-t0,
        "timing": {
            "event": "orbital_cutoff",
            "origin": "initial-state epoch, treated as nominal liftoff",
            "elapsed_s": (
                None if insertion_event is None else insertion_event["time_gps_s"]-t0
            ),
            "pad_release_model": "UNAVAILABLE; initial state begins at liftoff",
            "timing_uncertainty": "UNAVAILABLE; synthetic inputs are not calibrated",
        },
        "limitations": [
            "Synthetic vehicle, engine performance, atmosphere, wind, guidance and limits; not Apollo or Falcon",
            "Central gravity only; no J2, third bodies, heating, flexibility, plume or slosh",
            "Ideal inertial thrust through COM, not a gimbal/attitude-control qualification",
            "Co-located stage centres and point inventories with explicit conservative separation",
            "Load maxima are sampled diagnostics, not continuous path constraints",
            "The orbit assessment is osculating; no measured-flight validation or mission qualification",
        ],
    }
    report["status"] = "PASS" if (
        insertion_event is not None and launch.phase == "inserted"
        and mission.insertion_acceptance["status"] == loads["status"] == "PASS") else "FAIL"
    report["mission_acceptance_status"] = report["status"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON report, never overwritten")
    parser.add_argument("--max-step-s", type=float, default=5.0)
    parser.add_argument("--output-step-s", type=float, default=5.0)
    args = parser.parse_args(argv)
    report = run_mission(max_step=args.max_step_s, output_step=args.output_step_s)
    encoded = json.dumps(report, indent=2, allow_nan=False, default=lambda value: value.tolist()) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
        print(json.dumps({key: report[key] for key in (
            "status", "scope", "cutoff_elapsed_s", "loads", "insertion_acceptance")}, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
