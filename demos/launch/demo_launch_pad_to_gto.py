"""Synthetic two-stage ground launch to GTO injection cutoff; not flight data."""

import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.time import Time

from demos.launch._eop import packaged_earth_orientation
from ssatk.accelerations_6dof import SpacecraftAccelDrag, SpacecraftManeuverAccel
from ssatk.constants import EARTH_MU, EARTH_RADIUS, STANDARD_GRAVITY
from ssatk.data import read_data_binary
from ssatk.environment_eop import load_packaged_eop
from ssatk.launch import (
    LaunchAtmosphere,
    LaunchEvent,
    LaunchOrbitTarget,
    LaunchPhase,
    LaunchWeatherProfile,
    launch_ground_clearance,
    run_launch_mission,
    separate_launch_body,
)
from ssatk.launch.preflight import collect_software_baseline, launch_initial_state
from ssatk.launch.vehicles import assemble_stage_stack
from ssatk.orbital_mechanics import transfer_hohmann
from ssatk.propagators_6dof import Spacecraft
from ssatk.satellites import SpacecraftBody, Tank


GALLERY_INCLUDE = False

# Every vehicle, propulsion, weather, guidance and acceptance input below is
# invented for this bounded numerical example; none describes a real launcher.
CONFIGURATION = {
    "epoch_utc": "2020-05-30T19:22:00",
    "site": "Kennedy Space Center LC-39A",
    "heading_deg": 90.0,
    "pad_height_wgs84_m": 10.0,
    "payload_mass_kg": 1000.0,
    "lower_dry_mass_kg": 10000.0,
    "lower_propellant_kg": 160000.0,
    "lower_thrust_n": 2900000.0,
    "lower_isp_s": 310.0,
    # Command lower-stage cutoff this long before the tank would empty, so the
    # timed cutoff and the runner's propellant-depletion event never coincide.
    "lower_reserve_s": 0.5,
    "upper_dry_mass_kg": 2200.0,
    "upper_propellant_kg": 60000.0,
    "upper_thrust_n": 900000.0,
    "upper_isp_s": 450.0,
    "drag_area_m2": 10.0,
    "drag_cd": 0.3,
    "density_scale_height_m": 8500.0,
    "temperature_k": 288.15,
    "sea_level_pressure_pa": 101325.0,
    "east_wind_m_s": 5.0,
    "pitch_start_s": 15.0,
    "pitch_end_s": 180.0,
    "pitch_end_rad": float(np.deg2rad(15.0)),
    "parking_altitude_m": 200000.0,
    "gto_perigee_altitude_m": 200000.0,
    "gto_apogee_altitude_m": 35786000.0,
    "perigee_tolerance_m": 10000.0,
    "apogee_tolerance_m": 25000.0,
    "eccentricity_tolerance": 0.002,
    "inclination_tolerance_rad": float(np.deg2rad(0.01)),
    "guidance_frequency_s_1": 0.05,
    "radial_thrust_fraction_limit": 0.95,
    "maximum_duration_s": 7000.0,
    "maximum_dynamic_pressure_pa": 100000.0,
    "maximum_thrust_acceleration_m_s2": 300.0,
    "minimum_upper_reserve_kg": 1000.0,
}


def hohmann_injection_reference(perigee_radius_m, apogee_radius_m):
    """Return SSATK's two-impulse reference and closed-form perigee velocity."""
    rp, ra = float(perigee_radius_m), float(apogee_radius_m)
    if not np.isfinite([rp, ra]).all() or rp <= 0.0 or ra <= rp:
        raise ValueError("transfer radii must be positive, finite and increasing")
    result = transfer_hohmann(r1=rp, r2=ra, mu=EARTH_MU, samples=2)
    parking_speed = np.sqrt(EARTH_MU / rp)
    transfer_speed = np.sqrt(EARTH_MU * (2.0 / rp - 2.0 / (rp + ra)))
    return {
        "parking_circular_speed_m_s": float(parking_speed),
        "injection_speed_m_s": float(transfer_speed),
        "injection_delta_v_m_s": float(result["delta_v_magnitudes"][0]),
        "ssatk_transfer_injection_speed_m_s": float(
            parking_speed + result["delta_v_magnitudes"][0]
        ),
        "scope": "ANALYTIC HOHMANN REFERENCE; NOT A GUIDANCE COMMAND",
    }


def _osculating_apsides(y):
    r, v = np.asarray(y[:3]), np.asarray(y[3:6])
    radius = np.linalg.norm(r)
    angular_momentum = np.cross(r, v)
    energy = 0.5 * np.dot(v, v) - EARTH_MU / radius
    if energy >= 0.0 or np.linalg.norm(angular_momentum) == 0.0:
        return None
    semimajor_axis = -EARTH_MU / (2.0 * energy)
    eccentricity_vector = np.cross(v, angular_momentum) / EARTH_MU - r / radius
    eccentricity = np.linalg.norm(eccentricity_vector)
    if not np.isfinite([semimajor_axis, eccentricity]).all() or eccentricity >= 1.0:
        return None
    return semimajor_axis * (1.0 - eccentricity), semimajor_axis * (1.0 + eccentricity)


def run_mission(*, max_step=10.0, output_step=30.0, configuration=None):
    """Propagate a synthetic two-stage ascent, parking coast and GTO injection."""
    if (not np.isfinite([max_step, output_step]).all()
            or min(max_step, output_step) <= 0.0):
        raise ValueError("solver and output steps must be positive and finite")
    config = {**CONFIGURATION, **(configuration or {})}
    with packaged_earth_orientation():
        return _run(config, max_step, output_step)


def _run(config, max_step, output_step):
    epoch = Time(config["epoch_utc"], scale="utc")
    eop = load_packaged_eop()
    pad = launch_initial_state(
        config["site"],
        epoch,
        heading_deg=config["heading_deg"],
        height_m=config["pad_height_wgs84_m"],
    )
    t0 = float(epoch.gps)
    heights = np.arange(-1000.0, 1000001.0, 1000.0)
    pressure = config["sea_level_pressure_pa"] * np.exp(
        -heights / config["density_scale_height_m"]
    )
    wind = np.zeros((len(heights), 3))
    wind[:, 0] = config["east_wind_m_s"]
    profile = LaunchWeatherProfile(
        heights,
        pressure,
        np.full(len(heights), config["temperature_k"]),
        wind,
        source="Declared synthetic isothermal exponential atmosphere and constant east wind",
        valid_time_gps=(t0 - 1.0, t0 + config["maximum_duration_s"] + 1.0),
        latitude_range=(-90.0, 90.0),
        longitude_range=(-180.0, 180.0),
        gas_constant=287.05,
        gamma=1.4,
        sutherland=(1.716e-5, 273.15, 110.4),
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
        atmosphere_velocity=lambda t, r, *args: air(t, r)[
            "atmosphere_velocity_gcrf_m_s"
        ],
        area=config["drag_area_m2"],
        cd=config["drag_cd"],
    )

    def body(name, dry_mass, tank_name=None, propellant_mass=None):
        tanks = () if tank_name is None else (
            Tank(
                name=tank_name,
                propellant_mass=propellant_mass,
                position_body=[0.0, 0.0, 0.0],
            ),
        )
        return SpacecraftBody(name=name, mass=dry_mass, inertia=np.eye(3), tanks=tanks)

    payload = body("synthetic payload", config["payload_mass_kg"])
    upper = body(
        "synthetic upper stage",
        config["upper_dry_mass_kg"],
        "synthetic upper propellant",
        config["upper_propellant_kg"],
    )
    lower = body(
        "synthetic lower stage",
        config["lower_dry_mass_kg"],
        "synthetic lower propellant",
        config["lower_propellant_kg"],
    )
    stack = assemble_stage_stack(payload, (upper, lower))
    initial = Spacecraft(
        r=pad["gcrf_position_m"],
        v=pad["gcrf_velocity_m_s"],
        q=pad["q_body_to_gcrf"],
        omega=pad["omega_body_rad_s"],
        t=t0,
        body=stack,
        area=config["drag_area_m2"],
        cd=config["drag_cd"],
    )

    parking_radius = EARTH_RADIUS + config["parking_altitude_m"]
    perigee_radius = EARTH_RADIUS + config["gto_perigee_altitude_m"]
    apogee_radius = EARTH_RADIUS + config["gto_apogee_altitude_m"]
    transfer_reference = hohmann_injection_reference(perigee_radius, apogee_radius)
    # Include pad rotational velocity in the declared inertial target plane.
    normal = np.cross(initial.r, initial.v)
    normal /= np.linalg.norm(normal)
    target_inclination = float(
        np.arccos(np.clip(normal[2], -1.0, 1.0))
    )

    def directions(r):
        up = r / np.linalg.norm(r)
        transverse = np.cross(normal, up)
        transverse /= np.linalg.norm(transverse)
        return up, transverse

    def lower_force(t, r, *args):
        up, transverse = directions(r)
        fraction = np.clip(
            (t - t0 - config["pitch_start_s"])
            / (config["pitch_end_s"] - config["pitch_start_s"]),
            0.0,
            1.0,
        )
        pitch = np.pi / 2.0 + fraction * (config["pitch_end_rad"] - np.pi / 2.0)
        return config["lower_thrust_n"] * (
            np.sin(pitch) * up + np.cos(pitch) * transverse
        )

    def parking_force(t, r, v, q, omega, spacecraft):
        radius = np.linalg.norm(r)
        up, transverse = directions(r)
        radial_speed = np.dot(v, up)
        tangential_speed_squared = np.dot(v, v) - radial_speed**2
        frequency = config["guidance_frequency_s_1"]
        desired_radial_acceleration = (
            -frequency**2 * (radius - parking_radius)
            - 2.0 * frequency * radial_speed
        )
        acceleration = config["upper_thrust_n"] / spacecraft.mass
        radial_fraction = np.clip(
            (
                desired_radial_acceleration
                + EARTH_MU / radius**2
                - tangential_speed_squared / radius
            )
            / acceleration,
            -config["radial_thrust_fraction_limit"],
            config["radial_thrust_fraction_limit"],
        )
        return config["upper_thrust_n"] * (
            radial_fraction * up
            + np.sqrt(1.0 - radial_fraction**2) * transverse
        )

    def transfer_force(t, r, *args):
        return config["upper_thrust_n"] * directions(r)[1]

    lower_engine = SpacecraftManeuverAccel(
        lower_force,
        frame="inertial",
        isp=config["lower_isp_s"],
        tank_name="synthetic lower propellant",
    )
    parking_engine = SpacecraftManeuverAccel(
        parking_force,
        frame="inertial",
        isp=config["upper_isp_s"],
        tank_name="synthetic upper propellant",
    )
    transfer_engine = SpacecraftManeuverAccel(
        transfer_force,
        frame="inertial",
        isp=config["upper_isp_s"],
        tank_name="synthetic upper propellant",
    )
    lower_burn_time = (
        config["lower_propellant_kg"]
        * config["lower_isp_s"]
        * STANDARD_GRAVITY
        / config["lower_thrust_n"]
        - config["lower_reserve_s"]
    )

    def separate_lower(craft):
        inventories = {tank.name: tank.propellant_mass for tank in craft.body.tanks}
        retained_upper = upper.with_tank_propellant_mass(
            "synthetic upper propellant", inventories["synthetic upper propellant"]
        )
        detached_lower = lower.with_tank_propellant_mass(
            "synthetic lower propellant", inventories["synthetic lower propellant"]
        )
        retained_stack = assemble_stage_stack(payload, (retained_upper,))
        reset = separate_launch_body(
            craft, (retained_stack, detached_lower), tolerance=1e-6
        )
        return replace(reset, state=replace(reset.state, area=craft.area, cd=craft.cd))

    coast_schedule = {"restart_epoch_gps_s": None}

    def accept_parking_orbit(craft):
        energy = 0.5 * np.dot(craft.v, craft.v) - EARTH_MU / np.linalg.norm(craft.r)
        semimajor_axis = -EARTH_MU / (2.0 * energy)
        period = 2.0 * np.pi * np.sqrt(semimajor_axis**3 / EARTH_MU)
        coast_schedule["restart_epoch_gps_s"] = craft.t + period
        return deepcopy(craft)

    def restart_time(t, y):
        return t - coast_schedule["restart_epoch_gps_s"]

    def gto_apoapsis_error(t, y):
        apsides = _osculating_apsides(y)
        if apsides is None:
            return 1e12
        return apsides[1] - apogee_radius

    def circular_speed_error(t, y):
        up, transverse = directions(y[:3])
        return float(
            np.dot(y[3:6], transverse)
            - np.sqrt(EARTH_MU / np.linalg.norm(y[:3]))
        )

    phases = (
        LaunchPhase(
            "lower_ascent",
            (drag, lower_engine),
            (
                LaunchEvent(
                    "lower_cutoff",
                    lambda t, y: t - t0 - lower_burn_time,
                    "lower_separation",
                    1,
                ),
            ),
            depletion_phase="lower_separation",
        ),
        LaunchPhase(
            "lower_separation",
            events=(
                LaunchEvent(
                    "lower_stage_separation",
                    lambda t, y: 0.0,
                    "upper_parking_burn",
                    reset=separate_lower,
                ),
            ),
        ),
        LaunchPhase(
            "upper_parking_burn",
            (drag, parking_engine),
            (
                LaunchEvent(
                    "parking_orbit_insertion",
                    circular_speed_error,
                    "parking_orbit_coast",
                    1,
                    reset=accept_parking_orbit,
                ),
            ),
            depletion_phase=None,
        ),
        LaunchPhase(
            "parking_orbit_coast",
            events=(
                LaunchEvent(
                    "upper_stage_restart",
                    restart_time,
                    "gto_injection_burn",
                    1,
                    tolerance=1e-7,
                ),
            ),
        ),
        LaunchPhase(
            "gto_injection_burn",
            (drag, transfer_engine),
            (
                LaunchEvent(
                    "gto_injection_cutoff",
                    gto_apoapsis_error,
                    "injected_at_gto_cutoff",
                    1,
                    tolerance=1.0,
                ),
            ),
            depletion_phase=None,
        ),
        LaunchPhase(
            "injected_at_gto_cutoff",
            events=(
                LaunchEvent(
                    "terminal_at_injection_cutoff",
                    lambda t, y: 0.0,
                    None,
                ),
            ),
        ),
    )
    eccentricity = (apogee_radius - perigee_radius) / (apogee_radius + perigee_radius)
    target = LaunchOrbitTarget(
        perigee_altitude_m=config["gto_perigee_altitude_m"],
        apogee_altitude_m=config["gto_apogee_altitude_m"],
        eccentricity=eccentricity,
        inclination_rad=target_inclination,
        tolerances={
            "perigee_altitude_m": config["perigee_tolerance_m"],
            "apogee_altitude_m": config["apogee_tolerance_m"],
            "eccentricity": config["eccentricity_tolerance"],
            "inclination_rad": config["inclination_tolerance_rad"],
        },
    )
    times = t0 + np.unique(
        np.r_[np.arange(0.0, config["maximum_duration_s"], output_step),
              config["maximum_duration_s"]]
    )
    mission = run_launch_mission(
        initial,
        times,
        phases,
        initial_phase="lower_ascent",
        ground_condition=launch_ground_clearance(lambda lat, lon: 0.0, eop=eop),
        target=target,
        mission_id="synthetic-two-stage-pad-to-gto-injection",
        source_references=(
            "Declared synthetic inputs in demo_launch_pad_to_gto.CONFIGURATION",
            "SSATK packaged Earth-orientation data identified by eop_sha256",
        ),
        mu=EARTH_MU,
        max_step=max_step,
        rtol=1e-9,
        atol=1e-8,
    )
    launch = mission.launch
    event_by_name = {event["event"]: event for event in launch.events}
    insertion = event_by_name.get("parking_orbit_insertion")
    restart = event_by_name.get("upper_stage_restart")
    cutoff = event_by_name.get("gto_injection_cutoff")
    reserve = next(
        (
            tank.propellant_mass
            for tank in launch.state.body.tanks
            if tank.name == "synthetic upper propellant"
        ),
        0.0,
    )
    sampled_dynamic_pressure = []
    sampled_thrust_acceleration = []
    for phase, arc in launch.arcs:
        thrust = (
            config["lower_thrust_n"]
            if phase == "lower_ascent"
            else config["upper_thrust_n"]
            if phase in ("upper_parking_burn", "gto_injection_burn")
            else 0.0
        )
        for t, r, v, mass in zip(arc.t, arc.r, arc.v, arc.mass):
            sample = air(t, r)
            relative = v - sample["atmosphere_velocity_gcrf_m_s"]
            sampled_dynamic_pressure.append(
                float(0.5 * sample["density_kg_m3"] * np.dot(relative, relative))
            )
            sampled_thrust_acceleration.append(float(thrust / mass))
    loads = {
        "sampled_maximum_dynamic_pressure_pa": max(sampled_dynamic_pressure),
        "sampled_maximum_thrust_acceleration_m_s2": max(sampled_thrust_acceleration),
        "upper_reserve_kg": float(reserve),
        "limits": {
            "maximum_dynamic_pressure_pa": config["maximum_dynamic_pressure_pa"],
            "maximum_thrust_acceleration_m_s2": config[
                "maximum_thrust_acceleration_m_s2"
            ],
            "minimum_upper_reserve_kg": config["minimum_upper_reserve_kg"],
        },
    }
    loads["status"] = (
        "PASS"
        if (
            loads["sampled_maximum_dynamic_pressure_pa"]
            <= config["maximum_dynamic_pressure_pa"]
            and loads["sampled_maximum_thrust_acceleration_m_s2"]
            <= config["maximum_thrust_acceleration_m_s2"]
            and reserve >= config["minimum_upper_reserve_kg"]
        )
        else "FAIL"
    )

    report = {
        **mission.report,
        "schema": "ssatk.synthetic_pad_to_gto.v1",
        "scope": "SYNTHETIC TWO-STAGE GROUND LAUNCH TO GTO INJECTION CUTOFF",
        "terminal_boundary": (
            "Accepted at GTO injection cutoff; no transfer coast to apogee and "
            "no GEO circularization"
        ),
        "timing": {
            "event": "gto_injection_cutoff",
            "origin": "initial-state epoch, treated as nominal liftoff",
            "elapsed_s": None if cutoff is None else cutoff["time_gps_s"] - t0,
            "pad_release_model": "UNAVAILABLE; initial state begins at liftoff",
            "timing_uncertainty": "UNAVAILABLE; synthetic inputs are not calibrated",
        },
        "configuration": config,
        "software": collect_software_baseline(
            repositories={"ssatk": Path(__file__).resolve().parents[2]}
        ),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "eop_sha256": hashlib.sha256(
            read_data_binary("environment/eop/finals2000A.all")
        ).hexdigest(),
        "pad": pad,
        "parking_orbit": {
            "insertion_epoch_gps_s": (
                None if insertion is None else insertion["time_gps_s"]
            ),
            "restart_epoch_gps_s": (
                None if restart is None else restart["time_gps_s"]
            ),
            "coast_duration_s": (
                None
                if insertion is None or restart is None
                else restart["time_gps_s"] - insertion["time_gps_s"]
            ),
            "scope": "ONE UNPOWERED REVOLUTION BEFORE UPPER-STAGE RESTART",
        },
        "transfer_reference": transfer_reference,
        "loads": loads,
        "cutoff_elapsed_s": (
            None if cutoff is None else cutoff["time_gps_s"] - t0
        ),
        "event_sequence": [event["event"] for event in launch.events],
        "phase_sequence": (
            [launch.events[0]["pre_phase"]]
            + [event["post_phase"] for event in launch.events]
            if launch.events
            else []
        ),
        "limitations": [
            "Vehicle masses, engines, atmosphere, wind, guidance and limits are synthetic",
            "Central gravity only; no J2, third bodies, heating, flexibility, plume or slosh",
            "Ideal inertial thrust through COM; no gimbal or attitude-control qualification",
            "Co-located stage centres and point inventories with conservative separation",
            "Inclination is referenced to the inertial pad plane with a declared 0.01 deg tolerance",
            "Sampled load maxima are diagnostics, not continuous path constraints",
            "Orbit assessment is osculating; no measured-flight validation or qualification",
            "Propagation terminates at GTO injection cutoff, before apogee or circularization",
        ],
    }
    report["status"] = (
        "PASS"
        if (
            cutoff is not None
            and launch.termination == "terminal_at_injection_cutoff"
            and launch.phase == "injected_at_gto_cutoff"
            and mission.insertion_acceptance["status"] == "PASS"
            and loads["status"] == "PASS"
        )
        else "FAIL"
    )
    report["mission_acceptance_status"] = report["status"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON report; never overwritten")
    parser.add_argument("--max-step-s", type=float, default=10.0)
    parser.add_argument("--output-step-s", type=float, default=30.0)
    args = parser.parse_args(argv)
    report = run_mission(max_step=args.max_step_s, output_step=args.output_step_s)
    encoded = json.dumps(
        report, indent=2, allow_nan=False, default=lambda value: value.tolist()
    ) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "status",
                        "scope",
                        "cutoff_elapsed_s",
                        "event_sequence",
                        "parking_orbit",
                        "transfer_reference",
                        "loads",
                        "insertion_acceptance",
                    )
                },
                indent=2,
            )
        )
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
