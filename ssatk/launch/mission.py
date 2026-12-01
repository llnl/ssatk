"""End-to-end launch phase execution and orbital insertion assessment."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..constants import EARTH_MU
from .acceptance import LaunchOrbitTarget, assess_orbit_insertion
from .events import LaunchPhase, LaunchResult, propagate_launch

__all__ = ["LaunchMissionResult", "run_launch_mission"]


def _json_value(value):
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if callable(value):
        return {"callable": f"{value.__module__}.{getattr(value, '__qualname__', type(value).__name__)}"}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else str(value)
    source = getattr(value, "source", None)
    return {
        "type": f"{type(value).__module__}.{type(value).__qualname__}",
        **({"source": source} if isinstance(source, str) else {}),
    }


def _state_snapshot(state):
    body = state.body
    components = []
    for component in body.components:
        components.append({
            "name": component.name,
            "mass_kg": float(component.mass),
            "position_body_m": _json_value(component.position_body),
            "inertia_center_body_kg_m2": _json_value(component.inertia),
        })
    tanks = []
    for tank in body.tanks:
        tanks.append({
            "name": tank.name,
            "propellant_mass_kg": float(tank.propellant_mass),
            "residual_mass_kg": float(tank.residual_mass),
            "dry_mass_kg": float(tank.dry_mass),
            "position_body_m": _json_value(tank.position_body),
            "inertia_shell_kg_m2": _json_value(tank.inertia),
            "cylinder_radius_m": tank.cylinder_radius,
            "propellant_density_kg_m3": tank.propellant_density,
            "propellant_base_body_m": _json_value(tank.propellant_base_body),
            "propellant_axis_body": _json_value(tank.propellant_axis_body),
        })
    return {
        "epoch_gps_s": float(state.t),
        "position_gcrf_m": _json_value(state.r),
        "velocity_gcrf_m_s": _json_value(state.v),
        "q_body_to_gcrf_wxyz": _json_value(state.q),
        "omega_body_rad_s": _json_value(state.omega),
        "wheel_momentum_kg_m2_s": _json_value(state.wheel_momentum),
        "mass_kg": None if state.mass is None else float(state.mass),
        "inertia_body_kg_m2": _json_value(state.inertia),
        "area_m2": state.area,
        "cd": state.cd,
        "cr": state.cr,
        "center_of_pressure_body_m": _json_value(state.center_of_pressure),
        "body": {
            "name": body.name,
            "dry_bus_mass_kg": float(body.mass),
            "dry_bus_center_of_mass_body_m": _json_value(body.center_of_mass),
            "dry_bus_inertia_center_body_kg_m2": _json_value(body.inertia),
            "current_mass_kg": float(body.current_mass),
            "current_center_of_mass_body_m": _json_value(body.current_center_of_mass),
            "current_inertia_center_body_kg_m2": _json_value(body.current_inertia),
            "reference_area_m2": body.reference_area,
            "components": components,
            "tanks": tanks,
        },
    }


@dataclass(frozen=True)
class LaunchMissionResult:
    """Executed launch phase graph, terminal checks and evidence scope."""

    launch: LaunchResult
    terminal_acceptance: Mapping
    report: Mapping

    @property
    def insertion_acceptance(self):
        """Backward-compatible alias for the terminal target assessment."""
        return self.terminal_acceptance


def run_launch_mission(
    state,
    times,
    phases,
    *,
    initial_phase,
    ground_condition,
    target: LaunchOrbitTarget,
    mission_id,
    source_references=(),
    **solver,
):
    """Run a configured pad/ascent phase graph and assess its terminal target.

    The caller explicitly assembles the vehicle, Earth orientation, atmosphere,
    propulsion, aerodynamic loads, guidance/control callbacks and phase resets.
    This function runs SSATK's coupled 6-DoF :func:`propagate_launch` and
    assesses the accepted terminal state; it does not synthesize missing
    mission inputs or certify the physical models.
    """
    if not isinstance(target, LaunchOrbitTarget):
        raise TypeError("target must be a LaunchOrbitTarget")
    if not isinstance(mission_id, str) or not mission_id.strip():
        raise ValueError("mission_id must be nonempty text")
    phases = tuple(phases)
    if not phases or any(not isinstance(phase, LaunchPhase) for phase in phases):
        raise TypeError("phases must contain LaunchPhase objects")
    references = tuple(source_references)
    if any(not isinstance(reference, str) or not reference.strip() for reference in references):
        raise ValueError("source_references must contain nonempty citations or hashes")

    result = propagate_launch(
        state,
        times,
        phases,
        initial_phase=initial_phase,
        ground_condition=ground_condition,
        **solver,
    )
    acceptance = assess_orbit_insertion(
        result, target, mu=solver.get("mu", EARTH_MU),
    )
    report = {
        "schema": "ssatk.launch_mission_result.v1",
        "mission_id": mission_id.strip(),
        "scope": acceptance["scope"],
        "terminal_target_type": type(target).__name__,
        "status": acceptance["status"],
        "mission_acceptance_status": acceptance["status"],
        "qualification_status": "NOT RUN",
        "measurement_validation_status": "UNAVAILABLE",
        "initial_phase": initial_phase,
        "final_phase": result.phase,
        "termination": result.termination,
        "initial_epoch_gps_s": float(state.t),
        "final_epoch_gps_s": float(result.state.t),
        "source_references": references,
        "initial_state": _state_snapshot(state),
        "final_state": _state_snapshot(result.state),
        "ground_condition": _json_value(ground_condition),
        "solver": _json_value(solver),
        "phase_configuration": [
            {
                "name": phase.name,
                "models": [
                    {
                        "type": f"{type(model).__module__}.{type(model).__qualname__}",
                        **({"source": model.source} if isinstance(getattr(model, "source", None), str) else {}),
                    }
                    for model in phase.models
                ],
                "events": [event.name for event in phase.events],
                "depletion_phase": phase.depletion_phase,
                "constraint_type": (None if phase.constraint is None else
                                    f"{type(phase.constraint).__module__}.{type(phase.constraint).__qualname__}"),
                "propagation": _json_value(phase.propagation),
            }
            for phase in phases
        ],
        "events": _json_value(result.events),
        "terminal_acceptance": acceptance,
        # Compatibility alias; new consumers should read terminal_acceptance.
        "insertion_acceptance": acceptance,
        "limitations": [
            "Only the supplied continuous phase models and terminal target were assessed",
            "Unspecified mission limits, held-out measurements and model uncertainty were not assessed",
            "A terminal-target pass does not establish measured-flight accuracy or qualification",
        ],
    }
    report = _json_value(report)
    return LaunchMissionResult(result, acceptance, report)
