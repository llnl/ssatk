Synthetic pad-to-orbit launch simulation
========================================

SSATK provides a coupled six-degree-of-freedom (6-DoF) phase runner through
:func:`ssatk.launch.run_launch_mission`. Callers assemble the initial
spacecraft, propulsion and force models, phase graph, events, ground-clearance
condition and :class:`ssatk.launch.LaunchOrbitTarget`. The runner applies the
terminal two-body orbit-shape checks in
:func:`ssatk.launch.assess_orbit_insertion`; a passing result is not flight
validation or mission qualification.

Two runnable examples exercise this path with explicitly synthetic inputs:

* ``python -m demos.launch.demo_launch_pad_to_orbit`` models a rotating-pad
  ascent, staging, LEO insertion and a two-body coast.
* ``python -m demos.launch.demo_launch_pad_to_gto`` models ascent to a parking
  orbit, one unpowered revolution, upper-stage restart and GTO injection cutoff.

Each command prints a JSON report. Pass ``--output <new-file.json>`` to retain
the report without overwriting an existing file. The examples use the public
Earth-orientation data dependency already declared by SSATK; they do not bundle
an additional dataset.

The tests compare the LEO result with mass conservation, staging momentum,
osculating-orbit invariants and solver refinement. The GTO result is checked
against the closed-form vis-viva transfer velocity, orbit-shape tolerances,
stage-separation conservation and parking-orbit period. These are numerical
references for the stated synthetic cases, not comparisons with flown
vehicles.

Both examples use central gravity and ideal inertial thrust through the
vehicle center of mass. Vehicle properties, engine performance, atmosphere,
wind, guidance, event timing and limits are declared synthetic values. Load
maxima are sampled diagnostics rather than continuous path constraints. The
GTO case stops at injection cutoff and does not model transfer coast to apogee
or GEO circularization. Neither case establishes measured-flight accuracy or
qualification.
