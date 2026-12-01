"""Scoped packaged Earth-orientation setup for reproducible SSAPy references."""

from contextlib import contextmanager

import numpy as np


@contextmanager
def packaged_earth_orientation():
    """Use SSATK's packaged EOP for Astropy and SSAPy, then restore prior state."""
    from astropy import units as u
    from astropy.time import Time
    from astropy.utils import iers
    from scipy.interpolate import interp1d
    from ssapy.utils import iers_interp
    from ssatk.data import data_path

    with data_path("environment/eop/finals2000A.all") as path:
        table = iers.IERS_A.open(str(path))
    missing = object()
    previous = getattr(iers_interp, "_interp", missing)
    try:
        with iers.conf.set_temp("auto_download", False), iers.earth_orientation_table.set(table):
            nodes = Time(table["MJD"], format="mjd", scale="utc")
            # Use supplied nodes directly; querying the table endpoints can fail.
            nodes.delta_ut1_utc = table["UT1_UTC"].to_value(u.s)
            values = np.array([
                nodes.ut1.mjd - nodes.tt.mjd,
                table["PM_x"].to_value(u.rad),
                table["PM_y"].to_value(u.rad),
            ])
            iers_interp._interp = interp1d(nodes.gps, values, bounds_error=True)
            yield
    finally:
        if previous is missing:
            if hasattr(iers_interp, "_interp"):
                del iers_interp._interp
        else:
            iers_interp._interp = previous
