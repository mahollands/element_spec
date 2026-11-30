"""
Atomic line data, and selecting/weighting the lines of an ion
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from .constants import LINELIST_PATH, C_KMS, HC_OVER_K, LAMBDA_REF
from .spectrum import vac_to_air


class ModelError(Exception):
    """
    An ion's model cannot be computed (unknown ion, or no lines in range)
    """


@lru_cache(maxsize=1)
def load_linelist():
    """
    The full line list (columns: ionnum, ion, lam [Å, vacuum], E_low [cm-1],
    loggf), loaded once. ionnum is 100*(atomic number) + charge for ions
    (e.g. 2601 for FeII), and small numbers for molecules.
    """
    return pd.DataFrame(np.load(LINELIST_PATH))


@lru_cache(maxsize=1)
def available_ions():
    """
    The ions in the line list ordered by ionnum (i.e. by element, then
    charge), followed by the molecules (ionnum < 100)
    """
    ionnum = load_linelist().groupby("ion")["ionnum"].first()
    order = sorted(ionnum.index, key=lambda ion: (ionnum[ion] < 100, ionnum[ion]))
    return [ion.decode() for ion in order]


def select_lines(ion, x01, Teff, rv, N, emission=False, wave="air"):
    """
    Lines of an ion within the wavelength range x01, shifted by radial
    velocity rv [km/s] and converted to air wavelengths if requested. Columns
    'lam_rest' (the unshifted wavelength, air or vacuum as requested) and
    'strength' (LTE, at temperature Teff) are added, and only the N
    strongest lines are returned, strongest first.

    Absorption strength ∝ gf λ² exp(-E_low/kT) (1 - exp(-hν/kT))
    Emission strength   ∝ gf λ⁻³ exp(-E_up/kT)
    with λ in units of LAMBDA_REF.
    """
    linelist = load_linelist()
    lines = linelist[linelist["ion"] == ion.encode()].copy()
    if lines.empty:
        raise ModelError(f"No atomic data for {ion}")

    # Transition energy [cm-1], from the (vacuum) rest wavelength
    dE = 1e8 / lines["lam"]

    # Apply velocity and air shifts
    lines["lam_rest"] = lines["lam"].copy()
    beta_v = rv / C_KMS
    lines["lam"] *= np.sqrt((1 + beta_v) / (1 - beta_v))
    if wave == "air":
        lines["lam"] = vac_to_air(lines["lam"])
        lines["lam_rest"] = vac_to_air(lines["lam_rest"])

    # Only use lines in data range
    x0, x1 = x01
    lines = lines[(lines["lam"] > x0) & (lines["lam"] < x1)]
    if lines.empty:
        raise ModelError(f"No {ion} lines in the range {x0:.1f} -- {x1:.1f}A")

    beta = HC_OVER_K / Teff  # 1/(k_B T) [cm]
    gf = 10 ** lines["loggf"]
    lam_rel = lines["lam"] / LAMBDA_REF
    dE = dE.loc[lines.index]
    if emission:
        E_hi = lines["E_low"] + dE
        lines["strength"] = gf * (LAMBDA_REF / lines["lam"])**3 * np.exp(-beta * E_hi)
    else:
        boltz = np.exp(-beta * lines["E_low"])
        stim = -np.expm1(-beta * dE)
        lines["strength"] = gf * boltz * stim * lam_rel**2
    lines = lines.sort_values("strength", ascending=False)
    return lines[:N]
