"""Rotors and helpers shared by the tests."""
from pathlib import Path

import numpy as np

from ccblade import Airfoil, PolarSet, Rotor

FILES = Path(__file__).resolve().parent / "5MW_AFFiles"
NAMES = ["Cylinder1", "Cylinder2", "DU40_A17", "DU35_A17", "DU30_A17", "DU25_A17", "DU21_A17", "NACA64_A17"]
INDEX = [0, 0, 1, 2, 3, 3, 4, 5, 5, 6, 6, 7, 7, 7, 7, 7, 7]
RHUB, RTIP = 1.5, 63.0
R = np.array([2.8667, 5.6, 8.3333, 11.75, 15.85, 19.95, 24.05, 28.15, 32.25, 36.35, 40.45, 44.55, 48.65, 52.75, 56.1667, 58.9, 61.6333])
CHORD = np.array([3.542, 3.854, 4.167, 4.557, 4.652, 4.458, 4.249, 4.007, 3.748, 3.502, 3.256, 3.01, 2.764, 2.518, 2.313, 2.086, 1.419])
THETA = np.array([13.308, 13.308, 13.308, 13.308, 11.48, 10.162, 9.011, 7.795, 6.544, 5.361, 4.188, 3.125, 2.319, 1.526, .863, .37, .106])
CURVED = dict(precurve=2 * (R / 63) ** 2, precurve_tip=2.0, presweep=(R / 63) ** 2, presweep_tip=1.0)
_polars, _airfoils = {}, {}


def polars():
    if not _polars:
        _polars.update({n: PolarSet.from_aerodyn(FILES / (n + ".dat")) for n in NAMES})
    return [_polars[NAMES[i]] for i in INDEX]


def nrel5mw(fit="smooth", airfoils=None, **options):
    """NREL 5 MW rotor; options replace the arguments of Rotor."""
    if airfoils is None:
        if fit not in _airfoils:
            polars()
            _airfoils[fit] = {n: Airfoil.from_polar(p, fit=fit) for n, p in _polars.items()}
        airfoils = [_airfoils[fit][NAMES[i]] for i in INDEX]
    k = dict(r=R, chord=CHORD, theta=THETA, airfoils=airfoils, Rhub=RHUB, Rtip=RTIP, B=3, precone=2.5, tilt=-5.0, yaw=0.0,
             shear=0.2, hub_height=90.0, n_sector=8)
    k.update(options)
    return Rotor(**k)


def complex_step(f, x):
    """Derivatives of a function that returns a dictionary: exact to rounding, because nothing is subtracted."""
    x, h = np.asarray(x, dtype=float), 1e-40
    cols = []
    for i in range(x.size):
        y = x.astype(complex)
        y.flat[i] += 1j * h
        cols.append({k: np.imag(v) / h for k, v in f(y if x.ndim else complex(y)).items()})
    if not x.ndim:
        return cols[0]
    return {k: np.stack([c[k] for c in cols], axis=-1) for k in cols[0]}


def difference(f, x, step=1e-6):
    """Central differences of a function that returns a dictionary; x may be an array (last axis of the result)."""
    x = np.asarray(x, dtype=float)
    cols = []
    for i in range(x.size):
        h = step * max(1.0, abs(x.flat[i])) if x.flat[i] == 0 or abs(x.flat[i]) > 1e-3 else step * abs(x.flat[i])
        out = []
        for s in (2, 1, -1, -2):
            y = x.copy()
            y.flat[i] += s * h
            out.append(f(y if x.ndim else float(y)))
        cols.append({k: (8 * (np.asarray(out[1][k]) - out[2][k]) - (np.asarray(out[0][k]) - out[3][k])) / (12 * h) for k in out[0]})
    if not x.ndim:
        return cols[0]
    return {k: np.stack([c[k] for c in cols], axis=-1) for k in cols[0]}
