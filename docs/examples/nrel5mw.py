"""The NREL 5 MW rotor used by the other examples."""
from pathlib import Path

import numpy as np

import ccblade

folder = Path(__file__).resolve().parents[2] / "test" / "5MW_AFFiles"

Rhub, Rtip = 1.5, 63.0
r = np.array([2.8667, 5.6000, 8.3333, 11.7500, 15.8500, 19.9500, 24.0500, 28.1500, 32.2500, 36.3500, 40.4500, 44.5500,
              48.6500, 52.7500, 56.1667, 58.9000, 61.6333])
chord = np.array([3.542, 3.854, 4.167, 4.557, 4.652, 4.458, 4.249, 4.007, 3.748, 3.502, 3.256, 3.010, 2.764, 2.518, 2.313,
                  2.086, 1.419])
theta = np.array([13.308, 13.308, 13.308, 13.308, 11.480, 10.162, 9.011, 7.795, 6.544, 5.361, 4.188, 3.125, 2.319, 1.526,
                  0.863, 0.370, 0.106])

names = ["Cylinder1", "Cylinder2", "DU40_A17", "DU35_A17", "DU30_A17", "DU25_A17", "DU21_A17", "NACA64_A17"]
types = [ccblade.Airfoil.from_file(folder / (name + ".dat")) for name in names]
airfoils = [types[i] for i in (0, 0, 1, 2, 3, 3, 4, 5, 5, 6, 6, 7, 7, 7, 7, 7, 7)]


def rotor(**options):
    k = dict(precone=2.5, tilt=-5.0, shear=0.2, hub_height=90.0)
    return ccblade.Rotor(r, chord, theta, airfoils, Rhub, Rtip, B=3, **{**k, **options})
