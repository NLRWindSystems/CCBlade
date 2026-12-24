"""A propeller in flight and a rotor in hover."""
import numpy as np

import ccblade

# 1 ---------
r = np.linspace(0.08, 0.76, 20)
theta = np.degrees(np.arctan(1.0 / (2 * np.pi * r)))  # pitch distance of 1 m
airfoil = ccblade.Airfoil.simple(lift_slope=6.2, alpha0=np.radians(-2), cl_max=1.4, cl_min=-1.0, cd0=0.008, cd2=0.01)
propeller = ccblade.Rotor(r, np.full(20, 0.1), theta, airfoil, Rhub=0.05, Rtip=0.8, B=2, turbine=False)

flight = propeller.evaluate([10.0, 20.0, 30.0], 2100.0, coefficients="propeller")
print("efficiency:", flight.eff.round(3), " thrust (N):", flight["T"].round(1))

hover = propeller.evaluate(0.0, 2100.0, pitch=-8.0, coefficients="helicopter")
print("figure of merit: {:.3f}".format(hover.FM))
# 1 ---------
