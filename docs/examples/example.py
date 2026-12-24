"""Loads along the blade, performance and a power coefficient curve."""
import matplotlib.pyplot as plt
import numpy as np

from nrel5mw import rotor

rotor = rotor()

# 1 ---------
U = 10.0                             # wind speed (m/s)
Omega = rotor.rotor_speed(U, 7.55)   # rotor speed (rpm) for a tip speed ratio
pitch = 0.0                          # (deg)

loads = rotor.loads(U, Omega, pitch, azimuth=0.0)
print("angle of attack (deg):", loads.alpha.round(2))

fig, ax = plt.subplots()
ax.plot(loads.r, loads.Np / 1e3, label="normal")
ax.plot(loads.r, loads.Tp / 1e3, label="tangential")
ax.set_xlabel("r (m)")
ax.set_ylabel("load (kN/m)")
ax.legend()
# 1 ---------

# 2 ---------
out = rotor.evaluate(U, Omega, pitch, coefficients=True)
print("P = {:.1f} kW, T = {:.1f} kN".format(out.P / 1e3, out["T"] / 1e3))
print("CP = {:.4f}, CT = {:.4f}, CQ = {:.4f}".format(out.CP, out.CT, out.CQ))
# 2 ---------

# 3 ---------
tsr = np.linspace(2, 14, 50)
curve = rotor.evaluate(np.full(50, U), rotor.rotor_speed(U, tsr), pitch, coefficients=True)
fig, ax = plt.subplots()
ax.plot(tsr, curve.CP)
ax.set_xlabel("tip speed ratio")
ax.set_ylabel("power coefficient")
# 3 ---------

plt.show()
