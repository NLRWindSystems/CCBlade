"""Exact derivatives compared with finite differences."""
import numpy as np

from nrel5mw import chord, rotor

U, Omega, pitch = [8.0, 10.0], [9.2, 11.4], 0.0

# 1 ---------
out = rotor().evaluate(U, Omega, pitch, coefficients=True, derivatives=True)
print(out.d["P", "chord"].shape)   # one row for each case, one column for each station
print(out.d["CT", "precone"])      # one value for each case, per degree
# 1 ---------

# 2 ---------
h = 1e-4
up, down = (rotor(precone=2.5 + s * h).evaluate(U, Omega, pitch) for s in (1, -1))
print("dP/dprecone:", out.d["P", "precone"], "finite differences:", (up.P - down.P) / (2 * h))

step = np.zeros(17)
step[12] = h
blades = rotor(), rotor()
blades[0].chord, blades[1].chord = chord + step, chord - step
up, down = (blade.evaluate(U, Omega, pitch) for blade in blades)
print("dP/dchord_12:", out.d["P", "chord"][:, 12], "finite differences:", (up.P - down.P) / (2 * h))
# 2 ---------
