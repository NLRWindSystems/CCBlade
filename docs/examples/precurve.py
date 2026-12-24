"""A strongly curved downwind blade."""
import numpy as np

from nrel5mw import rotor

# 1 ---------
curved = rotor(precone=0.0, precurve=np.linspace(0, 4.9, 17) ** 2, precurve_tip=25.0)
straight = rotor(precone=0.0)
for name, x in (("straight", straight), ("curved", curved)):
    out = x.evaluate(10.0, 11.6, coefficients=True)
    print("{}: CP = {:.4f}, CT = {:.4f}".format(name, out.CP, out.CT))
# 1 ---------
