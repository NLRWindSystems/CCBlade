"""Twist for the best lift to drag ratio, and an optimization with OpenMDAO."""
import numpy as np
import openmdao.api as om

from ccblade.omdao import Performance
from nrel5mw import airfoils, chord, r, rotor

# 1 ---------
blade = rotor(tilt=0.0, shear=0.0)
Omega = blade.rotor_speed(9.0, 8.0)
design = blade.design_twist(9.0, Omega, alpha="max_efficiency", max_twist=20.0)
print("twist (deg):", design.theta.round(2))
# 1 ---------

# 2 ---------
prob = om.Problem(reports=None)
prob.model.add_subsystem("rotor", Performance(n_span=17, airfoils=airfoils, outputs=["CP"]), promotes=["*"])
prob.model.add_design_var("theta", lower=-10.0, upper=20.0, ref=10.0)
prob.model.add_objective("CP", ref=-0.01)
prob.driver = om.ScipyOptimizeDriver(optimizer="SLSQP", tol=1e-8, disp=False)
prob.setup()
for name, value in dict(r=r, chord=chord, theta=blade.theta, Rhub=1.5, Rtip=63.0, precone=2.5, U=9.0, Omega=Omega).items():
    prob.set_val(name, value)
prob.run_model()
print("CP before: {:.4f}".format(prob.get_val("CP")[0]))
prob.run_driver()
print("CP after:  {:.4f}".format(prob.get_val("CP")[0]))
# 2 ---------
