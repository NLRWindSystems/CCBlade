.. _documentation:

Reference
---------

Rotor
^^^^^

.. autoclass:: ccblade.Rotor
    :members: loads, sensitivities, evaluate, design_twist, design_alpha, loads_from_velocity, rotor_speed, sectors, R

.. autoclass:: ccblade.Results

Airfoil
^^^^^^^

.. autoclass:: ccblade.Airfoil
    :members:

Polars
^^^^^^

.. autoclass:: ccblade.Polar
    :members: correction3D, extrapolate, blend, unsteadyParams, unsteadyparam, alpha0, cl_max, linear_region, cl_linear_slope, to_degrees

.. autoclass:: ccblade.PolarSet
    :members:

.. automodule:: ccblade.polar
    :members: read_polar, write_ccblade_jl, viterna, blend, thicknessinterp_from_one_set, unsteady_coefficients, xfoil_flap

OpenMDAO
^^^^^^^^

.. automodule:: ccblade.omdao
    :members: Geometry, Loads, Sensitivities, Performance, TwistDesign
