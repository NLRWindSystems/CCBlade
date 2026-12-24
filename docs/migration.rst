.. _migration:

Moving from version 1
---------------------

The names below are those of CCBlade 1.x and of ``wisdem.ccblade``.  Results are those of WISDEM except for the corrections in the changelog.

.. list-table::
    :header-rows: 1

    * - before
      - now
    * - ``CCAirfoil(alpha, Re, cl, cd, cm)``
      - ``Airfoil(alpha, cl, cd, cm, Re=Re)``
    * - ``CCAirfoil.initFromAerodynFile(name)``
      - ``Airfoil.from_file(name)``
    * - ``airfoil.evaluate(alpha, Re)``
      - ``airfoil.evaluate(alpha, Re)``, always with cm, also for arrays
    * - ``airfoil.max_eff(Re)``, ``awayfromstall(Re, margin)``
      - ``airfoil.max_efficiency(Re)``, ``away_from_stall(margin, Re)``
    * - ``airfoil.eval_unsteady(...)``, ``af_flap_coords(...)``
      - ``ccblade.polar.unsteady_coefficients(...)``, ``xfoil_flap(...)``
    * - ``CCBlade(r, chord, theta, af, Rhub, Rtip, B, rho, mu, ...)``
      - ``Rotor(r, chord, theta, af, Rhub, Rtip, B, rho=rho, mu=mu, ...)``; all further arguments by name
    * - ``shearExp``, ``hubHt``, ``nSector``
      - ``shear``, ``hub_height``, ``n_sector``
    * - ``precurveTip``, ``presweepTip``
      - ``precurve_tip``, ``presweep_tip``
    * - ``tiploss``, ``hubloss``, ``wakerotation``, ``usecd``, ``iterRe``
      - ``tip_loss``, ``hub_loss``, ``swirl``, ``drag``, ``re_iterations``
    * - ``loads, d = rotor.distributedAeroLoads(U, Omega, pitch, azimuth)``
      - ``out = rotor.loads(U, Omega, pitch, azimuth)``
    * - ``out, d = rotor.evaluate(U, Omega, pitch, coefficients=True)``
      - ``out = rotor.evaluate(U, Omega, pitch, coefficients=True)``
    * - ``loads["Cl"]``, ``["Cd"]``, ``["Cn"]``, ``["Ct"]``
      - ``out.cl``, ``out.cd``, ``out.cn``, ``out.ct``
    * - ``CCBlade(..., derivatives=True)``, ``d["dP"]["dchord"]``
      - ``evaluate(..., derivatives=True)``, ``out.d["P", "chord"]``
    * - ``d["dP"]["dUinf"]``: a square matrix
      - ``out.d["P", "U"]``: one value per case
    * - ``rotor.inverse_analysis = True`` and ``alpha``, ``cl``, ``cd``
      - ``rotor.design_twist(U, Omega, pitch, alpha=alpha)``
    * - ``airfoilprep.Polar(Re, alpha, cl, cd, cm)``
      - ``Polar(Re=Re, alpha=alpha, cl=cl, cd=cd, cm=cm)``
    * - ``airfoilprep.Airfoil(polars)``, ``getPolar``, ``createDataGrid``
      - ``PolarSet(polars)``, ``at``, ``grid``
    * - ``polar.correction3D(...)`` of ``airfoilprep``
      - the same with ``drag_method="DuSelig"``, ``blending_method="quadratic"``, ``max_cl_corr=None``
    * - ``CCBladeGeometry``, ``CCBladeLoads``, ``CCBladeEvaluate``, ``CCBladeTwist``
      - ``ccblade.omdao``: ``Geometry``, ``Loads``, ``Performance``, ``TwistDesign``

From CCBlade.jl
^^^^^^^^^^^^^^^

``Rotor``, ``Section`` and ``OperatingPoint`` are combined in ``Rotor`` and the arguments of ``loads``; ``loads_from_velocity`` takes velocities at each section.  Results agree with ``fit="akima"`` and ``buhl_with_loss=False``.  These differences remain:

- CCBlade.jl leaves out swirl if the wind speed is exactly zero, which makes a small jump.  ``swirl=False`` reproduces its hover results.
- The drag correction for rotation is a function of the angle of attack, as in AirfoilPrep, instead of the inflow angle, for which it has a pole near 97 degrees.
- By default a rotor that stands still has no induced velocities.  Use ``induction=True`` to include them.

.. list-table::
    :header-rows: 1

    * - CCBlade.jl
      - Python
    * - ``AlphaAF``, ``AlphaReAF``, ``AlphaMachAF``, ``AlphaReMachAF``
      - ``Airfoil(..., Re=..., Mach=..., fit="akima")``
    * - ``SimpleAF``, a function
      - ``Airfoil.simple``, ``Airfoil.from_function``
    * - ``PrandtlGlauert()``, ``SkinFriction(Re0, p)``, ``DuSeligEggers(a, b, d)``
      - ``prandtl_glauert=True``, ``skin_friction=(Re0, p)``, ``rotational_augmentation=(a, b, d)``
    * - ``PrandtlTip()``, ``tip=nothing``
      - ``hub_loss=False``, ``tip_loss=False, hub_loss=False``
    * - ``nondim(..., "propeller")``
      - ``evaluate(..., coefficients="propeller")``
    * - ``viterna``
      - ``ccblade.polar.viterna``
