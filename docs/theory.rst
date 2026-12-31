.. _theory:

Theory
------

.. note::

    Only an overview of the theory is included here; details can be found in Ning :cite:`Ning2013A-simple-soluti`.

The rotor aerodynamic analysis is based on blade element momentum (BEM) theory.  Using BEM theory in a gradient-based rotor optimization problem can be challenging because of occasional convergence difficulties of the BEM equations.  The standard approach to solving the BEM equations is to arrange the equations as functions of the axial and tangential induction factors and solve the fixed-point problem:

.. math::

    (a, a^\prime) = f_{fp}(a, a^\prime)

using either fixed-point iteration, Newton's method, or a related fixed-point algorithm.  An alternative approach is to use nonlinear optimization to minimize the sum of the squares of the residuals of the induction factors (or normal and tangential loads).  Although these approaches are generally successful, they suffer from instabilities and failure to converge in some regions of the design space.  Thus, they require increased complexity and/or heuristics (but may still not converge).

The new BEM methodology transforms the two-variable, fixed-point problem into an equivalent one-dimensional root-finding problem.  This is enormously beneficial as methods exist for one-dimensional root-finding problems that are guaranteed to converge as long as an appropriate bracket can be found.  The key insight to this reduction is to use the local inflow angle :math:`\phi` and the magnitude of the inflow velocity :math:`W` as the two unknowns in specifying the inflow conditions, rather than the traditional axial and tangential induction factors (see :numref:`inflow-fig`).

.. _inflow-fig:

.. figure:: /images/inflow.*
    :width: 5in
    :align: center

    Parameters specifying inflow conditions of a rotating blade section.


This approach allows the BEM equations to be reduced to a one-dimensional residual function as a function of :math:`\phi`:

.. math::
    R(\phi) = \frac{\sin\phi}{1-a(\phi)} - \frac{\cos\phi}{\lambda_r (1+a^\prime(\phi))}  = 0



:numref:`f-fig` shows the typical behavior of :math:`R(\phi)` over the range :math:`\phi \in (0, \pi/2]`.  Almost all solutions for wind turbines fall within this range (for the provable convergence properties to be true, solutions outside of this range must also be considered).  The referenced paper :cite:`Ning2013A-simple-soluti` demonstrates through mathematical proof that the methodology will always find a bracket to a zero of :math:`R(\phi)` without any singularities in the interior.  This proof, along with existing proofs for root-finding methods like Brent's method :cite:`Brent1971An-algorithm-wi`, implies that a solution is guaranteed.  Furthermore, not only is the solution guaranteed, but it can be found efficiently and in a continuous manner.  This behavior allows the use of gradient-based algorithms to solve rotor optimization problems much more effectively than with traditional BEM solution approaches.


.. _f-fig:

.. figure:: /images/f.*
    :width: 5in
    :align: center

    Residual function of BEM equations using new methodology.  Solution point is where :math:`R(\phi) = 0`.



Any corrections to the BEM method can be used with this methodology (e.g., finite number of blades and skewed wake) as long as the axial induction factor can be expressed as a function of :math:`\phi` (either explicitly or through a numerical solution).  CCBlade chooses to include both hub and tip losses using Prandtl's method :cite:`glauert1935airplane` and a high-induction factor correction by Buhl :cite:`Buhl2005A-new-empirical`.  Drag is included in the computation of the induction factors.  However, all of these options can be toggled on or off.

.. For a given wind speed, a spline is fit to the normal and tangential forces along the radial discretization of the blade before integrating for thrust and torque.  This allows for smoother variation in thrust and torque for improved gradient estimation.

Version 2 writes the same equation without poles.  With the local solidity :math:`\sigma^\prime`, the loss factor :math:`F` and the force coefficients :math:`c_n` (thrust) and :math:`c_t` in the propeller convention of :cite:`Ning2021`,

.. math::
    R(\phi) = V_y \sin\phi \, D(\phi) - V_x \left(\cos\phi + \frac{\sigma^\prime c_t}{4 F |\sin\phi|}\right) = 0,
    \qquad D = 1 - \frac{\sigma^\prime c_n}{4 F \sin\phi |\sin\phi|}

in the momentum region.  In the region of high induction :math:`D` follows from Buhl's fit.  Nothing is divided by :math:`V_x` or :math:`V_y`, so hover, parked rotors and reversed flow need no special equations.  The solution is searched in the quadrant of the undisturbed inflow first and then in the others.

A section that has drag but no thrust, such as a cylinder in hover, has no solution.  Its loads are computed without induced velocities, and ``status`` is 4.

A rotor that stands still has no wake in the sense of momentum theory, and by default no induced velocities are used for it.

The wake of a tilted or yawed rotor leans to one side, where it induces more velocity.  With the option ``skewed_wake`` the axial induction factor of the solution is corrected as in AeroDyn, after Glauert and Pitt and Peters,

.. math::
    a_\text{skew} = a \left(1 + K \tan\frac{\chi}{2} \, \frac{r}{R_\text{tip}} \cos\psi\right), \qquad \chi = (1 + 0.6 a) \, \chi_0, \qquad K = \frac{15 \pi}{32}

where :math:`\chi_0` is the angle between wind and shaft and :math:`\psi` the azimuth from the side to which the wake leans.  The inflow angle, the airfoil coefficients and the loads follow from the corrected value.  The option is off by default.

Derivatives
^^^^^^^^^^^

The residual, the outputs, the wind components and the integrals are written for dual numbers, which carry exact partial derivatives along with each value.  The solver itself is not differentiated: for an output :math:`f(x, \phi)` at the solution

.. math::
    \frac{df}{dx_i} = \frac{\partial f}{\partial x_i} - \frac{\partial f}{\partial \phi} \frac{\partial R}{\partial x_i} / \frac{\partial R}{\partial \phi}

The core also takes complex numbers.  With an imaginary step :math:`h = 10^{-40}`

.. math::
    \frac{df}{dx} = \frac{\operatorname{Im} f(x + i h)}{h}

is exact to rounding, because nothing is subtracted, and independent of the dual numbers.  The tests compare the two for every derivative.  In OpenMDAO this is ``check_partials(method="cs")`` and ``check_totals(method="cs")``, after ``setup(force_alloc_complex=True)``.  Complex step runs the same formulas, so a smaller set of tests with finite differences of real results is kept.

.. bibliography:: references.bib
    :style: unsrt
