Introduction
------------

CC stands for continuity and convergence.  CCBlade was made for gradient-based optimization, where smooth results and robust convergence are essential.

Most BEM programs iterate on the induction factors, and all of these iterations fail in some conditions.  CCBlade solves one equation with one unknown, the inflow angle, for which a solution can always be bracketed (see :ref:`theory`).  Lift and drag are smooth functions of the angle of attack, Reynolds number and Mach number, and derivatives are exact.

The core is written in C++.  The Python package adds airfoil preprocessing, twist design and OpenMDAO components.
