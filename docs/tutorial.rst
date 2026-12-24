.. _tutorial-label:

Tutorial
--------

The examples are in ``docs/examples`` and can be run as they are.  They share the NREL 5-MW rotor:

.. literalinclude:: examples/nrel5mw.py

NREL 5-MW
^^^^^^^^^

Loads along the blade at one operating point:

.. literalinclude:: examples/example.py
    :start-after: # 1 ---------
    :end-before: # 1 ---------

Forces, moments and power are averages over one revolution:

.. literalinclude:: examples/example.py
    :start-after: # 2 ---------
    :end-before: # 2 ---------

Many cases are computed with one call:

.. literalinclude:: examples/example.py
    :start-after: # 3 ---------
    :end-before: # 3 ---------

Output:

.. code-block:: text

   angle of attack (deg): [57.69 42.92 31.99 13.63  9.03  7.27  5.85  4.82  4.55  4.29  4.4   4.95
     5.07  5.23  5.29  5.18  4.94]
   P = 3525.4 kW, T = 581.4 kN
   CP = 0.4625, CT = 0.7628, CQ = 0.0613

All options of the rotor are listed in :ref:`documentation`.

Precurve
^^^^^^^^

``precurve`` and ``precurve_tip`` are the positions of the sections and of the tip in the x direction of the :ref:`blade coordinate system <azimuth_blade_coord>`, as ``r`` and ``Rtip`` are in the z direction.  ``presweep`` and ``presweep_tip`` are those in the y direction.  It is best to use no precone together with precurve, because precone changes the rotor diameter.

.. literalinclude:: examples/precurve.py
    :start-after: # 1 ---------
    :end-before: # 1 ---------

.. code-block:: text

   straight: CP = 0.4642, CT = 0.7699
   curved: CP = 0.3610, CT = 0.6532

Derivatives
^^^^^^^^^^^

With ``derivatives=True`` the results have a dictionary ``d`` with an item for each output and input.  Units are those of the inputs, so derivatives with respect to angles are per degree.

.. literalinclude:: examples/gradients.py
    :start-after: # 1 ---------
    :end-before: # 1 ---------

.. literalinclude:: examples/gradients.py
    :start-after: # 2 ---------
    :end-before: # 2 ---------

.. code-block:: text

   (2, 17)
   [-0.00077862 -0.00077154]
   dP/dprecone: [ -5790.57074776 -11272.8954317 ] finite differences: [ -5790.57075316 -11272.89543394]
   dP/dchord_12: [-847.81508214  835.78706692] finite differences: [-847.8150866   835.78705788]

With ``table_derivatives=True`` there are also items such as ``d["P", "cl"]`` for the airfoil tables, with one axis each for station, angle of attack, Reynolds number and Mach number.  This needs airfoils with ``fit="local"``.

Propellers and hover
^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: examples/propeller.py
    :start-after: # 1 ---------
    :end-before: # 1 ---------

.. code-block:: text

   efficiency: [0.433 0.689 0.813]  thrust (N): [811.1 584.4 300.5]
   figure of merit: 0.744

Twist design and OpenMDAO
^^^^^^^^^^^^^^^^^^^^^^^^^

Twist for the best lift to drag ratio of each section follows from the equations directly.  This is not the twist for the most power if the chord is given, which an optimization finds:

.. literalinclude:: examples/twist_design.py
    :start-after: # 1 ---------
    :end-before: # 1 ---------

.. literalinclude:: examples/twist_design.py
    :start-after: # 2 ---------
    :end-before: # 2 ---------

.. code-block:: text

   twist (deg): [20.   20.   20.   20.    6.25  0.41  2.13  1.44 -0.18  4.89  3.85 -4.8
    -5.05 -5.18 -5.24 -5.26 -5.01]
   CP before: 0.4784
   CP after:  0.4865
