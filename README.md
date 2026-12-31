# CCBlade

Blade element momentum (BEM) analysis of wind turbines, propellers and helicopter rotors that always converges, is fast, and gives exact derivatives of every output with respect to every input.

Version 2 is a rewrite with a C++ core. It has the features of the earlier CCBlade, of the version inside [WISDEM](https://github.com/NLRWindSystems/WISDEM) and of [CCBlade.jl](https://github.com/byuflowlab/CCBlade.jl), needs no Fortran compiler, and builds on Linux, macOS and Windows. The Python interface is new: see [moving from version 1](docs/migration.rst).

```python
import ccblade

airfoil = ccblade.Airfoil.from_file("DU21_A17.dat")       # AeroDyn, CCBlade.jl or plain columns
rotor = ccblade.Rotor(r, chord, theta, airfoil, Rhub=1.5, Rtip=63.0, B=3, precone=2.5, tilt=-5.0, shear=0.2, hub_height=90.0)

out = rotor.evaluate(U=[8.0, 10.0], Omega=[9.2, 11.4], pitch=0.0, coefficients=True, derivatives=True)
out.P, out.CP                 # power and power coefficient of both cases
out.d["CP", "chord"]          # derivatives with respect to the chord of each station

loads = rotor.loads(U=10.0, Omega=11.4, pitch=0.0, azimuth=90.0)
loads.Np, loads.alpha         # normal force and angle of attack along the blade
```

Units are SI, with angles in degrees and rotor speed in rpm.

## Features

- **Rotors**: precurve, presweep, precone, tilt, yaw, wind shear, wind speeds per station, averages over the revolution
- **Operation**: turbines, propellers and hover, parked rotors, reversed wind and reversed rotation, all with the same equations
- **Models**: tip and hub loss, wake swirl, high induction, Reynolds and Mach number effects, stall delay by rotation, skewed wake (off by default). Each can be switched.
- **Results**: loads along the blade; power, forces, moments and root bending moment; turbine, propeller and helicopter coefficients
- **Derivatives**: exact, with respect to geometry, operation, air properties and airfoil tables
- **Design**: twist for wanted angles of attack, for the best lift to drag ratio or for a margin to stall
- **Airfoils**: `Polar` and `PolarSet` for reading, blending, rotational correction, extrapolation to 360 degrees and unsteady parameters
- **OpenMDAO**: components for loads, performance and twist design in `ccblade.omdao`

## Installation

Version 2 is not released yet. From a copy of the repository:

    pip install .

This needs a C++ compiler. With conda, everything including the compiler comes from conda-forge:

    conda env create -f environment.yml
    conda activate ccblade
    pip install . --no-build-isolation --no-deps

CCBlade needs only `numpy` and `scipy`; `openmdao` is needed for `ccblade.omdao`.

## Tests

    pip install ".[test]"
    pytest

The tests compare with results of WISDEM and CCBlade.jl, with published turbines, propellers and hovering rotors, and all derivatives with the complex step method, which is exact to rounding, and with finite differences.

For development, `make` builds the extension in place, and `make test` runs the tests with it.

## Documentation

The [`docs`](docs) folder has a [tutorial](docs/tutorial.rst), the [theory](docs/theory.rst), a guide for [moving from version 1](docs/migration.rst), and runnable [examples](docs/examples).

## Part of the WETO Stack

CCBlade is primarily developed with the support of the U.S. Department of Energy and is part of the [WETO Software Stack](https://nrel.github.io/WETOStack). For more information and other integrated modeling software, see:
- [Portfolio Overview](https://nrel.github.io/WETOStack/portfolio_analysis/overview.html)
- [Entry Guide](https://nrel.github.io/WETOStack/_static/entry_guide/index.html)
- [Systems Engineering Workshop](https://nrel.github.io/WETOStack/workshops/user_workshops_2024.html#systems-engineering)

Author: [NREL WISDEM Team](mailto:systems.engineering@nrel.gov). Please report problems at <https://github.com/NLRWindSystems/CCBlade/issues>.
