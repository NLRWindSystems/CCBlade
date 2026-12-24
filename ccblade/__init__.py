"""Blade element momentum analysis of wind turbines, propellers and helicopter rotors with exact derivatives."""

from .airfoil import Airfoil
from .polar import Polar, PolarSet, read_polar
from .rotor import Results, Rotor

__version__ = "2.0.0.dev0"
__all__ = ["Airfoil", "Polar", "PolarSet", "Results", "Rotor", "read_polar"]
