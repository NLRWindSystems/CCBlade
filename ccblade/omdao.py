"""OpenMDAO components with exact partial derivatives.

- `Geometry`: rotor radius and diameter
- `Loads`: loads along one blade
- `Sensitivities`: changes of the loads along one blade with wind, motion and pitch, for linear dynamics
- `Performance`: power, forces and moments for a number of operating points
- `TwistDesign`: twist for wanted angles of attack

All rotor components share the inputs of the blade and take the arguments of `ccblade.Rotor` that are not physical
inputs, such as `B`, `n_sector` or `re_iterations`, in the option `rotor_options`.  Airfoils are either inputs
(option `airfoil_alpha`, with tables of shape (n_span, alpha, Re)), or fixed objects (option `airfoils`).
"""

import numpy as np
import openmdao.api as om

from .airfoil import Airfoil
from .rotor import DEG, SENSITIVITIES, Rotor

_VECTORS = dict(r="m", chord="m", theta="deg", precurve="m", presweep="m")
_SCALARS = dict(Rhub=(1.0, "m"), Rtip=(50.0, "m"), precone=(0.0, "deg"), tilt=(0.0, "deg"), yaw=(0.0, "deg"), hub_height=(80.0, "m"),
                shear=(0.0, None), precurve_tip=(0.0, "m"), presweep_tip=(0.0, "m"), rho=(1.225, "kg/m**3"), mu=(1.81206e-5, "kg/(m*s)"),
                sound=(340.3, "m/s"))
_LOADS = dict(Np="N/m", Tp="N/m", Mp="N", a=None, ap=None, alpha="deg", phi="deg", W="m/s", Re=None, cl=None, cd=None, cm=None, cn=None, ct=None)
_TOTALS = dict(P="W", T="N", Y="N", Z="N", Q="N*m", My="N*m", Mz="N*m", Mb="N*m")
_COEFFICIENTS = dict(turbine=("CP", "CT", "CY", "CZ", "CQ", "CMy", "CMz", "CMb"), propeller=("eff", "CT", "CQ", "CP"),
                     helicopter=("FM", "CT", "CQ", "CP"))


class Geometry(om.ExplicitComponent):
    """Rotor radius and diameter.

    With `precurve_in_radius` the tip precurve counts: R = Rtip cos(precone) + precurve_tip sin(precone).
    `Rotor` and WISDEM use R = Rtip cos(precone) in tip speed ratios and coefficients.
    """

    def initialize(self):
        self.options.declare("precurve_in_radius", default=False, types=bool)

    def setup(self):
        self.add_input("Rtip", 50.0, units="m")
        self.add_input("precone", 0.0, units="deg")
        self.add_input("precurve_tip", 0.0, units="m")
        self.add_output("R", 50.0, units="m")
        self.add_output("diameter", 100.0, units="m")
        self.declare_partials("*", "*")

    def compute(self, inputs, outputs):
        Rtip, a, x = (inputs[k].item() for k in ("Rtip", "precone", "precurve_tip"))
        x *= self.options["precurve_in_radius"]
        outputs["R"] = Rtip * np.cos(a * DEG) + x * np.sin(a * DEG)
        outputs["diameter"] = 2 * outputs["R"]

    def compute_partials(self, inputs, partials):
        Rtip, a, x = (inputs[k].item() for k in ("Rtip", "precone", "precurve_tip"))
        on = float(self.options["precurve_in_radius"])
        for of, f in (("R", 1.0), ("diameter", 2.0)):
            partials[of, "Rtip"] = f * np.cos(a * DEG)
            partials[of, "precurve_tip"] = f * on * np.sin(a * DEG)
            partials[of, "precone"] = f * (-Rtip * np.sin(a * DEG) + on * x * np.cos(a * DEG)) * DEG


class _RotorComponent(om.ExplicitComponent):
    fixed = ()  # blade inputs that a component does not have

    def initialize(self):
        o = self.options
        o.declare("n_span", types=int, desc="number of stations")
        o.declare("rotor_options", default={}, types=dict, desc="further arguments of Rotor")
        o.declare("airfoils", default=None, desc="fixed airfoils: one object or a list")
        o.declare("airfoil_alpha", default=None, desc="angles of attack (deg) if the tables are inputs")
        o.declare("airfoil_Re", default=[1e6], desc="Reynolds numbers of the tables")
        o.declare("airfoil_fit", default=None, desc="fit of `Airfoil`; by default 'local' if table derivatives are on, else 'smooth'")
        o.declare("airfoil_derivatives", default=False, types=bool, desc="partial derivatives with respect to the tables")

    def _blade_inputs(self):
        n, o = self.options["n_span"], self.options
        if (o["airfoils"] is None) == (o["airfoil_alpha"] is None):
            raise ValueError("give one of the options airfoils and airfoil_alpha")
        self._wrt = []
        for k, u in _VECTORS.items():
            if k not in self.fixed:
                self.add_input(k, np.linspace(1.0, 50.0, n) if k == "r" else np.full(n, float(k == "chord")), units=u)
                self._wrt.append(k)
        for k, (v, u) in _SCALARS.items():
            self.add_input(k, v, units=u)
            self._wrt.append(k)
        self._tables = []
        if o["airfoil_alpha"] is not None:
            shape = (n, len(o["airfoil_alpha"]), len(o["airfoil_Re"]))
            for k in ("cl", "cd", "cm"):
                self.add_input("airfoil_" + k, np.full(shape, 0.01 * (k == "cd")))
            if o["airfoil_derivatives"]:
                self._tables = ["cl", "cd", "cm"]

    def _rotor(self, inputs):
        o = self.options
        airfoils = o["airfoils"]
        if airfoils is None:
            fit = o["airfoil_fit"] or ("local" if o["airfoil_derivatives"] else "smooth")
            airfoils = [Airfoil(o["airfoil_alpha"], *(inputs["airfoil_" + k][i] for k in ("cl", "cd", "cm")), Re=o["airfoil_Re"], fit=fit)
                        for i in range(o["n_span"])]
        k = {name: inputs[name].item() for name in _SCALARS}
        k.update({name: inputs[name] if name not in self.fixed else np.zeros(o["n_span"]) for name in _VECTORS})
        return Rotor(airfoils=airfoils, **{**k, **o["rotor_options"]})

    def _cached(self, inputs, derivatives, function):
        """Results for these inputs; the derivatives of the last point are kept."""
        key = tuple(inputs[k].tobytes() for k in inputs)
        if getattr(self, "_key", None) != key or (derivatives and self._result.d is None):
            self._result = function(self._rotor(inputs), derivatives)
            self._key = key
        return self._result

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_key", None)
        return state


class Loads(_RotorComponent):
    """Loads and flow along one blade at one operating point; see `Rotor.loads` for the outputs."""

    def initialize(self):
        super().initialize()
        self.options.declare("outputs", default=("Np", "Tp"), desc="names of results: " + ", ".join(_LOADS))
        self.options.declare("wind_per_station", default=False, types=bool, desc="U has one value per station")

    def setup(self):
        self._blade_inputs()
        n = self.options["n_span"]
        self.add_input("U", np.full(n if self.options["wind_per_station"] else 1, 10.0), units="m/s")
        self.add_input("Omega", 10.0, units="rpm")
        self.add_input("pitch", 0.0, units="deg")
        self.add_input("azimuth", 0.0, units="deg")
        self._wrt += ["U", "Omega", "pitch", "azimuth"]
        for of in self.options["outputs"]:
            self.add_output(of, np.zeros(n), units=_LOADS[of])
            self.declare_partials(of, self._wrt)
            for t in self._tables:
                self.declare_partials(of, "airfoil_" + t)

    def _solve(self, inputs, derivatives):
        U = inputs["U"] if self.options["wind_per_station"] else inputs["U"].item()
        case = [inputs[k].item() for k in ("Omega", "pitch", "azimuth")]
        return self._cached(inputs, derivatives, lambda rotor, d: rotor.loads(U, *case, derivatives=d, table_derivatives=d and bool(self._tables)))

    def compute(self, inputs, outputs):
        out = self._solve(inputs, False)
        for of in self.options["outputs"]:
            outputs[of] = out[of]

    def compute_partials(self, inputs, partials):
        d, n = self._solve(inputs, True).d, self.options["n_span"]
        for of in self.options["outputs"]:
            for wrt in self._wrt:
                partials[of, wrt] = d[of, wrt].reshape(n, -1)
            for t in self._tables:
                partials[of, "airfoil_" + t] = d[of, t].reshape(n, -1)


class Sensitivities(_RotorComponent):
    """Changes of the loads along one blade with velocity and pitch, for linear dynamics; see `Rotor.sensitivities`.

    Inputs have a value for each of the `n_cases` combinations of wind, rotor speed, pitch and azimuth, and outputs have
    the shape (n_cases, n_span).  With `wind_per_station`, U has that shape too.  Airfoils should be smooth.
    """

    def initialize(self):
        super().initialize()
        self.options.declare("n_cases", default=1, types=int)
        self.options.declare("outputs", default=SENSITIVITIES[:6] + ("Np", "Tp"), desc="names of results")
        self.options.declare("wind_per_station", default=False, types=bool, desc="U has one value per station")

    def setup(self):
        if self.options["airfoil_derivatives"]:
            raise ValueError("Sensitivities has no derivatives with respect to airfoil tables")
        self._blade_inputs()
        m, n, wide = self.options["n_cases"], self.options["n_span"], self.options["wind_per_station"]
        self._cases = dict(U="m/s", Omega="rpm", pitch="deg", azimuth="deg")
        for (k, u), v in zip(self._cases.items(), (10.0, 10.0, 0.0, 0.0)):
            self.add_input(k, np.full((m, n) if wide and k == "U" else m, v), units=u)
        rows, i = np.arange(m * n), np.repeat(np.arange(m), n)
        case, station = np.repeat(np.arange(m), n), np.tile(np.arange(n), m)
        # a section depends on its own properties and, through the angle of a curved blade, on the places of its neighbours
        near = [(j, k) for j in range(n) for k in range(n) if abs(j - k) <= 2 or k in (0, n - 1)]
        a, b = np.array(near).T
        self._near = a, b
        for of in self.options["outputs"]:
            units = ("N" if "Mp" in of else "N/m") + ("" if of[0] != "d" else "/deg" if of.endswith("pitch") else "*s/m")
            self.add_output(of, np.zeros((m, n)), units=units)
            for wrt in self._wrt:
                if wrt in ("r", "precurve", "presweep"):
                    self.declare_partials(of, wrt, rows=(np.arange(m)[:, None] * n + a).ravel(), cols=np.tile(b, m))
                elif wrt in _VECTORS:
                    self.declare_partials(of, wrt, rows=rows, cols=station)
                else:
                    self.declare_partials(of, wrt)
            for wrt in self._cases:
                self.declare_partials(of, wrt, rows=rows, cols=rows if wide and wrt == "U" else i)
        self._at = case, station

    def _solve(self, inputs, derivatives):
        wide = self.options["wind_per_station"]
        U = inputs["U"].reshape(self.options["n_cases"], -1) if wide else inputs["U"].ravel()
        case = [inputs[k].ravel() for k in ("Omega", "pitch", "azimuth")]
        return self._cached(inputs, derivatives, lambda rotor, d: rotor.sensitivities(U, *case, derivatives=d))

    def compute(self, inputs, outputs):
        out = self._solve(inputs, False)
        for of in self.options["outputs"]:
            outputs[of] = out[of]

    def compute_partials(self, inputs, partials):
        d, (case, station) = self._solve(inputs, True).d, self._at
        for of in self.options["outputs"]:
            for wrt in self._wrt:
                x = d[of, wrt]
                if wrt in ("r", "precurve", "presweep"):
                    partials[of, wrt] = x[:, self._near[0], self._near[1]].ravel()
                elif wrt in _VECTORS:
                    partials[of, wrt] = x[case, station, station]
                else:
                    partials[of, wrt] = x.reshape(-1, 1)
            for wrt in self._cases:
                x = d[of, wrt]
                partials[of, wrt] = x[case, station, station] if x.ndim == 3 else x.ravel()


class Performance(_RotorComponent):
    """Power, forces, moments and coefficients at `n_cases` operating points; see `Rotor.evaluate`."""

    def initialize(self):
        super().initialize()
        self.options.declare("n_cases", default=1, types=int)
        self.options.declare("coefficients", default="turbine", values=["turbine", "propeller", "helicopter", None])
        self.options.declare("outputs", default=None, desc="names of results; by default all")

    def setup(self):
        self._blade_inputs()
        m, o = self.options["n_cases"], self.options
        self._cases = dict(U="m/s", Omega="rpm", pitch="deg")
        for (k, u), v in zip(self._cases.items(), (10.0, 10.0, 0.0)):
            self.add_input(k, np.full(m, v), units=u)
        names = list(_TOTALS) + list(_COEFFICIENTS.get(o["coefficients"], ()))
        self._names = names if o["outputs"] is None else list(o["outputs"])
        i = np.arange(m)
        for of in self._names:
            self.add_output(of, np.zeros(m), units=_TOTALS.get(of))
            self.declare_partials(of, self._wrt)
            self.declare_partials(of, list(self._cases), rows=i, cols=i)
            for t in self._tables[:2]:
                self.declare_partials(of, "airfoil_" + t)

    def _solve(self, inputs, derivatives):
        case = [inputs[k].ravel() for k in self._cases]
        return self._cached(inputs, derivatives, lambda rotor, d: rotor.evaluate(
            *case, coefficients=self.options["coefficients"], derivatives=d, table_derivatives=d and bool(self._tables)))

    def compute(self, inputs, outputs):
        out = self._solve(inputs, False)
        for of in self._names:
            outputs[of] = out[of]

    def compute_partials(self, inputs, partials):
        d, m = self._solve(inputs, True).d, self.options["n_cases"]
        for of in self._names:
            for wrt in self._wrt:
                partials[of, wrt] = d[of, wrt].reshape(m, -1)
            for wrt in self._cases:
                partials[of, wrt] = d[of, wrt]
            for t in self._tables[:2]:
                partials[of, "airfoil_" + t] = d[of, t].reshape(m, -1)


class TwistDesign(_RotorComponent):
    """Twist that gives the angles of attack `alpha` at one operating point; see `Rotor.design_twist`."""

    fixed = ("theta",)

    def initialize(self):
        super().initialize()
        self.options.declare("max_twist", default=None, desc="limit at the root (deg)")

    def setup(self):
        if self.options["airfoil_derivatives"]:
            raise ValueError("TwistDesign has no derivatives with respect to airfoil tables")
        self._blade_inputs()
        n = self.options["n_span"]
        self.add_input("alpha", np.full(n, 5.0), units="deg")
        self.add_input("U", 10.0, units="m/s")
        self.add_input("Omega", 10.0, units="rpm")
        self.add_input("pitch", 0.0, units="deg")
        self._wrt += ["alpha", "U", "Omega", "pitch"]
        self.add_output("theta", np.zeros(n), units="deg")
        self.declare_partials("theta", self._wrt)

    def _solve(self, inputs, derivatives):
        case = [inputs[k].item() for k in ("U", "Omega", "pitch")]
        return self._cached(inputs, derivatives, lambda rotor, d: rotor.design_twist(
            *case, alpha=inputs["alpha"], max_twist=self.options["max_twist"], derivatives=d))

    def compute(self, inputs, outputs):
        outputs["theta"] = self._solve(inputs, False).theta

    def compute_partials(self, inputs, partials):
        d = self._solve(inputs, True).d
        for wrt in self._wrt:
            partials["theta", wrt] = d["theta", wrt].reshape(self.options["n_span"], -1)
