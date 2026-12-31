"""All Jacobians against the complex step method, and some against finite differences.

Complex step evaluates the same formulas in complex arithmetic, so it is exact, but it cannot find an error that is in
the formulas themselves or in the choice of a branch.  Finite differences of real results are the check for that.
"""
import numpy as np
import pytest

from ccblade import Airfoil
from ccblade.rotor import SCALARS, VECTORS
from cases import CHORD, CURVED, R, RHUB, RTIP, THETA, complex_step, difference, nrel5mw, polars

BASE = dict(r=R, chord=CHORD, theta=THETA, Rhub=RHUB, Rtip=RTIP, precone=2.5, tilt=-5.0, yaw=7.0, hub_height=90.0, shear=0.2,
            rho=1.225, mu=1.81206e-5, sound=340.0, **CURVED)
CASE = dict(U=10.0, Omega=11.6, pitch=1.0)
ENDS = np.concatenate(([RHUB], R[1:-1], [RTIP]))
# fit="akima" for Reynolds and Mach numbers: tables that depend on both
VARIANTS = {
    "turbine": {},
    "above rated": dict(case=dict(U=20.0, Omega=12.1, pitch=17.5)),
    "high induction": dict(case=dict(U=5.0, Omega=11.6, pitch=-1.0)),
    "high induction, CCBlade.jl": dict(case=dict(U=5.0, Omega=11.6, pitch=-1.0), buhl_with_loss=False),
    "propeller brake": dict(step=3e-4, tol=2e-4, case=dict(U=2.0, Omega=11.6, pitch=-1.0)),
    "sections at the ends": dict(r=ENDS),
    "coarse ends": dict(r=ENDS, end_offset=0.2),
    "Reynolds iterations": dict(re_iterations=3, tables=True),
    "corrections": dict(tables=True, prandtl_glauert=True, skin_friction=(1e7, 0.2), rotational_augmentation=True),
    "no losses": dict(tip_loss=False, hub_loss=False, swirl=False),
    "no drag": dict(drag=False),
    "no induction": dict(induction=False),
    "parked": dict(case=dict(U=40.0, Omega=0.0, pitch=85.0)),
    "parked with induction": dict(case=dict(U=40.0, Omega=0.0, pitch=30.0), induction=True),
    "reversed rotation": dict(case=dict(U=10.0, Omega=-5.0, pitch=0.0)),
    "reversed wind": dict(case=dict(U=-10.0, Omega=8.0, pitch=0.0)),
    "skewed wake": dict(skewed_wake=True, yaw=25.0),
    "skewed wake, above rated": dict(skewed_wake=True, case=dict(U=20.0, Omega=12.1, pitch=17.5)),
    "skewed wake, high induction": dict(skewed_wake=True, re_iterations=2, tables=True, case=dict(U=5.0, Omega=11.6, pitch=-1.0)),
    "skewed wake without skew": dict(skewed_wake=True, tilt=0.0, yaw=0.0),
    "straight, axial": dict(precurve=0 * R, precurve_tip=0.0, presweep=0 * R, presweep_tip=0.0, precone=0.0, tilt=0.0, yaw=0.0, shear=0.0),
    "propeller": dict(turbine=False, case=dict(U=10.0, Omega=11.6, pitch=5.0)),
}


def with_tables(fit="local"):
    """Airfoils that depend on the Reynolds and Mach number."""
    out = []
    grid = np.unique(np.concatenate((np.arange(-180, 181, 10.0), np.arange(-20, 30, 1.0))))
    for p in polars():
        a, Re, cl, cd, cm = p.common_alpha(grid).grid()
        k = 1 + 0.05 * np.arange(3)[:, None] + 0.1 * np.arange(3)[None] ** 2
        out.append(Airfoil(a, cl[..., None] * k, cd[..., None] / k, cm[..., None] * k, Re=[2e6, 8e6, 15e6], Mach=[0.0, 0.2, 0.4], fit=fit))
    return out


def close(exact, approx, scale, tol, what=""):
    err = np.max(np.abs(exact - approx)) / max(np.max(np.abs(approx)), scale)
    assert err < tol, (what, err, exact, approx)


def setup(name):
    v = {k: x for k, x in VARIANTS[name].items() if k not in ("step", "tol")}
    case, airfoils = {**CASE, **v.pop("case", {})}, with_tables() if v.pop("tables", False) else None
    base = {**BASE, **v}
    return (lambda **k: nrel5mw(**{"airfoils": airfoils, **base, **k})), base, case


def same(exact, approx, scale, what="", tol=1e-9):
    """Equal to rounding, relative to the largest value or to scale."""
    err = np.max(np.abs(exact - approx)) / max(np.max(np.abs(approx)), scale)
    assert err < tol, (what, err)


@pytest.mark.parametrize("name", VARIANTS)
def test_rotor(name):
    make, base, case = setup(name)
    kind = "propeller" if name == "propeller" else "turbine"
    f = lambda k, c: make(**k).evaluate(**c, coefficients=kind)
    out, real = make().evaluate(**case, coefficients=kind, derivatives=True), f({}, case)
    for wrt in VECTORS + SCALARS + tuple(case):
        x0 = case[wrt] if wrt in case else base[wrt]
        cs = complex_step(lambda x: f({}, {**case, wrt: x}) if wrt in case else f({wrt: x}, case), x0)
        for of in out:
            size = abs(real[of]) + (1e-2 * abs(real["T"]) if of in "TYZQMyMzMbP" else 1e-3)
            same(out.d[of, wrt], cs[of], 1e-3 * size / max(np.max(np.abs(x0)), 1e-3), (of, wrt),
                 1e-7 if name == "propeller brake" else 1e-9)  # that solution is close to a singular point


@pytest.mark.parametrize("name", VARIANTS)
def test_rotor_finite_differences(name):
    make, base, case = setup(name)
    step, tol = VARIANTS[name].get("step", 1e-5), VARIANTS[name].get("tol", 2e-5)
    kind = "propeller" if name == "propeller" else "turbine"
    f = lambda k, c: make(**k).evaluate(**c, coefficients=kind)
    out = make().evaluate(**case, coefficients=kind, derivatives=True)
    for wrt in VECTORS + SCALARS + tuple(case):
        x0 = case[wrt] if wrt in case else base[wrt]
        fd = difference(lambda x: f({}, {**case, wrt: x}) if wrt in case else f({wrt: x}, case), x0, step)
        for of in out:
            if of == "eff" and out["T"] < 0:
                continue
            if case["Omega"] == 0 and (wrt == "Omega" or of == "P"):  # parked cases have no induction
                continue
            size = abs(out[of]) + (1e-4 * abs(out["T"]) if of in "TYZQMyMzMbP" else 1e-6)
            close(out.d[of, wrt], fd[of], 1e-3 * size / max(np.max(np.abs(x0)), 1e-3), tol, (of, wrt))


@pytest.mark.parametrize("name", ["turbine", "sections at the ends", "Reynolds iterations", "corrections", "reversed wind", "propeller"])
def test_sections(name):
    make, base, case = setup(name)
    case["azimuth"] = 35.0
    out = make().loads(**case, derivatives=True)
    for wrt in VECTORS + SCALARS + tuple(case):
        x0 = case[wrt] if wrt in case else base[wrt]
        f = lambda x: make().loads(**{**case, wrt: x}) if wrt in case else make(**{wrt: x}).loads(**case)
        cs = complex_step(f, x0)
        for of in {of for of, _ in out.d}:
            same(out.d[of, wrt], cs[of], 1e-3 * np.max(np.abs(out[of])) / max(np.max(np.abs(x0)), 1e-3) + 1e-12, (of, wrt))


@pytest.mark.parametrize("corrections", [False, True])
def test_airfoil_tables(corrections):
    af = with_tables()
    options = dict(prandtl_glauert=True, rotational_augmentation=True) if corrections else {}
    U, Omega, pitch = np.array([6.0, 10.0]), np.array([9.0, 11.6]), 1.0
    f = lambda af: nrel5mw(airfoils=af, **options)
    out = f(af).evaluate(U, Omega, pitch, coefficients=True, table_derivatives=True)
    sec = f(af).loads(U, Omega, pitch, table_derivatives=True)
    rng = np.random.default_rng(1)
    for t in ("cl", "cd", "cm"):
        step, h = [rng.normal(size=a.cl.shape) for a in af], 1e-40
        new = []
        for a, d in zip(af, step):
            table = dict(cl=a.cl, cd=a.cd, cm=a.cm)
            table[t] = table[t] + 1j * h * d
            new.append(Airfoil(a.alpha, **table, Re=a.Re, Mach=a.Mach, fit="local", radians=True))
        rotor, step = f(new), np.stack(step)
        if t != "cm":
            cs = rotor.evaluate(U, Omega, pitch, coefficients=True)
            for of in out:
                same(np.tensordot(out.d[of, t], step, 4), cs[of].imag / h, 1e-3 * np.max(np.abs(out[of])), (of, t))
        cs = rotor.loads(U, Omega, pitch)
        for of in {of for of, _ in sec.d}:
            same(np.einsum("miparq,parq->mi", sec.d[of, t], step), cs[of].imag / h, 1e-3 * np.max(np.abs(sec[of])) + 1e-12, (of, t))


def test_complex_values():
    """Complex numbers without imaginary parts give the results of real ones; derivatives of them are refused."""
    a, b = nrel5mw(**CURVED), nrel5mw(precone=2.5 + 0j, **CURVED)
    for name, x in b.evaluate([8.0, 40.0], [9.0, 0.0], 2.0).items():
        np.testing.assert_allclose(x, a.evaluate([8.0, 40.0], [9.0, 0.0], 2.0)[name], rtol=1e-12, atol=1e-6)
        assert np.iscomplexobj(x)
    with pytest.raises(ValueError, match="complex"):
        b.evaluate(8.0, 9.0, derivatives=True)
    af = a.airfoils[-1]
    with pytest.raises(ValueError, match="local"):
        Airfoil(af.alpha, af.cl + 1e-40j, af.cd, radians=True)


def test_wind_speed_per_station():
    rotor = nrel5mw(**CURVED)
    U = 10 + 0.5 * np.sin(R)
    out, sec = rotor.evaluate(U, 11.6, 1.0, derivatives=True), rotor.loads(U, 11.6, 1.0, 20.0, derivatives=True)
    fd, fs = complex_step(lambda x: rotor.evaluate(x, 11.6, 1.0), U), complex_step(lambda x: rotor.loads(x, 11.6, 1.0, 20.0), U)
    for of in out:
        assert out.d[of, "U"].shape == (17,)
        same(out.d[of, "U"], fd[of], 0)
    for of in ("Np", "Tp", "a", "alpha"):
        same(sec.d[of, "U"], fs[of], 0)
    constant = rotor.evaluate(np.full(17, 10.0), 11.6, 1.0)
    assert constant.P == pytest.approx(rotor.evaluate(10.0, 11.6, 1.0).P, rel=1e-12)


@pytest.mark.parametrize("name", ["turbine", "sections at the ends", "propeller"])
def test_twist_design(name):
    make, base, case = setup(name)
    alpha = np.linspace(8.0, 4.0, 17)
    out = make().design_twist(**case, alpha=alpha, derivatives=True)
    for wrt in ("alpha",) + tuple(w for w in VECTORS + SCALARS if w != "theta") + tuple(case):
        x0 = alpha if wrt == "alpha" else case[wrt] if wrt in case else base[wrt]
        f = lambda x: (make(**{wrt: x}) if wrt in base else make()).design_twist(**{**case, "alpha": alpha, **({} if wrt in base else {wrt: x})})
        same(out.d["theta", wrt], complex_step(f, x0)["theta"], 1e-4, wrt)


def test_many_cases():
    """The derivatives of each case are those of the case on its own."""
    rotor = nrel5mw()
    U, Omega = np.array([8.0, 40.0, 12.0]), np.array([9.0, 0.0, 12.0])
    out = rotor.evaluate(U, Omega, 2.0, derivatives=True)
    for i in range(3):
        one = rotor.evaluate(U[i], Omega[i], 2.0, derivatives=True)
        for of in one:
            assert out[of][i] == pytest.approx(one[of], rel=1e-10)
        for key in one.d:
            np.testing.assert_allclose(out.d[key][i], one.d[key], rtol=1e-8, atol=1e-6)


@pytest.mark.parametrize("name", VARIANTS)
def test_sensitivities(name):
    """First derivatives are those of the loads, and second derivatives agree with the complex step method."""
    make, base, case = setup(name)
    case = {**case, "azimuth": 40.0}
    rotor = make()
    out, loads = rotor.sensitivities(**case, derivatives=True), rotor.loads(**case, derivatives=True)
    for f in ("Np", "Tp", "Mp"):
        np.testing.assert_allclose(out[f], loads[f], rtol=1e-12)
        same(out["d%s_dpitch" % f], loads.d[f, "pitch"], 1e-6, f)
    # a small change of the velocities, without going through wind and rotor speed
    ok = out["status"] == 0
    still = case["Omega"] == 0 and rotor.induction is None
    h = 1e-20
    c, d, e = np.radians(base["yaw"]), np.radians(base["tilt"]), np.radians(40.0)
    wind = np.cos(c) * np.sin(d) * np.cos(e) + np.sin(c) * np.sin(e), 1 - (np.cos(c) * np.cos(d)) ** 2
    for i, wrt in enumerate(("Vx", "Vy")):
        V = [out["Vx"] + 0j, out["Vy"] + 0j]
        V[i] = V[i] + 1j * h
        if still:
            break
        x = rotor.loads_from_velocity(*V, case["pitch"], *wind)
        for f in ("Np", "Tp", "Mp"):
            same(out["d%s_d%s" % (f, wrt)][ok], x[f].imag[ok] / h, 1e-6, (f, wrt))
    f = lambda k, c: make(**k).sensitivities(**c)
    names = [k for k in out if k[0] == "d"] + ["Np", "Tp"]
    for wrt in VECTORS + SCALARS + tuple(case):
        x0 = case[wrt] if wrt in case else base[wrt]
        cs = complex_step(lambda x: f({}, {**case, wrt: x}) if wrt in case else f({wrt: x}, case), x0)
        for of in names:
            size = np.max(np.abs(out[of]))
            same(out.d[of, wrt], cs[of], 1e-3 * size / max(np.max(np.abs(x0)), 1e-3) + 1e-12, (of, wrt), tol=1e-8)


def test_sensitivities_by_finite_differences():
    """Real arithmetic only, with several cases at once and smooth airfoils."""
    rotor = nrel5mw(**{**BASE, "airfoils": None})
    U, Omega, pitch, az = np.array([8.0, 11.0, 18.0]), np.array([9.1, 12.0, 12.1]), np.array([0.0, 0.5, 14.9]), np.array([0.0, 120.0, 200.0])
    d = rotor.sensitivities(U, Omega, pitch, az, derivatives=True).d
    for i, wrt in enumerate(("U", "Omega", "pitch", "azimuth")):
        def f(h):
            c = [U, Omega, pitch, az]
            c[i] = c[i] + h
            return rotor.sensitivities(*c)
        h = 1e-4
        a, b, c, e = f(h), f(-h), f(2 * h), f(-2 * h)
        for of in ("dNp_dVx", "dTp_dVy", "dNp_dpitch"):
            fd = (8 * (a[of] - b[of]) - c[of] + e[of]) / (12 * h)
            close(d[of, wrt], fd, 1e-6 * np.max(np.abs(a[of])), 1e-5, (of, wrt))
