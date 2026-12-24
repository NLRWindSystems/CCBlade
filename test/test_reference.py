"""Results of other programs and published cases.

data/wisdem.json: WISDEM (develop, commit 552bb4a).  data/ccblade_jl.json: CCBlade.jl 1.0.0 and values of its test
suite (MIT license, Copyright (c) 2017 Andrew Ning), which come from:
- a wind turbine worked out by G. Ingram, "Wind Turbine Blade Analysis using the Blade Element Momentum Method"
- a propeller of http://www.aerodynamics4students.com
- a hovering rotor compared with M. Ramasamy et al., ERF 2010
- the AirfoilPrep workbook for rotational corrections
"""
import json
from pathlib import Path

import numpy as np
import pytest

from ccblade import Airfoil, Polar, Rotor
from ccblade.polar import viterna
from cases import CURVED, R, RHUB, RTIP, nrel5mw

DATA = Path(__file__).resolve().parent / "data"
WISDEM = json.loads((DATA / "wisdem.json").read_text())
JULIA = json.loads((DATA / "ccblade_jl.json").read_text())
PUBLISHED = {k: np.array(v) for k, v in JULIA["published"].items()}
CURVED10 = dict(yaw=10.0, **CURVED)
OPTIONS = dict(base={}, curved=CURVED10, ends=dict(r=np.concatenate(([RHUB], R[1:-1], [RTIP]))), no_loss=dict(tip_loss=False, hub_loss=False),
               no_swirl=dict(swirl=False), no_drag=dict(drag=False))


@pytest.mark.parametrize("name", OPTIONS)
def test_wisdem(name):
    ref, rotor = WISDEM["cases"][name], nrel5mw(**OPTIONS[name])
    # the last case has sections in the propeller brake state without swirl or drag.  There the loss factor of
    # WISDEM is not a number, and it returns another solution with next to no load; see test_propeller_brake
    n = 6 if name in ("no_swirl", "no_drag") else 7
    out = rotor.evaluate(WISDEM["U"], WISDEM["Omega"], WISDEM["pitch"], coefficients=True)
    for k, v in ref["totals"].items():
        np.testing.assert_allclose(out[k][:n], v[:n], rtol=1e-8, atol=1e-8 * np.max(np.abs(v)), err_msg=k)
    out = rotor.loads(10.0, 11.6, 1.0, 40.0)
    for k, v in ref["loads"].items():
        np.testing.assert_allclose(out[{"Cl": "cl", "Cd": "cd", "Cn": "cn", "Ct": "ct"}.get(k, k)], v, rtol=1e-7, atol=1e-8 * np.max(np.abs(v)) + 1e-12, err_msg=k)


def test_wisdem_derivatives():
    names = dict(dr="r", dchord="chord", dtheta="theta", dprecurve="precurve", dpresweep="presweep", dRhub="Rhub", dRtip="Rtip", dprecone="precone",
                 dtilt="tilt", dyaw="yaw", dhubHt="hub_height", dshear="shear", dprecurveTip="precurve_tip", dpresweepTip="presweep_tip",
                 dUinf="U", dOmega="Omega", dpitch="pitch")
    out = nrel5mw(**CURVED10).evaluate(WISDEM["U"], WISDEM["Omega"], WISDEM["pitch"], derivatives=True)
    for of, d in WISDEM["derivatives"].items():
        for w, v in d.items():
            if w == "dr":
                continue  # WISDEM leaves out that the slope of a curved blade depends on r
            new = out.d[of, names[w]]
            np.testing.assert_allclose(new, np.reshape(v, new.shape), rtol=1e-5, atol=1e-5 * np.max(np.abs(v)) + 1e-9, err_msg=of + " " + w)


@pytest.mark.parametrize("name, options", [
    ("turbine", {}), ("corrections", dict(prandtl_glauert=True, skin_friction=(5e6, 0.2))), ("propeller", dict(turbine=False, tilt=0.0, shear=0.0))])
def test_ccblade_jl(name, options):
    for ref in JULIA[name]:
        U, Omega, pitch, *rest = ref["case"]
        if U == 0:
            continue  # see test_hover_swirl
        yaw, azimuth = rest or (0.0, 0.0)
        out = nrel5mw(fit="akima", buhl_with_loss=False, sound=340.0, yaw=yaw, **options).loads(U, Omega, pitch, azimuth)
        for k in ("Np", "Tp", "a", "ap", "u", "v", "phi", "alpha", "W", "cl", "cd", "F"):
            v = np.array(ref[k]) * (180 / np.pi if k in ("phi", "alpha") else 1)
            # its Akima spline is rounded a little where slopes change abruptly
            np.testing.assert_allclose(out[k], v, rtol=0, atol=1e-4 * np.max(np.abs(v)), err_msg="{} {}".format(k, ref["case"]))


def test_hover_swirl():
    """CCBlade.jl leaves out swirl without wind.  The limit of low wind speed includes it, and so do we."""
    ref = next(c for c in JULIA["propeller"] if c["case"][0] == 0)
    k = dict(fit="akima", buhl_with_loss=False, sound=340.0, turbine=False, tilt=0.0, shear=0.0)
    U, Omega, pitch = ref["case"]
    hover, slow = nrel5mw(**k).loads(U, Omega, pitch), nrel5mw(**k).loads(1e-6, Omega, pitch)
    np.testing.assert_allclose(hover.Np, slow.Np, rtol=1e-4, atol=1e-6)
    lift = hover.status == 0  # not for the cylinders at the root
    assert lift.sum() == 14 and np.all(hover.status[~lift] == 4)
    same = nrel5mw(swirl=False, **k).loads(U, Omega, pitch)
    for name in ("Np", "Tp", "W", "u"):
        v = np.array(ref[name], dtype=float)[lift]
        np.testing.assert_allclose(same[name][lift], v, rtol=1e-6, err_msg=name)
        if name != "u":
            np.testing.assert_allclose(hover[name][lift], v, rtol=0.2)


def test_propeller_brake():
    """Thrust from the loads and from the change of momentum agree when the flow through the rotor is reversed."""
    rotor = nrel5mw(swirl=False, tilt=0.0, shear=0.0)
    out = rotor.loads(4.0, 12.1, -2.0)
    brake = out.phi < 0
    assert brake.sum() > 3
    CT = 3 * out.Np / (np.pi * out.r * 1.225 * out.Vx**2)
    np.testing.assert_allclose(CT[brake], (4 * out.a * (out.a - 1) * out.F)[brake], rtol=1e-9)


def test_ingram_turbine():
    r = [0.2, 1, 2, 3, 4, 5]
    theta = 90 - np.array([61.0, 74.31002131, 84.89805553, 89.07195504, 91.25038415, 92.58003871])
    chord = [0.7, 0.706025153, 0.436187551, 0.304517933, 0.232257636, 0.187279622]
    af = Airfoil.from_function(lambda a, Re, M: (0.084 * np.degrees(a), 0.0))
    out = Rotor(r, chord, theta, af, 0.01, 500.0, rho=1.0, mu=1.0, sound=1.0).loads(7.0, 8 * 7 / 5 * 30 / np.pi)
    np.testing.assert_allclose(out.a[1:], [0.2443, 0.2497, 0.2533, 0.2556, 0.25725], atol=1e-4)
    np.testing.assert_allclose(out.ap[1:], [0.0676, 0.0180, 0.0081, 0.0046, 0.0030], atol=1e-4)
    np.testing.assert_allclose(90 - out.phi[1:], [66.1354, 77.0298, 81.2283, 83.3961, 84.7113], atol=1e-3)


def propeller(alpha0=0.0, twist=0.0):
    r = np.linspace(0.08, 0.8, 11)
    def f(a, Re, M):
        cl = 6.2 * (a - alpha0)
        return cl, 0.008 - 0.003 * cl + 0.01 * cl * cl
    theta = np.degrees(np.arctan(1 / (2 * np.pi * r))) + twist
    return r, Rotor(r, np.full(11, 0.1), theta, Airfoil.from_function(f), 1e-6, 100.0, B=2, turbine=False)


def test_propeller():
    r, rotor = propeller()
    out = rotor.loads(np.arange(1.0, 61.0), 2100.0)
    dr = r[1] - r[0]  # sums instead of integrals, as in the reference
    T, Q = 2 * dr * out.Np.sum(axis=1), 2 * dr * (r * out.Tp).sum(axis=1)
    np.testing.assert_allclose(T, PUBLISHED["tsim"], atol=1e-2)
    np.testing.assert_allclose(Q, PUBLISHED["qsim"], atol=2e-3)
    r, rotor = propeller(np.radians(-3))
    out = rotor.loads(5.0, 2100.0)
    want = dict(Np=427.3902632382494, Tp=122.38414345762305, a=2.2845512476210943, ap=0.05024950801920044, u=11.422756238105471,
                v=3.2709314141649575, phi=np.degrees(0.2596455971546484), alpha=np.degrees(0.23369406105568025), W=63.96697566502531,
                cl=1.773534419416163, cd=0.03413364011028978, cn=1.7053239640124302, ct=0.48832327407767123, F=1.0)
    for k, v in want.items():
        assert out[k][3] == pytest.approx(v, rel=1e-8), k
    assert 2 * dr * out.Np.sum() == pytest.approx(1223.0506862888788, abs=1e-6)


def test_turbine_curves():
    rotor = nrel5mw(fit="akima", buhl_with_loss=False, tilt=5.0, n_sector=4)
    tsr = np.linspace(2, 15, 20)
    k = rotor.evaluate(np.full(20, 10.0), rotor.rotor_speed(10.0, tsr), coefficients=True)
    np.testing.assert_allclose(k.CP, PUBLISHED["cpvec_test"], atol=1e-3)
    np.testing.assert_allclose(k.CT, PUBLISHED["ctvec_test"], atol=1e-3)


def test_small_propeller():
    inch = 0.0254
    r = inch * np.array([0.7526, 0.7928, 0.8329, 0.8731, 0.9132, 0.9586, 1.0332, 1.1128, 1.1925, 1.2722, 1.3519, 1.4316, 1.5114, 1.5911, 1.6708,
                         1.7505, 1.8302, 1.9099, 1.9896, 2.0693, 2.1490, 2.2287, 2.3084, 2.3881, 2.4678, 2.5475, 2.6273, 2.7070, 2.7867, 2.8661, 2.9410])
    chord = inch * np.array([0.6270, 0.6255, 0.6231, 0.6199, 0.6165, 0.6125, 0.6054, 0.5973, 0.5887, 0.5794, 0.5695, 0.5590, 0.5479, 0.5362, 0.5240,
                             0.5111, 0.4977, 0.4836, 0.4689, 0.4537, 0.4379, 0.4214, 0.4044, 0.3867, 0.3685, 0.3497, 0.3303, 0.3103, 0.2897, 0.2618, 0.1920])
    theta = [40.2273, 38.7657, 37.3913, 36.0981, 34.8803, 33.5899, 31.6400, 29.7730, 28.0952, 26.5833, 25.2155, 23.9736, 22.8421, 21.8075, 20.8586,
             19.9855, 19.1800, 18.4347, 17.7434, 17.1005, 16.5013, 15.9417, 15.4179, 14.9266, 14.4650, 14.0306, 13.6210, 13.2343, 12.8685, 12.5233, 12.2138]
    af = nrel5mw(fit="akima").airfoils[-1]
    rotor = Rotor(r, chord, theta, af, inch / 2, inch * 3, B=2, turbine=False, buhl_with_loss=False)
    out = rotor.loads(10.0, 8000.0)
    np.testing.assert_allclose(out.Np, PUBLISHED["Nptest"], atol=1e-3)
    np.testing.assert_allclose(out.Tp, PUBLISHED["Tptest"], atol=1e-3)
    np.testing.assert_allclose(out.u / 10, PUBLISHED["unormtest"], atol=1e-3)
    np.testing.assert_allclose(out.v / 10, PUBLISHED["vnormtest"], atol=1e-3)
    J = np.linspace(0.1, 0.9, 20)
    k = rotor.evaluate(J * 6 * inch * 8000 / 60, np.full(20, 8000.0), coefficients=True)
    np.testing.assert_allclose(k.CT, PUBLISHED["CTtest"], atol=1e-3)
    np.testing.assert_allclose(k.CP, PUBLISHED["CPtest"], atol=1e-3)
    np.testing.assert_allclose(k.eff, PUBLISHED["etatest"], atol=1e-3)


def test_hover():
    p = Polar(DATA / "naca0012.txt")
    af = Airfoil(p.alpha, p.cl, p.cd + 0.014, fit="akima")
    Rtip = 0.656
    # values of CCBlade.jl, which has no swirl in hover
    r = np.linspace(0.2 * Rtip, 0.99 * Rtip, 30)
    rotor = Rotor(r, np.full(30, 0.06), np.zeros(30), af, 0.19 * Rtip, Rtip, turbine=False, swirl=False)
    k = rotor.evaluate(np.zeros(40), np.full(40, 800.0), np.degrees(np.linspace(1e-4, np.radians(20), 40)), coefficients="helicopter")
    np.testing.assert_allclose(k.CT, PUBLISHED["CTcomp"], atol=1e-5)
    np.testing.assert_allclose(k.CP, PUBLISHED["CQcomp"], atol=1e-5)
    assert 0.5 < np.max(k.FM) < 0.85


@pytest.mark.parametrize("turbine", [True, False])
def test_rotational_augmentation(turbine):
    """The correction inside the analysis is that of Du, Selig and Eggers for the solution."""
    rotor = nrel5mw(turbine=turbine, tilt=0.0, shear=0.0, rotational_augmentation=True)
    out = rotor.loads(13.0, 10.0, 0.0)
    for i in range(3, 17):
        af, a = rotor.airfoils[i], np.radians(out.alpha[i])
        cl, cd, _ = af.evaluate(a)
        c, tsr = rotor.chord[i] / R[i], out.Vy[i] / out.Vx[i] * RTIP / R[i]
        e = c ** (np.sqrt(1 + tsr**2) / tsr * RTIP / R[i])
        top = np.arctan(1 / 0.12) - np.radians(5)
        fade = 1.0 if abs(a) < np.radians(30) else max(0.0, (top - abs(a)) / (top - np.radians(30))) ** 2
        dcl = fade * (1.6 * c / 0.1267 * (1 - e) / (1 + e) - 1) / af.lift_slope * (af.lift_slope * (a - af.alpha0) - cl)
        assert out.cl[i] == pytest.approx(cl + dcl, abs=1e-10)
        assert out.cd[i] == pytest.approx(cd + dcl * (np.sin(a) - 0.12 * np.cos(a)) / (np.cos(a) + 0.12 * np.sin(a)), abs=1e-10)


def test_viterna():
    a = np.radians(np.arange(-10.0, 17.0, 2.0))
    for x, k in zip(viterna(a, 2 * np.pi * a * 0.9 + 0.1, 0.01 + 0.02 * a, 0.08), ("alpha", "cl", "cd")):
        np.testing.assert_allclose(x, JULIA["viterna"][k], atol=1e-10)


def test_du_selig():
    """Lift with rotation of the paper of Du and Selig, values of the AirfoilPrep workbook."""
    alpha = np.array([0.0, 2.5155348977710403, 5.008413994160788, 7.49992519310865, 10.032131340952713, 12.497054033373846, 14.982409693833208,
                      17.44339968110891, 19.969450290464472, 22.590227797670874, 25.098125268058034])
    cl = np.array([0.0, 0.2519530298215895, 0.499873042018675, 0.6993694847728795, 0.7394671184527943, 0.7977304301609993, 0.7793208104222391,
                   0.6983663599821608, 0.5205579311691111, 0.49608168627557214, 0.47565213798095574])
    tsr = 158 * np.pi / 30 * 5.35 / 2 / 8.8
    for rR, cr, want in ((0.3, 0.37, [0.0002, 0.2516, 0.5000, 0.7285, 0.8937, 1.0624, 1.2008, 1.3120, 1.3871, 1.5309, 1.6698]),
                         (0.55, 0.16, [0.0000, 0.2519, 0.4999, 0.7071, 0.7802, 0.8677, 0.8908, 0.8606, 0.7497, 0.7697, 0.7914])):
        new = Polar(alpha=alpha, cl=cl, cd=0 * cl, radians=False).correction3D(
            rR, cr, tsr, blending_method="quadratic", max_cl_corr=None, alpha_max_corr=30, alpha_linear_min=-1, alpha_linear_max=6)
        np.testing.assert_allclose(new.cl, want, atol=1e-4)


def test_nrel_5mw_report():
    """Steady results of FAST in NREL/TP-500-38060, which include elastic blades."""
    U = np.arange(3.0, 26.0)
    Omega = np.array([6.972, 7.183, 7.506, 7.942, 8.469, 9.156, 10.296, 11.431, 11.89] + [12.1] * 14)
    pitch = np.array([0.0] * 9 + [3.823, 6.602, 8.668, 10.45, 12.055, 13.536, 14.92, 16.226, 17.473, 18.699, 19.941, 21.177, 22.347, 23.469])
    P = np.array([42.9, 188.2, 427.9, 781.3, 1257.6, 1876.2, 2668.0, 3653.0, 4833.2] + [5296.6] * 14) * 1e3
    T = np.array([171.7, 215.9, 268.9, 330.3, 398.6, 478.0, 579.2, 691.5, 790.6, 690.0, 608.4, 557.9, 520.5, 491.2, 467.7, 448.4, 432.3, 418.8,
                  406.7, 395.3, 385.1, 376.7, 369.3]) * 1e3 - 110e3 * 9.81 * np.sin(np.radians(5))  # without the weight of the rotor
    out = nrel5mw().evaluate(U, Omega, pitch)
    below = U < 15
    np.testing.assert_allclose(out.P[below], P[below], atol=0.2e6)
    np.testing.assert_allclose(out["T"][below], T[below], atol=0.12e6)
