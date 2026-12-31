"""Behaviour of rotors and airfoils: limits, symmetries, special cases and arguments."""
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from ccblade import Airfoil, Rotor
from cases import CHORD, CURVED, R, RTIP, THETA, nrel5mw

AXIAL = dict(tilt=0.0, shear=0.0)


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


# ---- parked, reversed and without wind -----------------------------------------
@pytest.mark.parametrize("pitch", [0.0, 30.0, 90.0])
def test_parked(pitch):
    """The loads of a rotor that stands still are those of plates in the wind."""
    rotor = nrel5mw(precone=0.0, **AXIAL)
    out = rotor.loads(40.0, 0.0, pitch)
    alpha = np.radians(90 - THETA - pitch)
    cl, cd, _ = np.array([a.evaluate(x) for a, x in zip(rotor.airfoils, alpha)]).T
    q = 0.5 * 1.225 * 40**2 * CHORD
    np.testing.assert_allclose(out.Np, cd * q, rtol=1e-9)
    np.testing.assert_allclose(out.Tp, cl * q, rtol=1e-9, atol=1e-9)
    assert rotor.evaluate(40.0, 0.0, pitch).P == 0


def test_parked_with_a_little_yaw():
    """Earlier versions lost all loads of a parked rotor without yaw, tilt or shear."""
    a, b = (nrel5mw(yaw=y, **AXIAL).evaluate(40.0, 0.0) for y in (0.0, 1e-6))
    assert a["T"] > 8e5
    for k in ("T", "Q", "Mb"):
        assert a[k] == pytest.approx(b[k], rel=1e-6)


def test_slow_rotation():
    a, b = (nrel5mw(induction=True, **AXIAL).evaluate(40.0, w) for w in (0.0, 1e-7))
    for k in ("T", "Q", "Mb"):
        assert a[k] == pytest.approx(b[k], rel=1e-5)


def test_no_flow():
    out = nrel5mw().evaluate(0.0, 0.0, coefficients=None)
    assert out["T"] == out.Q == out.P == out.Mb == 0
    assert np.all(nrel5mw().loads(0.0, 0.0).status == 2)


@pytest.mark.parametrize("turbine", [True, False])
def test_mirror(turbine):
    """A rotor of symmetric sections seen from the other side: reversed wind and pitch reverse thrust."""
    af = Airfoil.simple(5.5, 0.0, 1.2, -1.2, 0.01, 0.02)
    k = dict(airfoils=[af] * 17, Rhub=1.5, Rtip=RTIP, turbine=turbine)
    a = Rotor(R, CHORD, THETA, **k).loads(9.0, 11.0, 2.0)
    b = Rotor(R, CHORD, -THETA, **k).loads(-9.0, 11.0, -2.0)
    np.testing.assert_allclose(a.Np, -b.Np, rtol=1e-8)
    np.testing.assert_allclose(a.Tp, b.Tp, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(a.a, b.a, rtol=1e-8)


def test_reversed_wind_is_different():
    a, b, c = (nrel5mw(**AXIAL).evaluate(*x) for x in ((10.0, 11.6), (-10.0, 11.6), (10.0, -11.6)))
    assert a["T"] > 0 > b["T"] and c["T"] != pytest.approx(a["T"], rel=0.05)


def test_no_wind():
    """Without wind a turbine blade fans air: torque against the rotation, and no jump at zero wind speed."""
    f = lambda U, **k: nrel5mw(**AXIAL, **k).loads(U, 11.6)
    assert nrel5mw(**AXIAL).evaluate(0.0, 11.6).Q < 0
    for U in (1e-7, -1e-7):
        for k in ("Np", "Tp", "W"):
            np.testing.assert_allclose(f(U)[k][3:], f(0.0)[k][3:], rtol=1e-4)
            np.testing.assert_allclose(f(U, swirl=False)[k], f(0.0, swirl=False)[k], rtol=1e-4, atol=1e-5)
    # Cylinders only drag the air along, for which the momentum equations have no solution: air at rest is used
    root = f(0.0)
    assert np.all(root.status[:3] == 4)
    np.testing.assert_allclose(root.W[:3], root.Vy[:3], rtol=1e-9)


def test_same_section_as_turbine_and_propeller():
    """The turbine is the propeller with thrust and torque the other way round."""
    a = nrel5mw(**AXIAL).loads(8.0, 11.0, 1.0)
    af = nrel5mw().airfoils
    mirrored = [Airfoil(-x.alpha[::-1], -x.cl[::-1], x.cd[::-1], -x.cm[::-1], radians=True) for x in af]
    b = nrel5mw(airfoils=mirrored, turbine=False, **AXIAL).loads(8.0, 11.0, 1.0)
    np.testing.assert_allclose(b.Np, -a.Np, rtol=2e-3, atol=2)  # smoothing is not quite symmetric
    np.testing.assert_allclose(b.a, -a.a, rtol=2e-3, atol=2e-3)


# ---- momentum and energy ---------------------------------------------------------
@pytest.mark.parametrize("U, Omega, pitch", [(8.0, 9.2, 0.0), (15.0, 12.1, 10.45), (10.0, 5.0, 0.0)])
def test_momentum(U, Omega, pitch):
    """Loads equal the change of momentum of the flow through each annulus."""
    out = nrel5mw(precone=0.0, **AXIAL).loads(U, Omega, pitch)
    ok = (out.a < 0.4) & (out.a > -1)
    a, ap, F = out.a[ok], out.ap[ok], out.F[ok]
    ring = 2 * np.pi * out.r[ok] * 1.225
    np.testing.assert_allclose(3 * out.Np[ok], ring * U * (1 - a) * 2 * a * U * F, rtol=1e-8)
    np.testing.assert_allclose(3 * out.Tp[ok], ring * U * (1 - a) * 2 * ap * out.Vy[ok] * F, rtol=1e-8)


def test_betz():
    k = nrel5mw(**AXIAL)
    tsr = np.linspace(4, 14, 60)
    out = k.evaluate(np.full(60, 8.0), k.rotor_speed(8.0, tsr), coefficients=True)
    assert 0.45 < out.CP.max() < 16 / 27
    assert np.all(np.diff(out.CT) > 0)


def test_solutions_are_unique_and_smooth():
    """No jumps of the loads over the whole range of operation."""
    rotor = nrel5mw(**AXIAL)
    for U, Omega, pitch in ((np.linspace(3, 25, 2000), 12.1, 5.0), (8.0, np.linspace(5, 16, 2000), 0.0), (12.0, 12.1, np.linspace(-5, 30, 2000))):
        T = rotor.evaluate(*np.broadcast_arrays(U, Omega, pitch))["T"]
        assert np.max(np.abs(np.diff(T, 2))) < 2e-3 * np.ptp(T)


@pytest.mark.parametrize("options", [{}, dict(swirl=False), dict(drag=False), dict(rotational_augmentation=True), dict(tip_loss=False, hub_loss=False)])
@pytest.mark.parametrize("turbine", [True, False])
def test_always_a_solution(turbine, options):
    U, Omega, pitch = (x.ravel() for x in np.meshgrid([-20.0, -5.0, 0.0, 0.1, 2.0, 8.0, 25.0, 60.0], [-12.0, -1.0, 0.01, 1.0, 5.0, 12.1, 20.0],
                                                      np.arange(-180.0, 181.0, 15.0)))
    out = nrel5mw(yaw=15.0, turbine=turbine, **options).loads(U, Omega, pitch, 60.0)
    assert not np.any(out.status == 3)
    assert np.all(np.isfinite(out.Np))
    # the velocity from the momentum equations and that from the induction factors agree at a solution
    ok, side = (out.status == 0) & (np.abs(out.Vx) > 1e-6), 1 if turbine else -1
    W = np.hypot(out.Vx * (1 - side * out.a), out.Vy * (1 + side * out.ap))
    np.testing.assert_allclose(W[ok], out.W[ok], rtol=1e-7, atol=1e-6)


# ---- average over the revolution --------------------------------------------------
def test_symmetric_rotor():
    out = nrel5mw(**AXIAL).evaluate(10.0, 11.6)
    assert out.Y == out.Z == out.My == out.Mz == 0
    more = nrel5mw(yaw=1e-9, **AXIAL).evaluate(10.0, 11.6)
    assert out["T"] == pytest.approx(more["T"], rel=1e-9) and abs(more.My) < 1e-3


def test_more_sectors():
    f = [nrel5mw(n_sector=n, yaw=10.0, **CURVED).evaluate(10.0, 11.6).P for n in (8, 16, 64)]
    assert f[0] == pytest.approx(f[2], rel=2e-3) and f[1] == pytest.approx(f[2], rel=2e-4)


def test_yaw_side():
    a, b = (nrel5mw(yaw=y, **AXIAL).evaluate(10.0, 11.6) for y in (20.0, -20.0))
    assert a.P == pytest.approx(b.P, rel=1e-9) and a.Mz == pytest.approx(-b.Mz, rel=1e-6)


def test_end_stations():
    """Stations at hub and tip carry no load; moving them inwards changes little but the integral is better."""
    r = np.concatenate(([1.5], R, [63.0]))
    k = dict(r=r, chord=np.interp(r, R, CHORD), theta=np.interp(r, R, THETA), airfoils=[nrel5mw().airfoils[i] for i in (0, *range(17), 16)])
    a, b = nrel5mw(end_offset=0.0, **k), nrel5mw(**k)
    out = a.loads(10.0, 11.6)
    assert out.Np[0] == out.Np[-1] == 0 and out.status[0] == out.status[-1] == 1
    assert b.loads(10.0, 11.6).Np[-1] > 0
    assert a.evaluate(10.0, 11.6).P == pytest.approx(b.evaluate(10.0, 11.6).P, rel=0.01)


# ---- twist design -------------------------------------------------------------------
def test_twist_design_gives_the_angle():
    rotor = nrel5mw(precone=0.0, **AXIAL)
    alpha = np.linspace(8, 4, 17)
    rotor.theta = rotor.design_twist(9.0, 10.3, 1.0, alpha=alpha).theta
    np.testing.assert_allclose(rotor.loads(9.0, 10.3, 1.0).alpha, alpha, atol=1e-8)


def test_twist_targets():
    rotor = nrel5mw(precone=0.0, **AXIAL)
    Omega = rotor.rotor_speed(9.0, 7.5)
    new = rotor.design_twist(9.0, Omega, max_twist=20.0)
    assert new.theta.max() == 20 and np.all(new.theta[:3] == 20)
    np.testing.assert_allclose(new.alpha, rotor.design_alpha(9.0, Omega))
    assert np.all(rotor.theta == THETA)
    rotor.theta = new.theta
    np.testing.assert_allclose(rotor.loads(9.0, Omega).alpha[4:], new.alpha[4:], atol=1e-6)
    stall = rotor.design_alpha(9.0, Omega, "max_lift")
    np.testing.assert_allclose(rotor.design_alpha(9.0, Omega, "max_lift", margin=3.0)[3:], stall[3:] - 3)
    assert np.all(rotor.design_alpha(9.0, Omega, "separation", margin=1.0)[3:] < stall[3:])
    with pytest.raises(ValueError):
        rotor.design_alpha(9.0, Omega, "best")


# ---- arguments ------------------------------------------------------------------------
def test_shapes():
    rotor = nrel5mw()
    one, many = rotor.evaluate(9.0, 11.0), rotor.evaluate([9.0, 10.0], 11.0, 1.0)
    assert np.ndim(one.P) == 0 and many.P.shape == (2,)
    assert rotor.loads(9.0, 11.0).Np.shape == (17,) and rotor.loads([9.0], 11.0).Np.shape == (1, 17)
    assert rotor.loads(9.0, 11.0, 0.0, [0.0, 90.0]).Np.shape == (2, 17)
    assert rotor.loads(np.full((3, 17), 9.0), 11.0).Np.shape == (3, 17)
    with pytest.raises(ValueError):
        rotor.evaluate([9.0, 10.0], [1.0, 2.0, 3.0])
    with pytest.raises(AttributeError):
        one.nothing


def test_seventeen_cases():
    """As many cases as stations are still cases if another input has the same length, or U has two dimensions."""
    rotor, U = nrel5mw(), np.linspace(5, 12, 17)
    a = rotor.evaluate(U, np.full(17, 11.0))
    b = rotor.evaluate(np.repeat(U[:, None], 17, axis=1), 11.0)
    np.testing.assert_allclose(a.P, b.P, rtol=1e-12)


def test_wrong_input():
    k = dict(r=R, chord=CHORD, theta=THETA, airfoils=nrel5mw().airfoils, Rhub=1.5, Rtip=63.0)
    for bad in (dict(chord=CHORD[:-1]), dict(airfoils=k["airfoils"][:3]), dict(r=R[::-1]), dict(Rtip=50.0), dict(Rhub=5.0), dict(re_iterations=0)):
        with pytest.raises(ValueError):
            Rotor(**{**k, **bad})
    with pytest.raises(ValueError):
        nrel5mw().evaluate(9.0, 11.0, coefficients="sail")
    with pytest.raises(ValueError):
        nrel5mw().evaluate(9.0, 11.0, table_derivatives=True)  # smoothing has no derivatives
    with pytest.raises(ValueError):
        nrel5mw(hub_height=50.0).loads(9.0, 11.0, 0.0, 180.0)  # blade below the ground


def test_loads_from_velocity():
    rotor = nrel5mw(yaw=5.0)
    a = rotor.loads([8.0, 11.0], [9.0, 12.0], [0.0, 2.0], 45.0)
    b = rotor.loads_from_velocity(a.Vx, a.Vy, [0.0, 2.0])
    for k in ("Np", "Tp", "alpha", "a"):
        np.testing.assert_allclose(a[k], b[k], rtol=1e-12)


def test_default_tips():
    rotor = nrel5mw(precurve=0.05 * R)
    assert rotor.precurve_tip == pytest.approx(0.05 * RTIP) and rotor.presweep_tip == 0


# ---- airfoils ----------------------------------------------------------------------------
def test_airfoil_fits():
    base = nrel5mw().airfoils[-1]
    for fit, tol in (("local", 1e-12), ("akima", 1e-12), ("smooth", 0.06)):
        a = Airfoil(base.alpha, base.cl, base.cd, base.cm, fit=fit, radians=True)
        assert np.max(np.abs(a.evaluate(base.alpha)[0] - base.cl[:, 0, 0])) < tol
        x = np.linspace(-3.1, 3.1, 301)
        v, d = a.evaluate(x, derivatives=True)
        h = 1e-6
        np.testing.assert_allclose(d[:, 0], (a.evaluate(x + h) - a.evaluate(x - h)) / 2 / h, atol=1e-4)
        assert a.evaluate(np.pi + 0.1)[0] == pytest.approx(a.evaluate(-np.pi + 0.1)[0])
    with pytest.raises(ValueError):
        Airfoil(base.alpha, base.cl, base.cd, fit="best")
    with pytest.raises(ValueError):
        Airfoil([0, 1, 1], [0, 0, 0], [0, 0, 0])
    with pytest.raises(ValueError):
        Airfoil([0, 1, 2], [0, np.nan, 0], [0, 0, 0])


def test_airfoil_properties():
    a = Airfoil.simple(5.7, np.radians(-3), 1.4, -1.0, 0.008, 0.01)
    assert a.lift_slope == pytest.approx(5.7, rel=1e-6) and a.alpha0 == pytest.approx(np.radians(-3), rel=1e-6)
    eff, alpha, cl, cd = a.max_efficiency()
    assert cl == pytest.approx(np.sqrt(0.8), abs=0.03) and eff == pytest.approx(cl / cd)
    alpha = np.arange(-180.0, 181.0)
    b = Airfoil(alpha, np.where(np.abs(alpha) < 24, np.sin(np.radians(7.5 * alpha)), 0.0), 0 * alpha + 0.01)
    assert np.degrees(b.away_from_stall(2.0)[1]) == pytest.approx(10.0, abs=0.5)
    c = Airfoil.constant(0.0, 0.5)
    assert c.max_efficiency()[1] == 0 and np.all(c.evaluate([0.0, 2.0]) == [[0, 0], [0.5, 0.5], [0, 0]])


def test_pickle():
    a = nrel5mw(yaw=3.0)
    b, out = pickle.loads(pickle.dumps((a, a.evaluate(9.0, 11.0, derivatives=True))))
    new = b.evaluate(9.0, 11.0, derivatives=True)
    assert new.P == out.P and new.d["P", "yaw"] == out.d["P", "yaw"]


def test_threads():
    """One rotor can be used by several threads for different kinds of analysis."""
    rotor = nrel5mw()
    want = rotor.evaluate(9.0, 11.0).P, rotor.evaluate(40.0, 0.0)["T"], rotor.design_twist(9.0, 11.0, alpha=np.full(17, 5.0)).theta
    def work(i):
        if i % 3 == 0:
            return rotor.evaluate(9.0, 11.0).P == want[0]
        if i % 3 == 1:
            return rotor.evaluate(40.0, 0.0)["T"] == want[1]
        return np.array_equal(rotor.design_twist(9.0, 11.0, alpha=np.full(17, 5.0)).theta, want[2])
    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(work, range(300)))


def test_skewed_wake():
    """The change of the axial induction, and loads that follow from the velocity with it."""
    options = dict(precone=0.0, precurve=None, precurve_tip=0.0, shear=0.0, yaw=10.0, tilt=-5.0)
    plain, skewed = nrel5mw(**options), nrel5mw(**options, skewed_wake=True)
    az = np.arange(0, 360.0, 30.0)
    a, b = (r.loads(np.full(12, 9.0), 10.0, 0.0, az) for r in (plain, skewed))
    chi0 = np.arccos(np.cos(np.radians(10)) * np.cos(np.radians(-5)))
    along = np.cos(np.radians(10)) * np.sin(np.radians(-5)) * np.cos(np.radians(az)) + np.sin(np.radians(10)) * np.sin(np.radians(az))
    change = 15 * np.pi / 32 * np.tan(0.5 * (1 + 0.6 * a.a) * chi0) * along[:, None] / np.sin(chi0) * a.r / plain.Rtip
    np.testing.assert_allclose(b.a, a.a * (1 + change), rtol=1e-9)
    np.testing.assert_allclose(b.ap, a.ap, rtol=1e-9)
    np.testing.assert_allclose(np.tan(np.radians(b.phi)), b.Vx * (1 - b.a) / (b.Vy * (1 + b.ap)), rtol=1e-9)
    np.testing.assert_allclose(b.Np, 0.5 * 1.225 * b.W**2 * plain.chord * b.cn, rtol=1e-3)
    # the average thrust hardly changes, and without skew nothing does
    T = [r.evaluate(9.0, 10.0).T for r in (plain, skewed)]
    assert 0 < abs(T[1] / T[0] - 1) < 2e-3
    options.update(yaw=0.0, tilt=0.0)
    np.testing.assert_allclose(nrel5mw(**options, skewed_wake=True).loads(9.0, 10.0).Np, nrel5mw(**options).loads(9.0, 10.0).Np, rtol=1e-12)
    with pytest.raises(ValueError):
        nrel5mw(turbine=False, skewed_wake=True)
