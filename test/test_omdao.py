"""OpenMDAO components, with partial derivatives checked by complex step."""
import numpy as np
import pytest

om = pytest.importorskip("openmdao.api")
from openmdao.utils.assert_utils import assert_check_partials, assert_check_totals, assert_no_approx_partials  # noqa: E402

from ccblade import omdao  # noqa: E402
from cases import CHORD, CURVED, R, RHUB, RTIP, THETA, nrel5mw, polars  # noqa: E402

BLADE = dict(r=R, chord=CHORD, theta=THETA, Rhub=RHUB, Rtip=RTIP, precone=2.5, tilt=-5.0, yaw=3.0, hub_height=90.0, shear=0.2, **CURVED)
GRID = np.unique(np.concatenate((np.arange(-180, 181, 30.0), np.arange(-20, 30, 5.0))))


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # OpenMDAO writes output folders


def problem(comp, directional=None, **values):
    p = om.Problem(reports=None)
    p.model.add_subsystem("c", comp, promotes=["*"])
    p.setup(force_alloc_complex=True)
    if directional:
        comp.set_check_partial_options(directional, method="cs", directional=True)
    for k, v in values.items():
        p.set_val(k, v)
    p.run_model()
    return p


def check(p):
    """Exact to rounding.  This also finds partial derivatives that are not zero and not declared."""
    assert_no_approx_partials(p.model)
    assert_check_partials(p.check_partials(out_stream=None, method="cs"), atol=1e-8, rtol=1e-9)


def tables():
    polar = [p.common_alpha(GRID).grid() for p in polars()]
    return {"airfoil_" + k: np.stack([g[i] for g in polar]) for i, k in ((2, "cl"), (3, "cd"), (4, "cm"))}


def test_geometry():
    for on in (False, True):
        p = problem(omdao.Geometry(precurve_in_radius=on), Rtip=63.0, precone=5.0, precurve_tip=2.0)
        assert p.get_val("R")[0] == pytest.approx(63 * np.cos(np.radians(5)) + on * 2 * np.sin(np.radians(5)))
        check(p)


def test_loads():
    af = nrel5mw().airfoils
    p = problem(omdao.Loads(n_span=17, airfoils=af, outputs=("Np", "Tp", "alpha", "a")), **BLADE, U=10.0, Omega=11.6, pitch=1.0, azimuth=30.0)
    out = nrel5mw(yaw=3.0, **CURVED).loads(10.0, 11.6, 1.0, 30.0)
    for k in ("Np", "Tp", "alpha", "a"):
        np.testing.assert_allclose(p.get_val(k), out[k], rtol=1e-10)
    check(p)


def test_loads_wind_per_station():
    p = problem(omdao.Loads(n_span=17, airfoils=nrel5mw().airfoils, wind_per_station=True), **BLADE, U=10 + 0.1 * np.arange(17), Omega=11.6, pitch=1.0, azimuth=30.0)
    check(p)


@pytest.mark.parametrize("wide", [False, True])
def test_sensitivities(wide):
    U = np.array([7.0, 15.0])
    p = problem(omdao.Sensitivities(n_span=17, n_cases=2, airfoils=nrel5mw().airfoils, wind_per_station=wide), **BLADE,
                U=U[:, None] + 0.1 * np.arange(17) if wide else U, Omega=[8.5, 12.1], pitch=[0.0, 10.4], azimuth=[0.0, 70.0])
    check(p)


def test_performance():
    U, Omega, pitch = np.array([7.0, 10.0, 15.0]), np.array([8.5, 11.4, 12.1]), np.array([0.0, 0.0, 10.4])
    p = problem(omdao.Performance(n_span=17, n_cases=3, airfoils=nrel5mw().airfoils, rotor_options=dict(n_sector=4)), **BLADE,
                U=U, Omega=Omega, pitch=pitch)
    out = nrel5mw(yaw=3.0, n_sector=4, **CURVED).evaluate(U, Omega, pitch, coefficients=True)
    for k in ("P", "T", "CP", "CMb", "Mz"):
        np.testing.assert_allclose(p.get_val(k), out[k], rtol=1e-10)
    check(p)


@pytest.mark.parametrize("comp", ["loads", "performance"])
def test_airfoil_tables_as_inputs(comp):
    k = dict(n_span=17, airfoil_alpha=GRID, airfoil_derivatives=True)
    c = omdao.Loads(**k) if comp == "loads" else omdao.Performance(outputs=["P", "CT", "Mb"], **k)
    # One step along a random direction for each table instead of one for each of its values.  Performance does not depend
    # on cm, and OpenMDAO up to 3.46 cannot do this for inputs without declared derivatives.
    p = problem(c, directional=["airfoil_cl", "airfoil_cd"] + ["airfoil_cm"] * (comp == "loads"), **BLADE, **tables(), U=10.0, Omega=11.6)
    check(p)


def test_twist_design():
    p = problem(omdao.TwistDesign(n_span=17, airfoils=nrel5mw().airfoils, max_twist=20.0), **{k: v for k, v in BLADE.items() if k != "theta"},
                alpha=np.linspace(8, 4, 17), U=9.0, Omega=10.3, pitch=1.0)
    assert np.max(p.get_val("theta")) == pytest.approx(20.0)
    check(p)


def test_optimization():
    """Exact derivatives through a driver: pitch and rotor speed for the most power."""
    p = om.Problem(reports=None)
    p.model.add_subsystem("c", omdao.Performance(n_span=17, airfoils=nrel5mw().airfoils), promotes=["*"])
    p.driver = om.ScipyOptimizeDriver(optimizer="SLSQP", tol=1e-9, disp=False)
    p.model.add_design_var("Omega", lower=5, upper=15, ref=10)
    p.model.add_design_var("pitch", lower=-5, upper=5)
    p.model.add_objective("CP", ref=-1)
    p.setup(force_alloc_complex=True)
    for k, v in BLADE.items():
        p.set_val(k, v)
    p.set_val("U", 9.0)
    p.set_val("Omega", 8.0)
    p.run_model()
    assert_check_totals(p.check_totals(out_stream=None, method="cs"), atol=1e-12, rtol=1e-9)
    p.run_driver()
    rotor, best = nrel5mw(yaw=3.0, **CURVED), p.get_val("CP")[0]
    w, b = np.meshgrid(np.linspace(8, 13, 41), np.linspace(-3, 3, 25))
    assert best >= np.max(rotor.evaluate(np.full(w.size, 9.0), w.ravel(), b.ravel(), coefficients=True).CP) - 1e-7
