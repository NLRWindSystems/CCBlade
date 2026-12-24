"""Polars: files, corrections and unsteady parameters."""
import numpy as np
import pytest

from ccblade import Airfoil, Polar, PolarSet, read_polar
from ccblade.polar import blend, thicknessinterp_from_one_set, unsteady_coefficients, write_ccblade_jl
from cases import FILES

ALPHA = np.arange(-20.0, 31.0, 1.0)


def curve(Re=1e6, radians=False, camber=0.3):
    a = np.radians(ALPHA)
    cl = 2 * np.pi * np.sin(a) * np.cos(a) / (1 + np.exp((np.abs(ALPHA) - 14) / 2)) + camber
    return Polar(Re=Re, alpha=a if radians else ALPHA, cl=cl, cd=0.01 + 0.5 * np.sin(a) ** 2, cm=-0.1 + 0.05 * np.sin(a))


@pytest.fixture
def du40():
    return PolarSet.from_aerodyn(FILES / "DU40_A17.dat")[0]


def test_files(tmp_path):
    p = curve()
    rows = np.column_stack((p.alpha, p.cl, p.cd, p.cm))
    table = "\n".join("  ".join("%.10g" % x for x in row) for row in rows)
    files = {
        "header": "Alpha_[deg]  Cl  Cd  Cm\n" + table, "commas": "# AoA (deg), Cl_[-], Cd_[-], Cm_[-]\n" + table.replace("  ", ", "),
        "plain": table, "comments": "! made up\n! second line\n" + table,
        "aerodyn15": '! AirfoilInfo\n"DEFAULT" InterpOrd ! order\n1 NumTabs\n! data\n1.0 Re ! millions\n0 Ctrl\nFalse InclUAdata\n%d NumAlf\n! Alpha Cl Cd Cm\n! (deg)\n' % len(p.alpha) + table,
    }
    for name, text in files.items():
        path = tmp_path / (name + ".txt")
        path.write_text(text + "\n")
        q = Polar(path)
        for k in ("alpha", "cl", "cd", "cm"):
            np.testing.assert_allclose(getattr(q, k), getattr(p, k), rtol=1e-8, atol=1e-9, err_msg=name)
        assert np.isnan(q.Re) or q.Re == 1e6
    three = tmp_path / "three.txt"
    np.savetxt(three, rows[:, :3])
    assert np.all(Polar(three).cm == 0)
    for radians in (True, False):
        write_ccblade_jl(three, p, Mach=0.1, radians=radians)
        d = read_polar(three)
        assert d["Re"] == 1e6 and d["Mach"] == 0.1
        np.testing.assert_allclose(d["alpha"], np.radians(p.alpha) if radians else p.alpha, rtol=1e-14)
    bad = tmp_path / "bad.txt"
    bad.write_text("nothing\nto see\n")
    with pytest.raises(ValueError):
        read_polar(bad)


def test_aerodyn_round_trip(tmp_path, du40):
    s = PolarSet([curve(2e6), curve(1e6, camber=0.2)])
    s.write_aerodyn(tmp_path / "af.dat")
    t = PolarSet.from_aerodyn(tmp_path / "af.dat")
    assert [p.Re for p in t] == [1e6, 2e6]
    for a, b in zip(s.grid(), t.grid()):
        np.testing.assert_allclose(a, b, atol=1e-6)
    assert len(du40.alpha) > 100 and du40.Re == 1e6
    with pytest.raises(ValueError):
        PolarSet.from_aerodyn(__file__)


def test_polar_set():
    s = PolarSet([curve(1e6), curve(3e6, camber=0.5)])
    assert s.at(2e6).cl[20] == pytest.approx(0.4)
    assert s.at(1e5).Re == 1e6 and s.at(1e8).Re == 3e6
    b = s.blend(PolarSet([curve(2e6, camber=0.9)]), 0.5)
    assert [p.Re for p in b] == [1e6, 2e6, 3e6]
    assert b[1].cl[20] == pytest.approx(0.65)
    assert s.correction3D(0.3, 0.2, 7.0)[0].cl.shape == ALPHA.shape
    assert s.extrapolate(1.3)[1].alpha[0] == -180


def test_methods_do_not_change_the_polar():
    p = curve()
    before = [x.copy() for x in (p.alpha, p.cl, p.cd, p.cm)]
    p.extrapolate(1.3)
    p.unsteadyParams()
    p.correction3D(0.3, 0.2, 7.0)
    p.blend(curve(camber=0.1), 0.4)
    for a, b in zip(before, (p.alpha, p.cl, p.cd, p.cm)):
        np.testing.assert_array_equal(a, b)


def test_radians():
    a, b = curve(), curve(radians=True)
    for f in (lambda p: p.correction3D(0.3, 0.2, 7.0), lambda p: p.extrapolate(1.3)):
        x, y = f(a), f(b)
        for k in ("alpha", "cl", "cd", "cm"):
            np.testing.assert_allclose(getattr(x, k), getattr(y, k), atol=1e-8)
    assert np.degrees(b.alpha0()) == pytest.approx(a.alpha0())
    assert b.unsteadyParams()[3] == pytest.approx(a.unsteadyParams()[3], rel=1e-6)  # both 1/rad


def test_moment_at_the_ends():
    """The moment has no gap where the data end at a multiple of ten degrees."""
    p = curve()
    q = p.extrapolate(1.3)
    np.testing.assert_allclose(q.cm_interp(ALPHA), p.cm, atol=1e-12)
    assert abs(q.cm_interp(-21.0) - p.cm[0]) < 0.06


def test_correction_arguments():
    p = curve()
    with pytest.raises(Exception, match="all or none"):
        p.correction3D(0.3, 0.2, 7.0, alpha_max_corr=30)
    free = p.correction3D(0.3, 0.3, 7.0, max_cl_corr=None)
    assert np.max(free.cl - p.cl) > 0.25 >= np.max(p.correction3D(0.3, 0.3, 7.0).cl - p.cl) - 1e-12
    assert np.max(np.abs(p.correction3D(0.3, 0.2, 7.0, drag_method="Eggers").cd - p.cd)) > 1e-3


def test_unsteady(du40):
    a0, a1, a2, slope, cn1, cn2, cd0, cm0 = du40.unsteadyParams()
    assert -4 < a0 < 0 and 5 < a1 < 25 and a2 < a0 and np.radians(5) < slope < 9
    u = unsteady_coefficients(du40.alpha, du40.cl, du40.cd, du40.cm)
    assert u["alpha0"] == pytest.approx(a0, abs=0.1) and u["Cd0"] == pytest.approx(cd0, abs=1e-3)
    assert Polar(alpha=[-180, 0, 180], cl=[0, 0, 0], cd=[0.5] * 3, cm=[0] * 3).unsteadyParams() == (0.0,) * 8


def test_blend_functions():
    a, b = curve(camber=0.1), curve(camber=0.3)
    assert blend(a, b, 0.25).cl[20] == pytest.approx(0.15)
    c = thicknessinterp_from_one_set([0.2, 0.25, 0.3], [a, b], [0.2, 0.3])
    np.testing.assert_allclose([p.cl[20] for p in c], [0.1, 0.2, 0.3])


def test_same_results_as_wisdem(du40):
    Old = pytest.importorskip("wisdem.ccblade.Polar").Polar
    old = Old(Re=du40.Re, alpha=du40.alpha.copy(), cl=du40.cl.copy(), cd=du40.cd.copy(), cm=du40.cm.copy())
    for k in ({}, dict(drag_method="Eggers", blending_method="heaviside"), dict(lift_method="Snel")):
        x, y = du40.correction3D(0.3, 0.2, 7.0, **k), old.correction3D(0.3, 0.2, 7.0, **k)
        np.testing.assert_allclose(x.cl, y.cl, atol=1e-12)
        np.testing.assert_allclose(x.cd, y.cd, atol=1e-12)
    np.testing.assert_allclose(du40.unsteadyParams(), old.unsteadyParams(), atol=1e-10)
    np.testing.assert_allclose(du40.cl_fs, old.cl_fs, atol=1e-10)
    assert du40.alpha0() == old.alpha0() and du40.cl_max() == old.cl_max()


def test_airfoil_from_files(tmp_path):
    p = curve(2e6)
    write_ccblade_jl(tmp_path / "a.dat", p, radians=False)
    write_ccblade_jl(tmp_path / "b.dat", curve(4e6, camber=0.5), radians=False)
    a = Airfoil.from_file(tmp_path / "a.dat", tmp_path / "b.dat", fit="local")
    np.testing.assert_allclose(a.Re, [2e6, 4e6])
    np.testing.assert_allclose(a.evaluate(np.radians(ALPHA), 2e6)[0], p.cl, atol=1e-12)
    m = Airfoil.from_file([tmp_path / "a.dat"], [tmp_path / "b.dat"], Mach=[0.0, 0.5], fit="akima")
    assert m.evaluate(0.0, 2e6, 0.25)[0] == pytest.approx(0.4)
