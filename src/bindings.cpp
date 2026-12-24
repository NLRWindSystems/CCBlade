#include "bem.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;
using namespace ccb;

using In = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using OutArray = nb::ndarray<nb::numpy, double>;

static OutArray give(std::vector<double>&& v, std::initializer_list<size_t> shape) {
  auto* p = new std::vector<double>(std::move(v));
  nb::capsule owner(p, [](void* q) noexcept { delete static_cast<std::vector<double>*>(q); });
  return OutArray(p->data(), shape, owner);
}
static std::vector<double> copy(const In& a) { return std::vector<double>(a.data(), a.data() + a.size()); }
static void need(bool ok, const char* what) { if (!ok) throw std::invalid_argument(what); }

// Loads at n sections for m cases.  Returns results (m, n, outputs), status (m, n) and, if
// wanted, derivatives (m, n, outputs, inputs).
static nb::tuple sections(const Options& o, const std::vector<const AirfoilData*>& af, In r, In chord, In twist, double Rhub,
                          double Rtip, In Vx, In Vy, In pitch, double rho, double mu, double sound, bool derivatives) {
  const size_t n = r.size(), m = pitch.size();
  need(af.size() == n && chord.size() == n && twist.size() == n, "one airfoil, chord and twist per section are needed");
  need(Vx.size() == m * n && Vy.size() == m * n, "Vx and Vy must have shape (cases, sections)");
  Options free = o; free.induction = false;
  std::vector<double> out(m * n * kOutputs), st(m * n), J(derivatives ? m * n * kOutputs * kInputs : 0);
  const double *pr = r.data(), *pc = chord.data(), *pt = twist.data(), *px = Vx.data(), *py = Vy.data(), *pp = pitch.data();
  {
    nb::gil_scoped_release release;
    for (size_t c = 0; c < m; ++c) for (size_t i = 0; i < n; ++i) {
      const size_t at = c * n + i;
      const double x[kInputs] = {pr[i], pc[i], pt[i], Rhub, Rtip, px[at], py[at], pp[c], rho, mu, sound, 0, 0, 0, af[i]->lift_slope, af[i]->alpha0};
      double phi; const Status s = solve_phi(x, *af[i], o, phi);
      st[at] = s;
      double* q = &out[at * kOutputs];
      q[oTwist] = o.inverse ? NAN : pt[i];
      if (s != kSolved && s != kUndisturbed) continue;
      const Options& use = s == kSolved ? o : free;
      if (!derivatives) { section<double>(phi, x, *af[i], use, q); continue; }
      using D = Dual<kInputs + 1>;  // the last lane is phi
      D dx[kInputs], dq[kOutputs], dp(phi); dp.d[kInputs] = 1;
      for (int k = 0; k < kInputs; ++k) { dx[k] = D(x[k]); dx[k].d[k] = 1; }
      const D R = section<D>(dp, dx, *af[i], use, dq);
      double* jj = &J[at * kOutputs * kInputs];
      for (int k = 0; k < kOutputs; ++k) {
        q[k] = dq[k].v;
        const double g = dq[k].d[kInputs] / R.d[kInputs];
        for (int l = 0; l < kInputs; ++l) jj[k * kInputs + l] = dq[k].d[l] - g * R.d[l];
      }
    }
  }
  nb::object dj = derivatives ? nb::cast(give(std::move(J), {m, n, size_t(kOutputs), size_t(kInputs)})) : nb::none();
  return nb::make_tuple(give(std::move(out), {m, n, size_t(kOutputs)}), give(std::move(st), {m, n}), dj);
}

// Residual over phi for one section, for plots and tests.
static OutArray residual(const Options& o, const AirfoilData& af, In x, In phi) {
  need(x.size() == size_t(kInputs), "wrong number of section inputs");
  std::vector<double> v(phi.size());
  for (size_t i = 0; i < v.size(); ++i) v[i] = section<double>(phi.data()[i], x.data(), af, o, nullptr);
  const size_t n = v.size();
  return give(std::move(v), {n});
}

// Velocities (m, n, 2); derivatives (m, n, 2, 15) with respect to r and precurve of the inner,
// own and outer station, presweep, precone, tilt, yaw, hub height, shear, azimuth, U, Omega.
static nb::tuple velocities(In r, In precurve, In presweep, double precone, double tilt, double yaw, double hub, double shear,
                            In azimuth, In U, In Omega, bool derivatives) {
  const size_t n = r.size(), m = azimuth.size();
  need(precurve.size() == n && presweep.size() == n && U.size() == m * n && Omega.size() == m, "array sizes do not match");
  constexpr int L = 15; using D = Dual<L>;
  std::vector<double> V(m * n * 2), J(derivatives ? m * n * 2 * L : 0);
  for (size_t c = 0; c < m; ++c) for (size_t i = 0; i < n; ++i) {
    double v[L];
    for (int k = 0; k < 3; ++k) {
      const size_t j = k == 0 ? (i ? i - 1 : i) : k == 1 ? i : (i + 1 < n ? i + 1 : i);
      v[k] = r.data()[j]; v[3 + k] = precurve.data()[j];
    }
    const double rest[9] = {presweep.data()[i], precone, tilt, yaw, hub, shear, azimuth.data()[c], U.data()[c * n + i], Omega.data()[c]};
    for (int k = 0; k < 9; ++k) v[6 + k] = rest[k];
    const int there = (i ? 1 : 0) | (i + 1 < n ? 2 : 0);
    double* q = &V[(c * n + i) * 2];
    if (!derivatives) { inflow<double>(v, v + 3, there, v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], q[0], q[1]); continue; }
    D d[L], a, b; for (int k = 0; k < L; ++k) { d[k] = D(v[k]); d[k].d[k] = 1; }
    inflow<D>(d, d + 3, there, d[6], d[7], d[8], d[9], d[10], d[11], d[12], d[13], d[14], a, b);
    q[0] = a.v; q[1] = b.v;
    double* jj = &J[(c * n + i) * 2 * L];
    for (int k = 0; k < L; ++k) { jj[k] = a.d[k]; jj[L + k] = b.d[k]; }
  }
  nb::object dj = derivatives ? nb::cast(give(std::move(J), {m, n, size_t(2), size_t(L)})) : nb::none();
  return nb::make_tuple(give(std::move(V), {m, n, size_t(2)}), dj);
}

// Blade totals (m, 5); derivatives (m, 5, 5 n + 5) with respect to Np, Tp, r, precurve,
// presweep, precone, Rhub, Rtip, precurve_tip, presweep_tip.
static nb::tuple totals(In Np, In Tp, In r, In precurve, In presweep, double precone, double Rhub, double Rtip, double pcT, double psT,
                        bool derivatives) {
  const size_t n = r.size(), m = n ? Np.size() / n : 0, k = 5 * n + 5;
  need(Tp.size() == Np.size() && Np.size() == m * n && precurve.size() == n && presweep.size() == n, "array sizes do not match");
  std::vector<double> out(m * 5), J(derivatives ? m * 5 * k : 0), v(k);
  const double* src[5] = {nullptr, nullptr, r.data(), precurve.data(), presweep.data()};
  const double rest[5] = {precone, Rhub, Rtip, pcT, psT};
  constexpr int L = 16; using D = Dual<L>;
  std::vector<D> d(k);
  for (size_t c = 0; c < m; ++c) {
    src[0] = Np.data() + c * n; src[1] = Tp.data() + c * n;
    for (int a = 0; a < 5; ++a) for (size_t i = 0; i < n; ++i) v[a * n + i] = src[a][i];
    for (int a = 0; a < 5; ++a) v[5 * n + a] = rest[a];
    integrate<double>(int(n), &v[0], &v[n], &v[2 * n], &v[3 * n], &v[4 * n], v[5 * n], v[5 * n + 1], v[5 * n + 2], v[5 * n + 3], v[5 * n + 4], &out[c * 5]);
    if (derivatives) for (size_t at = 0; at < k; at += L) {
      for (size_t i = 0; i < k; ++i) { d[i] = D(v[i]); if (i >= at && i < at + L) d[i].d[i - at] = 1; }
      D q[5];
      integrate<D>(int(n), &d[0], &d[n], &d[2 * n], &d[3 * n], &d[4 * n], d[5 * n], d[5 * n + 1], d[5 * n + 2], d[5 * n + 3], d[5 * n + 4], q);
      for (int a = 0; a < 5; ++a) for (size_t i = at; i < std::min(k, at + L); ++i) J[(c * 5 + a) * k + i] = q[a].d[i - at];
    }
  }
  nb::object dj = derivatives ? nb::cast(give(std::move(J), {m, size_t(5), k})) : nb::none();
  return nb::make_tuple(give(std::move(out), {m, size_t(5)}), dj);
}

NB_MODULE(_core, m) {
  nb::class_<Options>(m, "Options").def(nb::init<>())
      .def_rw("B", &Options::B).def_rw("turbine", &Options::turbine).def_rw("tip_loss", &Options::tip_loss)
      .def_rw("hub_loss", &Options::hub_loss).def_rw("swirl", &Options::swirl).def_rw("drag", &Options::drag)
      .def_rw("induction", &Options::induction).def_rw("inverse", &Options::inverse)
      .def_rw("buhl_with_loss", &Options::buhl_with_loss).def_rw("re_iterations", &Options::re_iterations)
      .def_rw("mach_correction", &Options::mach_correction).def_rw("re_ref", &Options::re_ref).def_rw("re_exp", &Options::re_exp)
      .def_rw("rotation", &Options::rotation).def_rw("du_a", &Options::du_a).def_rw("du_b", &Options::du_b)
      .def_rw("du_d", &Options::du_d).def_rw("npts", &Options::npts);
  nb::class_<AirfoilData>(m, "AirfoilData")
      .def("__init__", [](AirfoilData* t, In alpha, In re, In mach, bool log_re, std::vector<In> y, std::vector<In> s, double slope, double a0) {
        new (t) AirfoilData();
        t->alpha = copy(alpha); t->mach = copy(mach); t->log_re = log_re; t->lift_slope = slope; t->alpha0 = a0;
        for (double v : copy(re)) t->re.push_back(t->re_axis(v));
        need(y.size() == 3 && s.size() == 3, "three tables are needed");
        for (int k = 0; k < 3; ++k) {
          t->y[k] = copy(y[k]); t->m[k] = copy(s[k]);
          need(t->y[k].empty() || t->y[k].size() == t->alpha.size() * t->re.size() * t->mach.size(), "table has the wrong size");
          need(t->y[k].size() == t->m[k].size(), "values and slopes must have the same size");
        }
      }, "alpha"_a, "Re"_a, "Mach"_a, "log_re"_a, "values"_a, "slopes"_a, "lift_slope"_a, "alpha0"_a)
      .def("evaluate", [](const AirfoilData& t, In a, In Re, In M) {
        const size_t n = a.size(); need(Re.size() == n && M.size() == n, "array sizes do not match");
        std::vector<double> v(n * 3), d(n * 9);
        for (size_t i = 0; i < n; ++i) t.eval(a.data()[i], Re.data()[i], M.data()[i], &v[3 * i], reinterpret_cast<double(*)[3]>(&d[9 * i]));
        return nb::make_tuple(give(std::move(v), {n, size_t(3)}), give(std::move(d), {n, size_t(3), size_t(3)}));
      })
      .def("axis_weights", [](const AirfoilData& t, In Re, In M) {  // (n, nRe), (n, nMach)
        const size_t n = Re.size(), a = t.re.size(), b = t.mach.size();
        std::vector<double> u(n * a), w(n * b);
        for (size_t i = 0; i < n; ++i) {
          const AxisWeights p = axis_weights(t.re, t.re_axis(Re.data()[i])), q = axis_weights(t.mach, M.data()[i]);
          for (int k = 0; k < p.n; ++k) u[i * a + p.at[k]] = p.w[k];
          for (int k = 0; k < q.n; ++k) w[i * b + q.at[k]] = q.w[k];
        }
        return nb::make_tuple(give(std::move(u), {n, a}), give(std::move(w), {n, b}));
      });
  m.def("sections", &sections); m.def("residual", &residual); m.def("velocities", &velocities); m.def("totals", &totals);
  nb::list names; for (const char* s : {"Np", "Tp", "Mp", "a", "ap", "u", "v", "phi", "alpha", "W", "Re", "Mach", "cl", "cd", "cm", "cn", "ct", "F", "twist"}) names.append(s);
  m.attr("OUTPUTS") = names;
}
