// Airfoil tables cl, cd, cm over angle of attack, Reynolds number and Mach number.
#pragma once
#include "dual.hpp"
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace ccb {

constexpr double kPi = 3.14159265358979323846;

struct AxisWeights { int n = 0; int at[4]; double w[4], dw[4]; };

// Cubic Hermite interpolation whose node slopes are those of the parabola through three
// neighbours: smooth, local and linear in the data.  Constant beyond the ends.
inline AxisWeights axis_weights(const std::vector<double>& x, double q) {
  AxisWeights r;
  const int n = int(x.size());
  auto add = [&](int i, double w, double dw) {
    for (int k = 0; k < r.n; ++k) if (r.at[k] == i) { r.w[k] += w; r.dw[k] += dw; return; }
    r.at[r.n] = i; r.w[r.n] = w; r.dw[r.n++] = dw;
  };
  if (n == 1 || q <= x[0]) { add(0, 1, 0); return r; }
  if (q >= x[n - 1]) { add(n - 1, 1, 0); return r; }
  const int i = int(std::upper_bound(x.begin(), x.end(), q) - x.begin()) - 1;
  const double h = x[i + 1] - x[i], t = (q - x[i]) / h;
  auto slope = [&](int k, double c, double dc) {  // adds c * (slope at node k)
    if (n == 2) { const double s = 1 / (x[1] - x[0]); add(0, -c * s, -dc * s); add(1, c * s, dc * s); return; }
    const int a = std::min(std::max(k - 1, 0), n - 3);
    const double p = x[k], x0 = x[a], x1 = x[a + 1], x2 = x[a + 2];
    const double l[3] = {(2 * p - x1 - x2) / ((x0 - x1) * (x0 - x2)), (2 * p - x0 - x2) / ((x1 - x0) * (x1 - x2)),
                         (2 * p - x0 - x1) / ((x2 - x0) * (x2 - x1))};
    for (int j = 0; j < 3; ++j) add(a + j, c * l[j], dc * l[j]);
  };
  add(i, (1 + 2 * t) * (1 - t) * (1 - t), 6 * t * (t - 1) / h);
  add(i + 1, t * t * (3 - 2 * t), -6 * t * (t - 1) / h);
  slope(i, h * t * (1 - t) * (1 - t), (1 - t) * (1 - 3 * t));
  slope(i + 1, h * t * t * (t - 1), t * (3 * t - 2));
  return r;
}

// values and slopes over alpha are given at the nodes: [table][column][alpha]
struct AirfoilData {
  std::vector<double> alpha, re, mach;
  bool log_re = true;
  std::vector<double> y[3], m[3];
  double lift_slope = 0, alpha0 = 0;  // only used by the rotational correction

  double re_axis(double Re) const { return log_re ? std::log(std::max(Re, 1e-300)) : Re; }

  // v[t]: cl, cd, cm;  d[t][k]: derivatives with respect to alpha, Re, Mach
  void eval(double a, double Re, double Mach, double v[3], double d[3][3]) const {
    a -= 2 * kPi * std::round(a / (2 * kPi));
    const int na = int(alpha.size());
    int i = 0; double t = 0, h = 1; bool inside = true;
    if (a <= alpha[0]) inside = false;
    else if (a >= alpha[na - 1]) { i = na - 2; t = 1; inside = false; }
    else i = int(std::upper_bound(alpha.begin(), alpha.end(), a) - alpha.begin()) - 1;
    h = alpha[i + 1] - alpha[i];
    if (inside) t = (a - alpha[i]) / h;
    const double b[4] = {(1 + 2 * t) * (1 - t) * (1 - t), t * t * (3 - 2 * t), h * t * (1 - t) * (1 - t), h * t * t * (t - 1)};
    const double db[4] = {6 * t * (t - 1) / h, -6 * t * (t - 1) / h, (1 - t) * (1 - 3 * t), t * (3 * t - 2)};
    const AxisWeights wr = axis_weights(re, re_axis(Re)), wm = axis_weights(mach, Mach);
    const double dax = log_re ? 1 / std::max(Re, 1e-300) : 1.0;
    for (int k = 0; k < 3; ++k) {
      v[k] = d[k][0] = d[k][1] = d[k][2] = 0;
      if (y[k].empty()) continue;
      for (int p = 0; p < wr.n; ++p) for (int q = 0; q < wm.n; ++q) {
        const size_t at = size_t(wr.at[p] * int(mach.size()) + wm.at[q]) * na + i;
        const double *yy = &y[k][at], *mm = &m[k][at];
        const double f = b[0] * yy[0] + b[1] * yy[1] + b[2] * mm[0] + b[3] * mm[1];
        v[k] += wr.w[p] * wm.w[q] * f;
        if (inside) d[k][0] += wr.w[p] * wm.w[q] * (db[0] * yy[0] + db[1] * yy[1] + db[2] * mm[0] + db[3] * mm[1]);
        d[k][1] += wr.dw[p] * dax * wm.w[q] * f;
        d[k][2] += wr.w[p] * wm.dw[q] * f;
      }
    }
  }
};

inline void lookup(const AirfoilData& af, double a, double Re, double M, double c[3]) {
  double d[3][3]; af.eval(a, Re, M, c, d);
}
template <int N> void lookup(const AirfoilData& af, const Dual<N>& a, const Dual<N>& Re, const Dual<N>& M, Dual<N> c[3]) {
  double v[3], d[3][3]; af.eval(a.v, Re.v, M.v, v, d);
  for (int k = 0; k < 3; ++k) {
    c[k].v = v[k];
    for (int i = 0; i < N; ++i) c[k].d[i] = d[k][0] * a.d[i] + d[k][1] * Re.d[i] + d[k][2] * M.d[i];
  }
}

}  // namespace ccb
