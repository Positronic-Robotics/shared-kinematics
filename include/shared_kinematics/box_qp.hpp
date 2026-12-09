#pragma once

#include <algorithm>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Core>

namespace shared_kinematics {

namespace box_qp {

// Where minimize_on_box holds each variable: free, at its lower or upper bound, or fixed by a zero-width box.
enum class Hold { kFree, kLower, kUpper, kFixed };

// argmin 0.5 d^T H d + g^T d over the free variables, with every other variable held at its value in d.
inline Eigen::VectorXd newton_point_on_free(const Eigen::MatrixXd& H, const Eigen::VectorXd& g,
                                            const Eigen::VectorXd& d, const std::vector<Hold>& hold) {
  const int n = static_cast<int>(d.size());
  std::vector<int> free_index;
  for (int i = 0; i < n; ++i)
    if (hold[i] == Hold::kFree) free_index.push_back(i);
  Eigen::VectorXd p = d;
  const int n_free = static_cast<int>(free_index.size());
  if (n_free == 0) return p;
  Eigen::MatrixXd H_ff(n_free, n_free);
  Eigen::VectorXd rhs(n_free);
  for (int a = 0; a < n_free; ++a) {
    const int i = free_index[a];
    rhs(a) = -g(i);
    for (int j = 0; j < n; ++j)
      if (hold[j] != Hold::kFree) rhs(a) -= H(i, j) * d(j);
    for (int b = 0; b < n_free; ++b) H_ff(a, b) = H(i, free_index[b]);
  }
  const Eigen::VectorXd x = H_ff.llt().solve(rhs);
  for (int a = 0; a < n_free; ++a) p(free_index[a]) = x(a);
  return p;
}

// The free variable whose bound the move from d to p meets first, and the part of the move that reaches it.
struct FirstBound {
  int index = -1;  // -1: the move stays inside the box
  double fraction = 1.0;
};

inline FirstBound first_bound_on_the_move(const Eigen::VectorXd& d, const Eigen::VectorXd& p,
                                          const Eigen::VectorXd& lo, const Eigen::VectorXd& hi,
                                          const std::vector<Hold>& hold) {
  FirstBound first;
  for (int i = 0; i < static_cast<int>(d.size()); ++i) {
    if (hold[i] != Hold::kFree) continue;
    const double edge = p(i) < lo(i) ? lo(i) : p(i) > hi(i) ? hi(i) : p(i);
    if (edge == p(i)) continue;
    const double fraction = (edge - d(i)) / (p(i) - d(i));
    if (fraction < first.fraction) first = {i, fraction};
  }
  return first;
}

// The held variable whose move into the box lowers the cost most, or -1 when no move does.
inline int variable_to_release(const Eigen::VectorXd& grad, const std::vector<Hold>& hold) {
  int release = -1;
  double strongest = 1e-12;
  for (int i = 0; i < static_cast<int>(grad.size()); ++i) {
    const double pull = hold[i] == Hold::kLower ? -grad(i) : hold[i] == Hold::kUpper ? grad(i) : 0.0;
    if (pull > strongest) {
      strongest = pull;
      release = i;
    }
  }
  return release;
}

}  // namespace box_qp

// argmin 0.5 d^T H d + g^T d subject to lo <= d <= hi, by a primal active set.
// H must be positive definite, and lo <= 0 <= hi, so that d = 0 is a feasible start.
inline Eigen::VectorXd minimize_on_box(const Eigen::MatrixXd& H, const Eigen::VectorXd& g, const Eigen::VectorXd& lo,
                                       const Eigen::VectorXd& hi) {
  using box_qp::Hold;
  const int n = static_cast<int>(g.size());
  std::vector<Hold> hold(n, Hold::kFree);
  Eigen::VectorXd d = Eigen::VectorXd::Zero(n);
  for (int i = 0; i < n; ++i)
    if (lo(i) >= hi(i)) {
      hold[i] = Hold::kFixed;
      d(i) = lo(i);
    }
  // Each pass either holds a variable at a bound or frees one, so a few passes per variable are enough.
  const int passes = std::max(64, 8 * n);
  for (int pass = 0; pass < passes; ++pass) {
    const Eigen::VectorXd p = box_qp::newton_point_on_free(H, g, d, hold);
    const box_qp::FirstBound first = box_qp::first_bound_on_the_move(d, p, lo, hi, hold);
    if (first.index >= 0) {
      d += first.fraction * (p - d);
      const bool at_lower = p(first.index) < lo(first.index);
      d(first.index) = at_lower ? lo(first.index) : hi(first.index);
      hold[first.index] = at_lower ? Hold::kLower : Hold::kUpper;
      continue;
    }
    d = p;
    const int release = box_qp::variable_to_release(H * d + g, hold);
    if (release < 0) return d;
    hold[release] = Hold::kFree;
  }
  return d;
}

}  // namespace shared_kinematics
