#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>

#include "chain.hpp"
#include "checks.hpp"

namespace shared_kinematics {

// The result of cap_press. A contact is a row of its gradients.
struct PressStep {
  Eigen::VectorXd q;           // the reference after the step, with only the part that presses past the cap taken out
  Eigen::VectorXd on_line;     // the reference after the step cut short on its straight line at the cap
  Eigen::VectorXd press;       // the press on each contact before the step, N; below 0 the spring pulls it off its side
  std::optional<int> contact;  // the contact that cuts the step most; none when the step is whole
};

// The most joints of an arm that cap_press takes. Storage of this size keeps the eigenvalues off the heap.
inline constexpr int kMostPressJoints = 8;

// The work storage of cap_press_into.
class PressScratch {
  friend void cap_press_into(const Eigen::Ref<const Eigen::MatrixXd>& gradients,
                             const Eigen::Ref<const Eigen::MatrixXd>& stiffness, const JointsRef& q,
                             const JointsRef& ref, const JointsRef& next, double cap, PressScratch& scratch,
                             PressStep& out);

  template <int Columns>
  using Small =
      Eigen::Matrix<double, Eigen::Dynamic, Columns, 0, kMostPressJoints, Columns == 1 ? 1 : kMostPressJoints>;
  // The press past the cap that counts as rounding, N.
  static constexpr double kSlack = 1e-9;
  // A stiffness under this part of the stiffest counts as none.
  static constexpr double kLeastStiffness = 1e-6;

  void size(Eigen::Index contacts, Eigen::Index joints) {
    lift_.setZero(joints, contacts);
    compliance_.setZero(contacts);
    deepest_.setZero(contacts);
    holds_.resize(contacts);
    step_.resize(joints);
    x_.resize(joints);
  }

  // Sets lift_ to K^+ g of each contact, and compliance_ to g^T K^+ g.
  void give_way(const Eigen::Ref<const Eigen::MatrixXd>& gradients,
                const Eigen::Ref<const Eigen::MatrixXd>& stiffness) {
    spring_.compute(stiffness);
    const Small<1>& stiff = spring_.eigenvalues();
    for (Eigen::Index k = 0; k < stiff.size(); ++k) {
      if (!(stiff(k) > kLeastStiffness * stiff.maxCoeff())) continue;
      for (Eigen::Index i = 0; i < gradients.rows(); ++i) {
        const double along = gradients.row(i).dot(spring_.eigenvectors().col(k));
        lift_.col(i) += along / stiff(k) * spring_.eigenvectors().col(k);
        compliance_(i) += along * along / stiff(k);
      }
    }
  }

  // Sets x_ to the step nearest to step_, by the energy x^T K x of the spring, that takes no contact deeper than its
  // deepest_: step_ plus a lift at each contact that holds it, by an active set. False when the set does not settle.
  bool slide(const Eigen::Ref<const Eigen::MatrixXd>& gradients) {
    const int contacts = static_cast<int>(gradients.rows());
    std::fill(holds_.begin(), holds_.end(), 0);
    for (int pass = 0; pass < 4 * contacts + 4; ++pass) {
      std::array<int, kMostPressJoints> rows{};
      int n = 0;
      for (int i = 0; i < contacts; ++i) {
        if (!holds_[i]) continue;
        if (n == kMostPressJoints) return false;
        rows[n++] = i;
      }
      x_ = step_;
      if (n > 0) {
        Small<Eigen::Dynamic> rise(n, n);
        Small<1> missing(n);
        for (int r = 0; r < n; ++r) {
          for (int c = 0; c < n; ++c) rise(r, c) = gradients.row(rows[r]).dot(lift_.col(rows[c]));
          missing(r) = -deepest_(rows[r]) - gradients.row(rows[r]).dot(step_);
        }
        const Small<1> force = rise.completeOrthogonalDecomposition().solve(missing);
        Eigen::Index least = 0;
        if (force.minCoeff(&least) < 0.0) {
          holds_[rows[least]] = 0;
          continue;
        }
        for (int r = 0; r < n; ++r) x_ += force(r) * lift_.col(rows[r]);
      }
      int worst = -1;
      double too_much = kSlack;
      for (int i = 0; i < contacts; ++i) {
        if (!(compliance_(i) > 0.0)) continue;
        const double past = (-gradients.row(i).dot(x_) - deepest_(i)) / compliance_(i);
        if (past > too_much) {
          too_much = past;
          worst = i;
        }
      }
      if (worst < 0) return true;
      if (holds_[worst]) return false;
      holds_[worst] = 1;
    }
    return false;
  }

  Eigen::SelfAdjointEigenSolver<Small<Eigen::Dynamic>> spring_;
  Eigen::MatrixXd lift_;  // a column per contact
  Eigen::VectorXd compliance_;
  Eigen::VectorXd deepest_;  // per contact, the most that the step may take it deeper, m, 0 or more
  Eigen::VectorXd step_;
  Eigen::VectorXd x_;
  std::vector<char> holds_;
};

// Takes out of the step of a joint reference from `ref` to `next` the part that presses a contact past `cap`, N, and
// keeps the part along the side. A spring of joint `stiffness` K (symmetric, positive semidefinite, Nm/rad) pulls the
// arm at `q` to its reference. A row of `gradients` is the gradient g = n^T J in the joints of the distance of one
// contact from its side, along the side normal n. The press on a contact is k (g . (q - ref)), k = 1 / (g^T K^+ g).
// A row of zeros is no contact, so a control loop can keep one row for each pad at each side.
//
// No contact goes deeper past the cap, or deeper than `next` takes it. A contact already past the cap goes no deeper.
// Its own press does not lift it, but the part taken out for another contact can. The taken part is along K^+ g, so an
// arm that rests on the side without friction rests at the same place as with no cap. A step that no contact cuts comes
// back bit for bit. When the contacts do not settle, `q` is `on_line`. `out` must not share memory with q, ref or next.
// A call with the counts of rows and joints of the last call takes no heap memory.
inline void cap_press_into(const Eigen::Ref<const Eigen::MatrixXd>& gradients,
                           const Eigen::Ref<const Eigen::MatrixXd>& stiffness, const JointsRef& q, const JointsRef& ref,
                           const JointsRef& next, double cap, PressScratch& scratch, PressStep& out) {
  const Eigen::Index joints = ref.size(), contacts = gradients.rows();
  if (q.size() != joints || next.size() != joints || stiffness.rows() != joints || stiffness.cols() != joints ||
      (contacts > 0 && gradients.cols() != joints))
    throw std::invalid_argument("q, next, the gradients and the stiffness do not have the joint count of ref");
  if (joints > kMostPressJoints)
    throw std::invalid_argument("cap_press takes at most " + std::to_string(kMostPressJoints) + " joints");
  for (const double* in : {q.data(), ref.data(), next.data()})
    if (joints > 0 && (in == out.q.data() || in == out.on_line.data() || in == out.press.data()))
      throw std::invalid_argument("the PressStep of cap_press_into shares memory with q, ref or next");
  require::cap(cap, "the press cap");
  require::finite(q, "q");
  require::finite(ref, "ref");
  require::finite(next, "next");
  out.q = next;
  out.on_line = next;
  out.contact.reset();
  out.press.setZero(contacts);
  scratch.size(contacts, joints);
  if ((gradients.array() == 0.0).all()) return;
  require::finite(gradients, "gradients");
  require::finite(stiffness, "stiffness");
  scratch.give_way(gradients, stiffness);
  scratch.step_ = next - ref;
  double s = 1.0;
  for (Eigen::Index i = 0; i < contacts; ++i) {
    const double compliance = scratch.compliance_(i);
    if (!(compliance > 0.0)) continue;  // the spring has no stiffness along g, so it cannot press the contact
    const double lead = gradients.row(i).dot(q - ref);
    out.press(i) = lead / compliance;
    const double deeper = std::max(0.0, -gradients.row(i).dot(scratch.step_));
    const double room = std::max(0.0, cap * compliance - lead);
    scratch.deepest_(i) = std::min(deeper, room);
    if (room < s * deeper) {
      s = room / deeper;
      out.contact = static_cast<int>(i);
    }
  }
  if (!out.contact) return;
  out.on_line = ref + s * scratch.step_;
  if (scratch.slide(gradients))
    out.q = ref + scratch.x_;
  else
    out.q = out.on_line;
}

// cap_press_into with its own storage.
inline PressStep cap_press(const Eigen::MatrixXd& gradients, const Eigen::MatrixXd& stiffness, const Eigen::VectorXd& q,
                           const Eigen::VectorXd& ref, const Eigen::VectorXd& next, double cap) {
  PressScratch scratch;
  PressStep out;
  cap_press_into(gradients, stiffness, q, ref, next, cap, scratch, out);
  return out;
}

}  // namespace shared_kinematics
