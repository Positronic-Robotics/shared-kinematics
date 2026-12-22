#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include "box_qp.hpp"
#include "chain.hpp"
#include "checks.hpp"
#include "guard.hpp"

namespace shared_kinematics {

struct ReachParams {
  // Each joint of the goal stays this near q_ref, rad, so the goal stays on the posture of q_ref. Can be infinite.
  double window = 0.5;
  // The Gauss-Newton steps of one descent.
  int max_iterations = 60;
  // How much 1 rad of tool rotation miss costs, as m of tool position miss.
  double rotation_weight = 1.0;
  // Below this smallest singular value of the weighted tool Jacobian at q_ref, the move from q_ref is damped.
  double damping_singular_value = 0.1;
  // The joints that the solve pulls toward along the null space of the tool Jacobian. Empty: no pull. An arm with 6
  // joints or less has no null space.
  Eigen::VectorXd posture;
  // The part of the null-space offset from `posture` that one solve removes.
  double posture_pull = 0.02;
  double posture_weight = 0.1;
  // The solve pushes a self pair apart less than this above its limit, m.
  double self_push_band = 0.01;
  // The solve pushes a bounded part away from a side less than this above its floor, m.
  double plane_push_band = 0.01;
  // 1 cm inside a push band costs as much as `push_weight` cm of tool miss.
  double push_weight = 20.0;
};

struct ReachResult {
  Eigen::VectorXd q;      // the joints closest to the target, in the joint box
  Eigen::VectorXd start;  // the point of the joint box nearest q_ref: the start of the move to q
  double miss_m = 0.0;    // the distance of the tool at q from the target, m
  double miss_rad = 0.0;  // the angle of the tool at q from the target, rad
  // The sides whose push, left out, lets the solve go on from q and take the tool more than kHoldTolerance away, and
  // whether the pushes of the self pairs do so together. A solve that runs out of max_iterations while its joints still
  // move names none of them: only miss_m and miss_rad show its miss.
  std::vector<std::string> bound_sides;
  bool self_bound = false;
};

// A push that keeps the tool back by no more than this does not hold it, m, with `rotation_weight` m per rad.
inline constexpr double kHoldTolerance = 0.001;

// A descent that runs out of steps with a next step longer than this is not at rest, rad.
inline constexpr double kRestStep = 1e-4;

// The pose of a tool in the arm base frame, and its Jacobian there: 6 x joints, linear rows first, m and rad per rad.
struct ToolState {
  Eigen::Isometry3d pose;
  Eigen::MatrixXd jacobian;
};

// The state of a tool at the joints q.
using ToolModel = std::function<ToolState(const Eigen::VectorXd& q)>;

// Finds the joints near q_ref that put a tool closest to a target pose, and pushes the arm away from the floors of
// the guard. It never refuses a finite q_ref and a rigid target. Each joint of q stays in the joint box: within the
// window of q_ref, and inside the joint range.
class ReachSolver {
 public:
  ReachSolver(Guard guard, int tool_link, Eigen::Isometry3d tool = Eigen::Isometry3d::Identity(),
              ReachParams params = {})
      : guard_(std::move(guard)), tool_link_(tool_link), tool_(tool), params_(std::move(params)) {
    const Chain& chain = guard_.model().chain;
    require::at_least(chain.joint_count(), 1, "the joint count of a ReachSolver arm");
    require::index(tool_link_, chain.link_count(), "the tool link");
    require::rigid(tool_.matrix(), "the tool pose");
    if (std::isnan(params_.window) || params_.window < 0)
      throw std::invalid_argument("ReachParams.window is not 0 or more");
    require::at_least(params_.max_iterations, 1, "ReachParams.max_iterations");
    require::positive(params_.rotation_weight, "ReachParams.rotation_weight");
    require::nonnegative(params_.damping_singular_value, "ReachParams.damping_singular_value");
    if (params_.posture.size() != 0) {
      if (params_.posture.size() != chain.joint_count())
        throw std::invalid_argument("ReachParams.posture has " + std::to_string(params_.posture.size()) +
                                    " joints, not " + std::to_string(chain.joint_count()));
      require::finite(params_.posture, "ReachParams.posture");
    }
    require::nonnegative(params_.posture_pull, "ReachParams.posture_pull");
    require::nonnegative(params_.posture_weight, "ReachParams.posture_weight");
    require::nonnegative(params_.self_push_band, "ReachParams.self_push_band");
    require::nonnegative(params_.plane_push_band, "ReachParams.plane_push_band");
    require::nonnegative(params_.push_weight, "ReachParams.push_weight");
  }

  const Guard& guard() const { return guard_; }
  int tool_link() const { return tool_link_; }
  const Eigen::Isometry3d& tool() const { return tool_; }
  const ReachParams& params() const { return params_; }

  // The tool pose at q, in the arm base frame.
  Eigen::Isometry3d tool_pose(const Eigen::VectorXd& q) const {
    guard_.model().chain.check_joints(q);
    return guard_.model().chain.frames(q)[tool_link_] * tool_;
  }

  // The tool pose at q and its Jacobian there.
  ToolState tool_state(const Eigen::VectorXd& q) const {
    const Chain& chain = guard_.model().chain;
    chain.check_joints(q);
    const Frames f = chain.frames(q);
    ToolState at{f[tool_link_] * tool_, Eigen::MatrixXd::Zero(6, chain.joint_count())};
    for (int j : chain.moving_joints(tool_link_)) {
      const Eigen::Isometry3d& frame = f[chain.joint_link(j)];
      const Eigen::Vector3d axis = frame.linear() * chain.link(chain.joint_link(j)).axis;
      at.jacobian.block<3, 1>(0, j) = axis.cross(at.pose.translation() - frame.translation());
      at.jacobian.block<3, 1>(3, j) = axis;
    }
    return at;
  }

  // The joints closest to `target`, a tool pose in the arm base frame, from q_ref. A side holds the tool at the lowest
  // corner of the gripper over `opening`. The README states the rules.
  ReachResult solve(const Eigen::Isometry3d& target, const Eigen::VectorXd& q_ref, const Opening& opening = {}) const {
    return solve(target, q_ref, [this](const Eigen::VectorXd& q) { return tool_state(q); }, opening);
  }

  // `solve` with the tool of `model`, for an arm that reports its own calibrated kinematics. The guard keeps its chain.
  ReachResult solve(const Eigen::Isometry3d& target, const Eigen::VectorXd& q_ref, const ToolModel& model,
                    const Opening& opening = {}) const {
    guard_.model().chain.check_joints(q_ref);
    require::rigid(target.matrix(), "the target");
    const Problem problem = setup(target, q_ref, model, opening);
    Descent answer = descend(problem, false);
    if (!answer.settled) answer = descend(problem, true);
    ReachResult result;
    result.q = std::move(answer.q);
    result.start = problem.start;
    const Eigen::Isometry3d at = model(result.q).pose;
    result.miss_m = (at.translation() - target.translation()).norm();
    result.miss_rad = Eigen::AngleAxisd(at.linear().transpose() * target.linear()).angle();
    note_holds(problem, answer, result);
    return result;
  }

 private:
  // What one solve holds fixed: the target, the opening, the joint box, the damping and the null-space pull.
  struct Problem {
    const ToolModel& model;
    Opening opening;
    Eigen::Vector3d t_target;
    Eigen::Matrix3d R_target;
    Eigen::VectorXd q_ref, lower, upper, start;
    double mu_sq = 0.0;
    Eigen::MatrixXd null_directions;  // one column per pulled direction
    Eigen::VectorXd posture_target;
    // The solve leaves out the pushes of this side, or those of the self pairs for no side. Null: it leaves out none.
    const std::optional<std::string>* left_out = nullptr;
  };

  // How far a check is inside its push band (negative), its gradient in the joints, and its side; none for a self pair.
  struct Push {
    double inside;
    Eigen::VectorXd gradient;
    std::optional<std::string> side;
  };

  // One iterate: its tool Jacobian and pose miss, its push terms, and the cost that the Gauss-Newton step models.
  struct Iterate {
    Eigen::VectorXd q;
    Eigen::MatrixXd jacobian;
    Eigen::Matrix<double, 6, 1> e;
    std::vector<Push> pushes;
    Eigen::VectorXd posture_residual;
    double cost = 0.0;
  };

  struct Descent {
    Eigen::VectorXd q;
    Iterate last;  // the last iterate: within the step tolerance of q
    bool settled;
  };

  // The tool of `model` at q, with the angular rows of its Jacobian in `rotation_weight` m per rad.
  ToolState weighted(const ToolModel& model, const Eigen::VectorXd& q) const {
    ToolState at = model(q);
    at.jacobian.bottomRows<3>() *= params_.rotation_weight;
    return at;
  }

  // Each joint within the window of q_ref and inside its range; a joint of q_ref more than the window past its range
  // takes the point of the window nearest the range.
  void set_joint_box(Problem& p) const {
    const Chain& chain = guard_.model().chain;
    const double w = params_.window;
    const int n = chain.joint_count();
    p.lower.resize(n);
    p.upper.resize(n);
    for (int i = 0; i < n; ++i) {
      const double lo = chain.lower_limits()(i), hi = chain.upper_limits()(i);
      p.lower(i) = std::max(p.q_ref(i) - w, lo);
      p.upper(i) = std::min(p.q_ref(i) + w, hi);
      if (!(p.lower(i) <= p.upper(i))) p.lower(i) = p.upper(i) = p.q_ref(i) > hi ? p.q_ref(i) - w : p.q_ref(i) + w;
    }
    p.start = p.q_ref.cwiseMax(p.lower).cwiseMin(p.upper);
  }

  Problem setup(const Eigen::Isometry3d& target, const Eigen::VectorXd& q_ref, const ToolModel& model,
                const Opening& opening) const {
    Problem p{model, opening, target.translation(), target.linear(), q_ref, {}, {}, {}, 0.0, {}, {}, nullptr};
    set_joint_box(p);
    const int n = static_cast<int>(q_ref.size());
    const Eigen::MatrixXd J0 = weighted(model, q_ref).jacobian;
    // Eigenvalues of J^T J ascend: the first n - 6 span the null space, the next is s_min squared.
    const int null_count = std::max(0, n - 6);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(J0.transpose() * J0);
    const double s_min = std::sqrt(std::max(0.0, eig.eigenvalues()(null_count)));
    // Chiaverini's law; mu_max = S0 / sqrt(2) keeps the weak-direction gain s / (s^2 + mu^2) at or below 1 / S0.
    const double S0 = params_.damping_singular_value;
    p.mu_sq = s_min < S0 ? 0.5 * S0 * S0 * (1.0 - (s_min / S0) * (s_min / S0)) : 0.0;
    if (params_.posture.size() == 0 || null_count == 0) return p;
    p.null_directions = eig.eigenvectors().leftCols(null_count);
    p.posture_target.resize(null_count);
    for (int c = 0; c < null_count; ++c)
      p.posture_target(c) = -params_.posture_pull * p.null_directions.col(c).dot(q_ref - params_.posture);
    return p;
  }

  std::vector<Push> pushes_at(const Problem& p, const Eigen::VectorXd& q) const {
    std::vector<Push> pushes;
    if (params_.push_weight == 0) return pushes;
    const Distances rows = guard_.distances(q, {}, p.opening);
    for (std::size_t k = 0; k < rows.pairs.size(); ++k) {
      const double push = guard_.self_pair_limit(static_cast<int>(k)) + params_.self_push_band;
      if (rows.pairs[k].clearance < push)
        pushes.push_back({rows.pairs[k].clearance - push, rows.pairs[k].gradient, std::nullopt});
    }
    for (const PlaneDistance& plane : rows.planes)
      if (plane.distance < plane.floor + params_.plane_push_band)
        pushes.push_back({plane.distance - plane.floor - params_.plane_push_band, plane.gradient, plane.side});
    if (p.left_out)
      pushes.erase(std::remove_if(pushes.begin(), pushes.end(),
                                  [&](const Push& push) { return push.side == *p.left_out; }),
                   pushes.end());
    return pushes;
  }

  Iterate iterate_at(const Problem& p, const Eigen::VectorXd& q) const {
    Iterate x{q, {}, {}, pushes_at(p, q), Eigen::VectorXd::Zero(p.null_directions.cols()), 0.0};
    ToolState tool = weighted(p.model, q);
    x.jacobian = std::move(tool.jacobian);
    const Eigen::Matrix3d R = tool.pose.linear();
    const Eigen::AngleAxisd aa(R.transpose() * p.R_target);
    x.e << tool.pose.translation() - p.t_target, -R * ((params_.rotation_weight * aa.angle()) * aa.axis());
    const double w_sq = params_.posture_weight * params_.posture_weight;
    double posture_cost = 0.0;
    for (int c = 0; c < p.null_directions.cols(); ++c) {
      x.posture_residual(c) = p.null_directions.col(c).dot(q - p.q_ref) - p.posture_target(c);
      posture_cost += w_sq * x.posture_residual(c) * x.posture_residual(c);
    }
    x.cost = 0.5 * (x.e.squaredNorm() + p.mu_sq * (q - p.q_ref).squaredNorm() + posture_cost);
    const double push_sq = params_.push_weight * params_.push_weight;
    for (const Push& push : x.pushes) x.cost += 0.5 * push_sq * push.inside * push.inside;
    return x;
  }

  // The Gauss-Newton step of the cost at `at`: its Hessian model H and gradient g.
  std::pair<Eigen::MatrixXd, Eigen::VectorXd> model_at(const Problem& p, const Iterate& at) const {
    const Eigen::MatrixXd& J = at.jacobian;
    const int n = static_cast<int>(at.q.size());
    const double w_sq = params_.posture_weight * params_.posture_weight;
    const double push_sq = params_.push_weight * params_.push_weight;
    // Keeps each Gauss-Newton step finite at an exact singularity; it vanishes at the fixed point.
    constexpr double kLevenberg = 1e-4;
    Eigen::MatrixXd H = J.transpose() * J + (p.mu_sq + kLevenberg) * Eigen::MatrixXd::Identity(n, n);
    Eigen::VectorXd g = J.transpose() * at.e + p.mu_sq * (at.q - p.q_ref);
    for (int c = 0; c < p.null_directions.cols(); ++c) {
      H += w_sq * p.null_directions.col(c) * p.null_directions.col(c).transpose();
      g += w_sq * at.posture_residual(c) * p.null_directions.col(c);
    }
    for (const Push& push : at.pushes) {
      H += push_sq * push.gradient * push.gradient.transpose();
      g += push_sq * push.inside * push.gradient;
    }
    return {H, g};
  }

  Eigen::VectorXd next_step(const Problem& p, const Iterate& at) const {
    const auto [H, g] = model_at(p, at);
    return minimize_on_box(H, g, p.lower - at.q, p.upper - at.q);
  }

  // Names in `result` what holds the tool where `answer` rests: each side whose pushes, left out, let the solve go on
  // from there and take the tool more than kHoldTolerance away, and the self pairs by the same rule. A settled descent
  // is at rest, also where no step lowers the cost. One that runs out of steps is at rest when its next step is at most
  // kRestStep.
  void note_holds(const Problem& p, const Descent& answer, ReachResult& result) const {
    const Iterate& at = answer.last;
    if (at.pushes.empty() || (!answer.settled && next_step(p, at).norm() > kRestStep)) return;
    std::vector<std::optional<std::string>> sides;
    for (const Push& push : at.pushes)
      if (std::find(sides.begin(), sides.end(), push.side) == sides.end()) sides.push_back(push.side);
    Problem onward = p;
    onward.start = at.q;
    const Eigen::Isometry3d held = p.model(descend(onward, true).q).pose;
    for (const std::optional<std::string>& side : sides) {
      onward.left_out = &side;
      const Eigen::Isometry3d free = p.model(descend(onward, true).q).pose;
      const double turn = Eigen::AngleAxisd(held.linear().transpose() * free.linear()).angle();
      if (std::hypot((free.translation() - held.translation()).norm(), params_.rotation_weight * turn) <= kHoldTolerance)
        continue;
      if (side)
        result.bound_sides.push_back(*side);
      else
        result.self_bound = true;
    }
  }

  // Gauss-Newton from the start, inside the joint box. With `backtrack`, each step is halved until the cost falls
  // enough.
  Descent descend(const Problem& p, bool backtrack) const {
    constexpr double kStepTolerance = 1e-9;  // rad
    // A backtracking step lowers the cost by at least kSufficientDecrease of the slope's prediction, in at most
    // kLineSearchSteps trials.
    constexpr int kLineSearchSteps = 10;
    constexpr double kSufficientDecrease = 1e-4;
    const auto boxed = [&](const Eigen::VectorXd& q) { return Eigen::VectorXd(q.cwiseMax(p.lower).cwiseMin(p.upper)); };
    Iterate at = iterate_at(p, p.start);
    for (int it = 0; it < params_.max_iterations; ++it) {
      const auto [H, g] = model_at(p, at);
      const Eigen::VectorXd d = minimize_on_box(H, g, p.lower - at.q, p.upper - at.q);
      if (d.norm() < kStepTolerance) {
        Eigen::VectorXd q = boxed(at.q + d);
        return {std::move(q), std::move(at), true};
      }
      const double slope = g.dot(d);
      double part = 1.0;
      Iterate next = iterate_at(p, boxed(at.q + d));
      const auto too_high = [&] { return backtrack && next.cost > at.cost + kSufficientDecrease * part * slope; };
      for (int ls = 1; ls < kLineSearchSteps && too_high(); ++ls) {
        part *= 0.5;
        next = iterate_at(p, boxed(at.q + part * d));
      }
      if (too_high()) return {at.q, at, true};  // no step lowers the cost
      at = std::move(next);
    }
    return {at.q, at, false};
  }

  Guard guard_;
  int tool_link_;
  Eigen::Isometry3d tool_;
  ReachParams params_;
};

}  // namespace shared_kinematics
