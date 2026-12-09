#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/QR>

#include "checks.hpp"
#include "guard.hpp"
#include "rate_limiter.hpp"
#include "reach.hpp"

namespace shared_kinematics {

// A tool pose in the arm base frame.
struct PoseTarget {
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
};

// The joints of the arm, for example from a policy with joint output.
struct JointTarget {
  Eigen::VectorXd q;
};

// The solve of each tick: 8 Gauss-Newton steps from the joints sent last, and 1 rad of tool turn costs as much as
// 0.1 m of tool travel.
inline ReachParams tracker_reach_params() {
  ReachParams p;
  p.max_iterations = 8;
  p.rotation_weight = 0.1;
  return p;
}

// What the goal does while the target is out of reach.
enum class OnMiss {
  kFollow,  // the goal follows the target to the edge of reach
  kHold,    // the goal stays at the goal of the last tick
};

struct TrackParams {
  Eigen::VectorXd max_speed;  // rad/s, one entry per joint
  Eigen::VectorXd max_accel;  // rad/s^2, one entry per joint
  double max_dt = 0.0;        // the control period, s: a late tick does not catch up
  // The joints sent stay this near the joints read, rad. A larger gap is a stall.
  double standoff = 0.4;
  // A check of the guard less than this above its floor bends the move to the goal, m.
  double slide_band = 0.02;
  // A goal whose tool misses the target by more than this holds for reach, m of sqrt(dp^2 + (w dtheta)^2).
  double reach_tolerance = 0.001;
  ReachParams reach = tracker_reach_params();
  OnMiss on_miss = OnMiss::kFollow;
};

// A reason that keeps the joints sent from the target.
enum class Hold {
  kReach,       // the goal misses the target by more than reach_tolerance
  kJointLimit,  // a joint of the target is past the joint range, or the limiter brakes a joint at it
  kSide,        // a side bends, stops or slows the step: TrackStep::sides names it
  kSelf,        // a self pair bends or stops the step
  kOther,       // another body bends, stops or slows the step: TrackStep::others names it
  kSpeed,       // speed_scale slows the step
  kAccel,       // the acceleration cap cuts the change of speed
  kStall,       // the arm does not follow, or was moved: the step starts at rest or stops at the standoff
};

struct TrackStep {
  Eigen::VectorXd q;     // the joints to send
  Eigen::VectorXd dq;    // the joint speeds of the step, rad/s
  Eigen::VectorXd goal;  // the goal of this tick, after Guard::clip
  double miss_m = 0.0;   // the distance of the tool at the goal before the guard from the target, m
  double miss_rad = 0.0;
  std::vector<Hold> held;          // each reason that keeps q from the target
  std::vector<std::string> sides;  // the sides that bend, stop or slow the step
  std::vector<int> others;         // the other bodies that bend, stop or slow the step
};

// Turns a streamed target into the joints to send in each tick: the closest reachable goal near the joints sent last,
// cut by the guard, then reached under a speed cap and an acceleration cap. It never refuses a target and never
// leaves the posture of the joints sent. The README states the rules.
class Tracker {
 public:
  Tracker(Guard guard, int tool_link, Eigen::Isometry3d tool, TrackParams params)
      : solver_(std::move(guard), tool_link, tool, params.reach),
        probe_(solver_.guard(), tool_link, tool, probe_params(params.reach)),
        limiter_(limits_of(solver_.guard(), params)),
        params_(std::move(params)) {
    require::positive(params_.standoff, "TrackParams.standoff");
    require::nonnegative(params_.slide_band, "TrackParams.slide_band");
    require::nonnegative(params_.reach_tolerance, "TrackParams.reach_tolerance");
    // speed_scale names another body with this prefix, so a side name with it would read as another body.
    const std::string other = kOtherPrefix;
    for (const Plane& plane : solver_.guard().planes())
      if (plane.name.compare(0, other.size(), other) == 0)
        throw std::invalid_argument("the side " + plane.name + " starts with " + other + ", which names another body");
  }

  const Guard& guard() const { return solver_.guard(); }
  const ReachSolver& solver() const { return solver_; }
  const TrackParams& params() const { return params_; }
  // The joints sent last; none before the first reset or step.
  const std::optional<Eigen::VectorXd>& sent() const { return q_ref_; }

  // Starts from `q_read` at rest: at start, after a blocking move, after a fault.
  void reset(const Eigen::VectorXd& q_read) {
    guard().model().chain.check_joints(q_read);
    require::finite(q_read, "q_read");
    q_ref_ = q_read;
    dq_ = Eigen::VectorXd::Zero(q_read.size());
    goal_.reset();
    probe_q_.reset();
  }

  TrackStep step(const PoseTarget& target, const Eigen::VectorXd& q_read, double dt,
                 const std::vector<OtherBody>& others = {}) {
    TrackStep out;
    const Eigen::VectorXd q0 = start(q_read, dt, out);
    const ReachResult reach = solver_.solve(target.pose, q0);
    if (params_.on_miss == OnMiss::kHold && misses(reach) &&
        misses(advance_probe(target.pose, q0))) {
      const Eigen::VectorXd goal = goal_.value_or(q0);
      set_miss(target.pose, goal, out);
      follow(goal, q0, q_read, dt, others, out);
      goal_ = goal;
      return out;
    }
    if (!misses(reach)) probe_q_.reset();
    out.miss_m = reach.miss_m;
    out.miss_rad = reach.miss_rad;
    follow(reach.q, q0, q_read, dt, others, out);
    goal_ = out.goal;
    return out;
  }

  TrackStep step(const JointTarget& target, const Eigen::VectorXd& q_read, double dt,
                 const std::vector<OtherBody>& others = {}) {
    guard().model().chain.check_joints(target.q);
    require::finite(target.q, "the joint target");
    TrackStep out;
    const Eigen::VectorXd q0 = start(q_read, dt, out);
    probe_q_.reset();
    const RateLimits& limits = limiter_.limits();
    const Eigen::VectorXd inside = target.q.cwiseMax(limits.lower.cwiseMin(q0)).cwiseMin(limits.upper.cwiseMax(q0));
    if (inside != target.q) add(out.held, Hold::kJointLimit);
    // A goal past the window moves toward the target along the same line, as a pose goal stays in the window.
    const Eigen::VectorXd move = inside - q0;
    const double longest = move.cwiseAbs().maxCoeff();
    const double window = params_.reach.window;
    Eigen::VectorXd goal = longest > window ? Eigen::VectorXd(q0 + (window / longest) * move) : inside;
    // A joint target is out of reach when it is past the joint range.
    const bool hold = params_.on_miss == OnMiss::kHold && inside != target.q;
    if (hold) goal = goal_.value_or(q0);
    set_miss(solver_.tool_pose(target.q), goal, out);
    follow(goal, q0, q_read, dt, others, out);
    goal_ = hold ? goal : out.goal;
    return out;
  }

 private:
  // A slide row that the move misses by less than this is kept: the rest is rounding.
  static constexpr double kSlack = 1e-12;

  // The solve that tells a target out of reach from a target out of the window or near a floor: no window, no damping
  // near a singularity, and no push from a floor, as the guard keeps the arm from the floors.
  static ReachParams probe_params(ReachParams p) {
    p.window = std::numeric_limits<double>::infinity();
    p.damping_singular_value = 0.0;
    p.push_weight = 0.0;
    return p;
  }

  static RateLimits limits_of(const Guard& guard, const TrackParams& p) {
    const Chain& chain = guard.model().chain;
    for (const auto& [caps, name] : {std::pair{&p.max_speed, "max_speed"}, std::pair{&p.max_accel, "max_accel"}})
      if (caps->size() != chain.joint_count())
        throw std::invalid_argument(std::string("TrackParams.") + name + " does not have " +
                                    std::to_string(chain.joint_count()) + " joints");
    const Eigen::VectorXd margin = Eigen::VectorXd::Constant(chain.joint_count(), guard.params().joint_limit_margin);
    return {p.max_speed, p.max_accel, chain.lower_limits() + margin, chain.upper_limits() - margin, p.max_dt};
  }

  template <typename T>
  static void add(std::vector<T>& list, const T& item) {
    if (std::find(list.begin(), list.end(), item) == list.end()) list.push_back(item);
  }

  static void add_side(TrackStep& out, const std::string& side) {
    add(out.held, Hold::kSide);
    add(out.sides, side);
  }

  static void add_other(TrackStep& out, int other) {
    add(out.held, Hold::kOther);
    add(out.others, other);
  }

  static void note(const ClipResult& clip, TrackStep& out) {
    for (const std::string& side : clip.bound_sides) add_side(out, side);
    if (clip.self_bound) add(out.held, Hold::kSelf);
    for (int k : clip.others_bound) add_other(out, k);
    if (!clip.joint_limit.empty()) add(out.held, Hold::kJointLimit);
  }

  // The side or the other body that speed_scale names.
  static void note(const ScaleResult& scale, TrackStep& out) {
    if (!scale.slowest) return;
    add(out.held, Hold::kSpeed);
    const std::string& name = *scale.slowest;
    const std::string prefix = kOtherPrefix;
    if (name.compare(0, prefix.size(), prefix) == 0)
      add_other(out, std::stoi(name.substr(prefix.size())));
    else
      add_side(out, name);
  }

  // The miss as m of sqrt(dp^2 + (w dtheta)^2).
  double weighted_miss(double miss_m, double miss_rad) const {
    return std::hypot(miss_m, params_.reach.rotation_weight * miss_rad);
  }

  bool misses(double miss_m, double miss_rad) const {
    return weighted_miss(miss_m, miss_rad) > params_.reach_tolerance;
  }

  bool misses(const ReachResult& reach) const { return misses(reach.miss_m, reach.miss_rad); }

  // Runs the probe solve one tick further from where it stopped, and again from q0, as the old start can be stuck at a
  // joint limit. It keeps the nearer result. It misses the target when no joints reach it; a far target in reach is
  // found in a few ticks.
  ReachResult advance_probe(const Eigen::Isometry3d& target, const Eigen::VectorXd& q0) {
    ReachResult probe = probe_.solve(target, q0);
    if (probe_q_ && misses(probe)) {
      ReachResult resumed = probe_.solve(target, *probe_q_);
      if (weighted_miss(resumed.miss_m, resumed.miss_rad) < weighted_miss(probe.miss_m, probe.miss_rad))
        probe = std::move(resumed);
    }
    probe_q_ = probe.q;
    return probe;
  }

  void set_miss(const Eigen::Isometry3d& want, const Eigen::VectorXd& goal, TrackStep& out) const {
    const Eigen::Isometry3d at = solver_.tool_pose(goal);
    out.miss_m = (at.translation() - want.translation()).norm();
    out.miss_rad = Eigen::AngleAxisd(at.linear().transpose() * want.linear()).angle();
  }

  // The joints to start the tick from: the joints sent last, kept within the standoff of the joints read. A stall
  // drops the speed to 0.
  Eigen::VectorXd start(const Eigen::VectorXd& q_read, double dt, TrackStep& out) {
    guard().model().chain.check_joints(q_read);
    require::finite(q_read, "q_read");
    require::positive(dt, "dt");
    if (!q_ref_) reset(q_read);
    const Eigen::VectorXd band = Eigen::VectorXd::Constant(q_read.size(), params_.standoff);
    const Eigen::VectorXd q0 = q_ref_->cwiseMax(q_read - band).cwiseMin(q_read + band);
    if (q0 != *q_ref_) {
      dq_.setZero();
      add(out.held, Hold::kStall);
    }
    return q0;
  }

  // The check of a slide row: a side, a self pair or another body.
  struct Contact {
    Hold hold;
    std::string side;
    int other;
  };

  static void note(const Contact& contact, TrackStep& out) {
    if (contact.hold == Hold::kSide)
      add_side(out, contact.side);
    else if (contact.hold == Hold::kOther)
      add_other(out, contact.other);
    else
      add(out.held, contact.hold);
  }

  // The rows of `g x >= b` that keep each check within slide_band of its floor from passing the floor, to first order.
  void add_contacts(const Distances& rows, Eigen::MatrixXd& g, Eigen::VectorXd& b, std::vector<Contact>& checks) const {
    const auto row = [&](double above, const Eigen::VectorXd& gradient, Contact contact) {
      if (above >= params_.slide_band || gradient.squaredNorm() == 0) return;
      g.conservativeResize(g.rows() + 1, gradient.size());
      b.conservativeResize(b.size() + 1);
      g.row(g.rows() - 1) = gradient.transpose();
      b(b.size() - 1) = -std::max(above, 0.0);
      checks.push_back(std::move(contact));
    };
    for (const PlaneDistance& plane : rows.planes)
      row(plane.distance - plane.floor, plane.gradient, {Hold::kSide, plane.side, -1});
    for (std::size_t k = 0; k < rows.pairs.size(); ++k)
      row(rows.pairs[k].clearance - guard().self_pair_limit(static_cast<int>(k)), rows.pairs[k].gradient,
          {Hold::kSelf, {}, -1});
    for (const OtherDistance& other : rows.others)
      row(other.clearance - guard().params().other_clearance, other.gradient, {Hold::kOther, {}, other.other});
  }

  // The move nearest to `move` with g x >= b, by an active set. b <= 0, so x = 0 is always a solution.
  static Eigen::VectorXd slide(const Eigen::VectorXd& move, const Eigen::MatrixXd& g, const Eigen::VectorXd& b) {
    const int m = static_cast<int>(g.rows());
    std::vector<bool> active(m, false);
    for (int pass = 0; pass < 4 * m + 4; ++pass) {
      std::vector<int> rows;
      for (int k = 0; k < m; ++k)
        if (active[k]) rows.push_back(k);
      Eigen::VectorXd x = move, mu;
      if (!rows.empty()) {
        Eigen::MatrixXd ga(rows.size(), move.size());
        Eigen::VectorXd ba(rows.size());
        for (std::size_t r = 0; r < rows.size(); ++r) {
          ga.row(r) = g.row(rows[r]);
          ba(r) = b(rows[r]);
        }
        // x = move + ga^T mu, with ga x = ba.
        mu = (ga * ga.transpose()).completeOrthogonalDecomposition().solve(ba - ga * move);
        x = move + ga.transpose() * mu;
      }
      int drop = -1;
      for (std::size_t r = 0; r < rows.size(); ++r)
        if (mu(r) < -1e-12 && (drop < 0 || mu(r) < mu(drop))) drop = static_cast<int>(r);
      if (drop >= 0) {
        active[rows[drop]] = false;
        continue;
      }
      int add = -1;
      double worst = -kSlack;
      for (int k = 0; k < m; ++k)
        if (!active[k] && g.row(k).dot(x) - b(k) < worst) {
          worst = g.row(k).dot(x) - b(k);
          add = k;
        }
      if (add < 0) return x;
      active[add] = true;
    }
    return Eigen::VectorXd::Zero(move.size());
  }

  // The part of `move` that the joints travel before they can stop: each joint at the speed that it can reach in this
  // tick, then braking at its acceleration cap.
  Eigen::VectorXd within_horizon(const Eigen::VectorXd& move, double h) const {
    const RateLimits& l = limiter_.limits();
    double part = 1.0;
    for (Eigen::Index j = 0; j < move.size(); ++j) {
      const double v = std::min(l.max_speed(j), std::abs(dq_(j)) + l.max_accel(j) * h);
      const double travel = v * v / (2 * l.max_accel(j)) + v * h;
      if (std::abs(move(j)) > travel) part = std::min(part, travel / std::abs(move(j)));
    }
    return part < 1.0 ? Eigen::VectorXd(part * move) : move;
  }

  // The largest part of `delta` from q0 that keeps each joint within the standoff of q_read.
  double standoff_part(const Eigen::VectorXd& q0, const Eigen::VectorXd& delta, const Eigen::VectorXd& q_read) const {
    double part = 1.0;
    for (Eigen::Index j = 0; j < delta.size(); ++j) {
      const double room = delta(j) > 0 ? q_read(j) + params_.standoff - q0(j) : q0(j) - (q_read(j) - params_.standoff);
      if (std::abs(delta(j)) > room) part = std::min(part, std::max(0.0, room / std::abs(delta(j))));
    }
    return part;
  }

  void follow(const Eigen::VectorXd& goal, const Eigen::VectorXd& q0, const Eigen::VectorXd& q_read, double dt,
              const std::vector<OtherBody>& others, TrackStep& out) {
    if (misses(out.miss_m, out.miss_rad)) add(out.held, Hold::kReach);
    // The goal move does not drive a check near its floor past it, to first order, at the joints sent or read.
    Eigen::MatrixXd g(0, q0.size());
    Eigen::VectorXd b(0);
    std::vector<Contact> checks;
    add_contacts(guard().distances(q0, others), g, b, checks);
    if (q_read != q0) add_contacts(guard().distances(q_read, others), g, b, checks);
    // The clip checks the part of the move that the joints can travel before they stop. Past it, the joints can brake
    // when a later tick finds a floor.
    const double h = std::min(dt, limiter_.limits().max_dt);
    const Eigen::VectorXd wanted = goal - q0;
    const Eigen::VectorXd move = slide(wanted, g, b);
    // Each check that bends the move holds the arm, also when the slide leaves no move for the clip to stop.
    for (Eigen::Index k = 0; k < g.rows(); ++k)
      if (g.row(k).dot(wanted) - b(k) < -kSlack) note(checks[k], out);
    const ClipResult cut = guard().clip(q0, q0 + within_horizon(move, h), others);
    note(cut, out);
    out.goal = cut.fraction < 1.0 ? cut.q : Eigen::VectorXd(q0 + move);
    const RateStep ramp = limiter_.step(q0, dq_, out.goal, dt);
    if (ramp.accel_bound) add(out.held, Hold::kAccel);
    if (!ramp.joint_limit.empty()) add(out.held, Hold::kJointLimit);
    // The ramp can leave the line that the goal clip checked, so the guard checks the tick step again. One part of the
    // step keeps its direction.
    const Eigen::VectorXd delta = ramp.q - q0;
    double part = 1.0;
    if (delta.cwiseAbs().maxCoeff() > 0) {
      const ClipResult tick = guard().clip(q0, ramp.q, others);
      if (tick.fraction < 1.0) note(tick, out);
      const ScaleResult sent = guard().speed_scale(q0, delta, h, others);
      const ScaleResult read = guard().speed_scale(q_read, delta, h, others);
      const ScaleResult& slowest = read.s < sent.s ? read : sent;
      note(slowest, out);
      const double kept = standoff_part(q0, delta, q_read);
      if (kept < 1.0) add(out.held, Hold::kStall);
      part = std::min({tick.fraction, slowest.s, kept});
    }
    if (part < 1.0) {
      out.q = q0 + part * delta;
      out.dq = (out.q - q0) / h;
    } else {
      out.q = ramp.q;
      out.dq = ramp.dq;
    }
    q_ref_ = out.q;
    dq_ = out.dq;
  }

  ReachSolver solver_;
  ReachSolver probe_;
  RateLimiter limiter_;
  TrackParams params_;
  std::optional<Eigen::VectorXd> q_ref_;
  Eigen::VectorXd dq_;
  std::optional<Eigen::VectorXd> goal_;     // the goal of the last tick, which a miss holds
  std::optional<Eigen::VectorXd> probe_q_;  // where the reach probe stopped in the last tick
};

}  // namespace shared_kinematics
