#pragma once

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "guard.hpp"
#include "joint_stream.hpp"
#include "obstacle_check.hpp"

namespace shared_kinematics {

// kEnforce aims at the goal and sends the step as the checks cut them. kReport runs the same checks and reports their
// cuts, but aims at the goal and sends the step of the stream uncut: for a move that must end where it aims.
enum class GuardUse { kEnforce, kReport };

struct StreamTick {
  RateStep step;              // the joints to send, their speeds and the time that the step counts
  Eigen::VectorXd goal;       // the goal that the stream steps toward: with kEnforce, the clip of a cut goal
  ClipResult goal_clip;       // the guard clip of the goal move, as far as the joints can travel before they stop
  ClipResult step_clip;       // the guard clip of the step, inside the joint range of the guard
  ScaleResult step_scale;     // the lower speed_scale of the step, at the joints sent or at the joints read
  bool goal_cut = false;      // the guard or the goal range moves the goal, so the stream does not rest on it
  bool obstacle_cut = false;  // the obstacle check moved the step to keep the arm clear of a box
  bool step_cut = false;      // the guard cut the step or slowed it, on its line or in a slide along a side
};

// The boxes that each step keeps the arm clear of. A point moves toward a box at most `approach_rate` times its gap,
// per second.
struct StreamObstacles {
  ObstacleCheck check;
  double approach_rate;  // 1/s
};

// A JointStream that the guard checks on each tick, when there is a guard, and the obstacle check, when there are
// obstacles. No step passes a guard cut; a cut step can stop a joint sharper than the acceleration cap of the stream.
class GuardedStream {
 public:
  GuardedStream(JointStream stream, std::optional<Guard> guard,
                std::optional<StreamObstacles> obstacles = std::nullopt)
      : stream_(std::move(stream)), guard_(std::move(guard)), obstacles_(std::move(obstacles)) {
    const int n = stream_.limiter().joint_count();
    if (guard_ && guard_->model().chain.joint_count() != n)
      throw std::invalid_argument("the stream does not have the " +
                                  std::to_string(guard_->model().chain.joint_count()) + " joints of the guard");
    if (obstacles_) {
      if (obstacles_->check.joint_count() != n)
        throw std::invalid_argument("the obstacle check does not have the " + std::to_string(n) +
                                    " joints of the stream");
      require::positive(obstacles_->approach_rate, "the approach_rate");
    }
  }

  JointStream& stream() { return stream_; }
  const JointStream& stream() const { return stream_; }
  const std::optional<Guard>& guard() const { return guard_; }

  // One step toward `goal` at the time `now`. `q_read` is the joints that the arm reads, and `others` the bodies of
  // the other arms, which only a guard checks. With kEnforce, the step meets the invariants of README "The guarded
  // stream" all at once.
  StreamTick tick(const Eigen::VectorXd& goal, const Eigen::VectorXd& q_read, double now,
                  const std::vector<OtherBody>& others = {}, GuardUse use = GuardUse::kEnforce) {
    if (!stream_.started()) throw std::logic_error("tick needs a reset of the stream before it");
    if (!guard_ && !others.empty()) throw std::invalid_argument("others need a guard, and the stream has none");
    const RateLimiter& limiter = stream_.limiter();
    if (q_read.size() != limiter.joint_count())
      throw std::invalid_argument("q_read does not have " + std::to_string(limiter.joint_count()) + " joints");
    require::finite(q_read, "q_read");
    const Eigen::VectorXd sent = stream_.sent();
    const Eigen::VectorXd inside = limiter.goal_within_range(sent, goal);
    // A clip of the whole move to a far goal is too slow for a tick. A later tick checks the rest of the move.
    const double max_dt = limiter.limits().caps.max_dt;
    const Eigen::VectorXd reach = sent + limiter.within_stop(inside - sent, stream_.speeds(), max_dt);
    StreamTick out;
    out.goal_clip.q = reach;
    if (guard_) out.goal_clip = guard_->clip(sent, reach, others);
    const bool clipped = out.goal_clip.q != reach;
    out.goal_cut = clipped || inside != goal;
    const bool enforce = use == GuardUse::kEnforce;
    const StepBounds bounds = stream_.step_bounds(now);
    out.goal = enforce && clipped ? out.goal_clip.q : goal;
    // A copy: `q_read` can be the joints that the stream keeps, which its step changes.
    const Eigen::VectorXd read = q_read;
    out.step = stream_.step(out.goal, now);
    if (out.step.q == sent) return out;
    const double h = out.step.dt;
    Eigen::VectorXd checked = out.step.q;
    if (obstacles_) {
      const Eigen::VectorXd step = out.step.q - sent;
      // The stream step is inside the bounds up to a rounding; clear_step needs it inside.
      const Eigen::VectorXd clear = obstacles_->check.clear_step(sent, read, step, obstacles_->approach_rate * h,
                                                                bounds.least.cwiseMin(step),
                                                                bounds.most.cwiseMax(step), false);
      out.obstacle_cut = clear != step;
      if (out.obstacle_cut && enforce) checked = sent + clear;
    }
    out.step_clip.q = checked;
    const Eigen::VectorXd kept = guard_ ? guard_cut(sent, read, checked, h, others, enforce, bounds, out) : checked;
    if (enforce && kept != out.step.q) {
      out.step.q = kept;
      out.step.dq = (kept - sent) / h;
      stream_.commit(kept);
    }
    return out;
  }

 private:
  // The guard stage of a tick: the joints to send from `sent` for the step to `checked`, which the stream and the
  // obstacle stage gave. The step of a slide stays inside `bounds`. Fills the guard fields of `out`.
  Eigen::VectorXd guard_cut(const Eigen::VectorXd& sent, const Eigen::VectorXd& read, const Eigen::VectorXd& checked,
                            double h, const std::vector<OtherBody>& others, bool enforce, const StepBounds& bounds,
                            StreamTick& out) {
    const Guard& guard = *guard_;
    // The stream can leave the line that the goal clip checked, so the guard checks the step too.
    const Eigen::VectorXd delta = checked - sent;
    const double in_range = guard.range_part(sent, checked);
    const Eigen::VectorXd end = in_range < 1.0 ? Eigen::VectorXd(sent + in_range * delta) : checked;
    out.step_clip = guard.clip(sent, end, others);
    ScaleResult at_sent = guard.speed_scale(sent, delta, h, others);
    ScaleResult at_read = guard.speed_scale(read, delta, h, others);
    out.step_scale = at_read.s < at_sent.s ? std::move(at_read) : std::move(at_sent);
    const double part = std::min(in_range * out.step_clip.fraction, out.step_scale.s);
    out.step_cut = part < 1.0;
    if (!out.step_cut) return checked;
    // One part of the step stays on its line and keeps each joint within its speed cap. A slide leaves the line.
    const Eigen::VectorXd cut = guard.params().side_rule == SideRule::kWholeStep
                                    ? Eigen::VectorXd(part * delta)
                                    : guard.slide_step(sent, read, checked, h, others, {}, &bounds).q - sent;
    if (!(enforce && obstacles_)) return sent + cut;
    // The obstacle check has not seen a slid step, and the pose of a part of a clear step can curve into a clearance.
    // With its range pinned to the cut step, the check keeps that step or shrinks it toward rest.
    return sent + obstacles_->check.clear_step(sent, read, cut, obstacles_->approach_rate * h, cut, cut, false);
  }

  JointStream stream_;
  std::optional<Guard> guard_;
  std::optional<StreamObstacles> obstacles_;
};

}  // namespace shared_kinematics
