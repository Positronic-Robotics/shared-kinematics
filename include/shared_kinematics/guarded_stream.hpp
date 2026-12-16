#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "guard.hpp"
#include "joint_stream.hpp"

namespace shared_kinematics {

// kEnforce aims at the goal and sends the step as the guard cuts them. kReport runs the same checks and reports their
// cuts, but aims at the goal and sends the step of the stream uncut: for a move that must end where it aims.
enum class GuardUse { kEnforce, kReport };

struct StreamTick {
  RateStep step;          // the joints to send, their speeds and the time that the step counts
  ClipResult goal_clip;   // the guard clip of the goal move, as far as the joints can travel before they stop
  bool goal_cut = false;  // the guard or the joint range moves the goal, so the stream does not rest on it
  bool step_cut = false;  // the guard cut the step of the stream on its line, or slowed it near a side or a body
};

// A JointStream that the guard checks on each tick. No step passes a guard cut; a cut step can pass the acceleration
// cap of the stream.
class GuardedStream {
 public:
  GuardedStream(JointStream stream, Guard guard) : stream_(std::move(stream)), guard_(std::move(guard)) {
    const int n = guard_.model().chain.joint_count();
    if (stream_.limiter().joint_count() != n)
      throw std::invalid_argument("the stream does not have the " + std::to_string(n) + " joints of the guard");
  }

  JointStream& stream() { return stream_; }
  const JointStream& stream() const { return stream_; }
  const Guard& guard() const { return guard_; }

  // One step toward `goal` at the time `now`. `q_read` is the joints that the arm reads, and `others` the bodies of
  // the other arms.
  StreamTick tick(const Eigen::VectorXd& goal, const Eigen::VectorXd& q_read, double now,
                  const std::vector<OtherBody>& others = {}, GuardUse use = GuardUse::kEnforce) {
    if (!stream_.started()) throw std::logic_error("tick needs a reset of the stream before it");
    guard_.model().chain.check_joints(q_read);
    const RateLimiter& limiter = stream_.limiter();
    const Eigen::VectorXd sent = stream_.sent();
    const Eigen::VectorXd inside = limiter.goal_within_range(sent, goal);
    // A clip of the whole move to a far goal is too slow for a tick. A later tick checks the rest of the move.
    const Eigen::VectorXd reach = sent + limiter.within_stop(inside - sent, stream_.speeds(), limiter.limits().max_dt);
    StreamTick out;
    out.goal_clip = guard_.clip(sent, reach, others);
    const bool clipped = out.goal_clip.q != reach;
    out.goal_cut = clipped || inside != goal;
    const bool enforce = use == GuardUse::kEnforce;
    out.step = stream_.step(enforce && clipped ? out.goal_clip.q : goal, now);
    if (out.step.q == sent) return out;
    // The stream can leave the line that the goal clip checked, so the guard checks the step too. A cut keeps one part
    // of the step, so the step stays on its line and each joint within its speed cap.
    const Eigen::VectorXd delta = out.step.q - sent;
    const double h = out.step.dt;
    const double in_range = guard_.range_part(sent, out.step.q);
    const Eigen::VectorXd end = in_range < 1.0 ? Eigen::VectorXd(sent + in_range * delta) : out.step.q;
    const double part = std::min({in_range * guard_.clip(sent, end, others).fraction,
                                  guard_.speed_scale(sent, delta, h, others).s,
                                  guard_.speed_scale(q_read, delta, h, others).s});
    out.step_cut = part < 1.0;
    if (out.step_cut && enforce) {
      out.step.q = sent + part * delta;
      out.step.dq = part * delta / h;
      stream_.commit(out.step.q);
    }
    return out;
  }

 private:
  JointStream stream_;
  Guard guard_;
};

}  // namespace shared_kinematics
