// The slide of a Guard along a side: Guard::slide_step and the clip slide of SideRule::kTowardPart.
#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include "guard.hpp"

namespace shared_kinematics {

namespace slide {

// The metric of a slide is the square of the motion of the hand point, m^2. The turn of the hand
// weighs as the motion of a point this far from it, so a push on one fingertip lifts the hand and does not tilt it, m.
inline constexpr double kTurnReach = 3.0;
// A joint direction whose motion of the hand point weighs less than this, m^2/rad^2, weighs more the less it moves the
// hand, up to kIdleWeight. So a slide does not swing the elbow of a redundant arm, nor the wrist near a singular pose.
inline constexpr double kLeastWeight = 2e-3;
inline constexpr double kIdleWeight = 1.0;
// The most times that a slide meets the curve of its line. Each pass takes the rest of the error to about its square.
inline constexpr int kPasses = 8;
// A step may go toward a side this much more than allowed_speed gives, m: the rounding of the solve.
inline constexpr double kStepRounding = 1e-11;

}  // namespace slide

inline void Guard::place_hand() {
  int pads = 0;
  for (int l = 0; l < model_.chain.link_count(); ++l)
    if (model_.chain.link(l).joint >= 0) hand_link_ = l;
  for (const Body& body : model_.bodies) {
    if (body.role != Role::kPad) continue;
    if (pads == 0) hand_link_ = body.capsule.link;
    if (body.capsule.link != hand_link_) continue;
    ++pads;
    hand_point_ += (0.5 * (body.capsule.a + body.capsule.b) - hand_point_) / pads;
  }
}

// The metric of a slide at the pose in ctx. Fills `hand`.
inline NearestStep::Matrix Guard::hand_metric(const Context& ctx, HandJacobian& hand) const {
  model_.chain.point_jacobian(ctx.f, hand_link_, ctx.f[hand_link_] * hand_point_, hand);
  hand.bottomRows<3>() *= slide::kTurnReach;
  const NearestStep::Matrix motion = hand.transpose() * hand;
  const Eigen::SelfAdjointEigenSolver<NearestStep::Matrix> directions(motion);
  const NearestStep::Vector weights = directions.eigenvalues().unaryExpr([](double weight) {
    if (weight >= slide::kLeastWeight) return weight;
    return std::min(slide::kIdleWeight, slide::kLeastWeight * slide::kLeastWeight / std::max(weight, 0.0));
  });
  return directions.eigenvectors() * weights.asDiagonal() * directions.eigenvectors().transpose();
}

// How far the hand at `q` is from the hand at `target`, m, with the weights of hand_metric.
inline double Guard::hand_miss(Context& ctx, const Eigen::VectorXd& q, const Eigen::VectorXd& target) const {
  pose(ctx, q, false);
  const Eigen::Isometry3d at = ctx.f[hand_link_];
  pose(ctx, target, false);
  const Eigen::Isometry3d& wanted = ctx.f[hand_link_];
  const double turn = Eigen::AngleAxisd(at.linear().transpose() * wanted.linear()).angle();
  return std::sqrt((at * hand_point_ - wanted * hand_point_).squaredNorm() + std::pow(slide::kTurnReach * turn, 2) +
                   slide::kLeastWeight * (q - target).squaredNorm());
}

// The number of points of the line of `step` that bounds the fall between two of them to path_tolerance.
inline int Guard::line_samples(const JointsRef& step) const {
  double change = 0.0;
  for (const Eigen::VectorXd* rate : {&self_rate_, &plane_rate_, &body_rate_})
    change = std::max(change, rate->dot(step.cwiseAbs()));
  return samples_for(change);
}

// The checks that the move of `step` from `from` takes below their floors: at `points` points of the line, and with
// none there, where clip stops on it. Empty when clip lets the whole move go.
inline std::vector<Guard::Shortfall> Guard::line_shortfalls(Context& ctx, const std::vector<double>& floors,
                                                            const Eigen::VectorXd& from, const Eigen::VectorXd& step,
                                                            int points) const {
  std::vector<Shortfall> worst;
  for (int k = 0; k < static_cast<int>(floors.size()); ++k) worst.push_back({k, 0.0, 1.0});
  bool clear = true;
  const Eigen::VectorXd moved = step.cwiseAbs();
  const Near near = near_on_move(ctx, floors, from, moved);
  DueChecks checks(*this, ctx, floors, moved, near);
  const auto look_at = [&](double part) {
    if (!checks.any(part)) return;
    pose(ctx, from + part * step, params_.self_slides);
    for (int k = params_.self_slides ? 0 : static_cast<int>(model_.self.pairs.size()); k < check_count(ctx); ++k) {
      if (!checks.due(k, part)) continue;
      const double value = evaluate(ctx, k, nullptr, floors[k], near);
      checks.saw(k, part, value);
      const double by = (floors[k] - value) / part;
      if (by <= worst[k].by) continue;
      // A move from a floor can dip below it before the first point: then it must not leave toward the side.
      worst[k] = {k, by, part * points < 1.0 ? 0.0 : part};
      clear = false;
    }
  };
  for (int i = 1; i <= points; ++i) look_at(static_cast<double>(i) / points);
  if (clear) {
    const Walk line = walk(ctx, floors, from, from + step);
    if (line.stopped) {
      checks = DueChecks(*this, ctx, floors, moved, near);  // the stop is before the last point
      look_at(line.blocked);
    }
  }
  worst.erase(std::remove_if(worst.begin(), worst.end(), [](const Shortfall& at) { return !(at.by > 0.0); }),
              worst.end());
  return worst;
}

// The end of the clip slide of SideRule::kTowardPart: the move from `from` nearest to `target`, by the motion of the
// hand, whose line keeps each side and each other body at its floor. None when no such move is found.
inline std::optional<Eigen::VectorXd> Guard::hand_slide(Context& ctx, const std::vector<double>& floors,
                                                        const Eigen::VectorXd& from, const Eigen::VectorXd& target,
                                                        const Eigen::VectorXd& lowest,
                                                        const Eigen::VectorXd& highest) const {
  constexpr int kMostPoints = 64;  // of a line, before clip walks it
  constexpr double kLift = 1e-6;   // aims this far over a floor, m
  struct Row {
    Eigen::VectorXd gradient;
    double need;
  };
  const Eigen::VectorXd wish = target - from;
  const int points = std::min(kMostPoints, std::max(params_.least_samples, line_samples(wish)));
  Eigen::VectorXd step = wish, gradient;
  std::vector<Row> rows;
  HandJacobian hand;
  NearestStep nearest;
  for (int pass = 0; pass < slide::kPasses; ++pass) {
    const std::vector<Shortfall> shortfalls = line_shortfalls(ctx, floors, from, step, points);
    if (shortfalls.empty()) return from + step;
    for (const Shortfall& at : shortfalls) {
      pose(ctx, from + at.part * step, params_.self_slides);
      const double value = evaluate(ctx, at.check, &gradient);
      const double least = at.part > 0.0 ? gradient.dot(step) + (floors[at.check] - value) / at.part : 0.0;
      rows.push_back({gradient, least + kLift});
    }
    // The way from the wish to the step curves, so its middle gives the metric.
    pose(ctx, from + 0.5 * (wish + step), false);
    nearest.start(hand_metric(ctx, hand), wish);
    for (const Row& row : rows)
      if (nearest.hold(row.gradient, row.need) == NearestStep::Hold::kNoStep) return std::nullopt;
    if (hold_the_range(from, lowest, highest, nearest) == NearestStep::Hold::kNoStep) return std::nullopt;
    step = nearest.step();
  }
  return from + step;
}

// Holds each joint of the step from `from` in its range. kNoStep when no step keeps the held rows and the
// range.
inline NearestStep::Hold Guard::hold_the_range(const JointsRef& from, const Eigen::VectorXd& lowest,
                                               const Eigen::VectorXd& highest, NearestStep& nearest) const {
  NearestStep::Vector row = NearestStep::Vector::Zero(from.size());
  // A joint that comes back out of its range after another one is held is held again by the next round.
  for (int round = 0; round < from.size(); ++round) {
    bool inside = true;
    for (Eigen::Index j = 0; j < from.size(); ++j) {
      const double end = from(j) + nearest.step()(j);
      const bool below = end < lowest(j) - slide::kStepRounding, over = end > highest(j) + slide::kStepRounding;
      if (!below && !over) continue;
      inside = false;
      row(j) = below ? 1.0 : -1.0;
      const NearestStep::Hold held = nearest.hold(row, below ? lowest(j) - from(j) : from(j) - highest(j));
      row(j) = 0.0;
      if (held == NearestStep::Hold::kNoStep) return held;
    }
    if (inside) return NearestStep::Hold::kKept;
  }
  return NearestStep::Hold::kNoStep;
}

// The gradient in the joints of the distance of `at` to its side, at the pose and on the link motions in ctx.
inline void Guard::side_gradient(const Context& ctx, const SidePoint& at, Eigen::VectorXd& gradient) const {
  const Body& body = model_.bodies[at.body];
  const int link = body.capsule.link;
  const Eigen::Vector3d& n = base_planes_[at.plane].first;
  if (body.hull.rows() == 0) {
    const Segment& ends = ctx.body_seg[at.body];
    model_.chain.point_speed_along(ctx.f, link, at.point == 0 ? ends.first : ends.second, n, gradient);
    return;
  }
  // limit_corners takes the speed of a corner at the hull offset with the fastest approach.
  const Eigen::Vector3d turn = ctx.f[link].linear().transpose() * n.cross(ctx.motion[link].first);
  const auto& offsets = ctx.hull_offsets[at.body];
  const Eigen::Vector3d& offset = *std::min_element(
      offsets.begin(), offsets.end(),
      [&](const Eigen::Vector3d& a, const Eigen::Vector3d& b) { return turn.dot(a) < turn.dot(b); });
  const Eigen::Vector3d corner = ctx.f[link] * Eigen::Vector3d(body.hull.row(at.point).transpose() + offset);
  model_.chain.point_speed_along(ctx.f, link, corner, n, gradient);
}

// The point that `step` takes toward a side the most past the speed that speed_scale lets it, at the pose in ctx. None
// when it takes no point past that speed.
inline std::optional<Guard::TooFast> Guard::fastest_past(Context& ctx, const JointsRef& step, double dt) const {
  const double whole = 1.0;
  model_.chain.link_motions(ctx.f, step, ctx.motion);
  double worst = slide::kStepRounding;
  std::optional<TooFast> found;
  each_approach(ctx, step, dt, whole, [&](const SidePoint& at, double approach, double to_floor) {
    if (approach * dt <= worst) return;
    const double allowed = allowed_at(at, to_floor);
    if ((approach - allowed) * dt <= worst) return;
    worst = (approach - allowed) * dt;
    found = TooFast{at, allowed * dt};
  });
  return found;
}

// Holds the points that go toward a side too fast at the joints sent and at the joints read, one at a time, the worst
// first. kNoStep when no step keeps the held rows.
inline NearestStep::Hold Guard::hold_the_speeds(Scratch& scratch, const JointsRef& sent, bool lags, double dt) const {
  // The most rows that one tick holds, a bound for a control loop. A tick at a corner of two sides holds about 4.
  constexpr int kMostHolds = 64;
  NearestStep& nearest = scratch.nearest_;
  Context* const poses[] = {&scratch.ctx_, &scratch.read_};
  const int count = lags ? 2 : 1;
  int clear = 0;  // the poses in a row, up to the last one read, at which the step is slow enough
  for (int hold = 0, at = 0; hold < kMostHolds;) {
    if (hold_the_range(sent, scratch.lowest_, scratch.highest_, nearest) == NearestStep::Hold::kNoStep)
      return NearestStep::Hold::kNoStep;
    Context& ctx = *poses[at];
    const std::optional<TooFast> fast = fastest_past(ctx, nearest.step(), dt);
    if (!fast) {
      if (++clear == count) return NearestStep::Hold::kKept;
      at = (at + 1) % count;
      continue;
    }
    clear = 0;
    ++hold;
    side_gradient(ctx, fast->at, ctx.ga);
    if (nearest.hold(ctx.ga, -fast->room) == NearestStep::Hold::kNoStep) return NearestStep::Hold::kNoStep;
  }
  return NearestStep::Hold::kNoStep;
}

// The checks that a step of at most `farthest` rad in each joint, from the pose in ctx, can bring below their floors.
inline void Guard::find_near_checks(Context& ctx, double farthest, std::vector<NearCheck>& near) const {
  near.clear();
  for (int k = 0; k < check_count(ctx); ++k) {
    const Location at = locate(ctx, k);
    const Eigen::VectorXd& rate =
        at.kind == kSelf ? self_rate_ : at.kind == kPlane ? plane_reach_[at.body] : body_reach_[at.body];
    const double most = rate.sum() * farthest;
    const double limit = limit_of(ctx, k);
    const double value = at.kind == kOther ? evaluate(ctx, k, nullptr) : evaluate(ctx, k, nullptr, limit + most);
    const double floor = std::min(limit, value - kFloorRounding);
    if (value - floor < most) near.push_back({k, floor});
  }
}

// Holds the sides and the sliding self pairs that the line of `step` from `sent` goes below, at each point of the line,
// for a step that the caller takes `growth` times. kNoStep when no step keeps the held rows. `line` says what the points
// of the line find.
inline NearestStep::Hold Guard::hold_the_line(Scratch& scratch, const JointsRef& sent, double growth,
                                              LineFind& line) const {
  constexpr double kLift = 1e-8;  // aims this far over a floor, m, so that the next pass finds the line clear
  Context& ctx = scratch.line_;
  const NearestStep::Vector step = growth * scratch.nearest_.step();
  line = {};
  if (scratch.near_.empty()) return NearestStep::Hold::kKept;
  const int points = line_samples(step);
  for (int i = 1; i <= points; ++i) {
    const double part = static_cast<double>(i) / points;
    scratch.on_line_ = sent + part * step;
    pose(ctx, scratch.on_line_);
    for (const NearCheck& check : scratch.near_) {
      if (evaluate(ctx, check.check, nullptr, check.floor) >= check.floor) continue;
      const Location at = locate(ctx, check.check);
      if (at.kind == kOther || !slides(at)) {
        line.cut = true;
        continue;
      }
      if (at.kind == kPlane)
        line.below_side = at.index;
      else
        line.below_pair = true;
      const double value = evaluate(ctx, check.check, &scratch.gradient_);
      const double rise = (check.floor - value + kLift) / part;
      const double need = (scratch.gradient_.dot(step) + rise) / growth;
      if (scratch.nearest_.hold(scratch.gradient_, need) == NearestStep::Hold::kNoStep)
        return NearestStep::Hold::kNoStep;
    }
  }
  return NearestStep::Hold::kKept;
}

// The part of the step from `sent` before the first check in `near` falls below its floor.
inline double Guard::clear_part(Scratch& scratch, const JointsRef& sent, const JointsRef& step) const {
  Context& ctx = scratch.line_;
  const auto clear = [&](double part) {
    scratch.on_line_ = sent + part * step;
    pose(ctx, scratch.on_line_);
    return std::all_of(scratch.near_.begin(), scratch.near_.end(), [&](const NearCheck& check) {
      return evaluate(ctx, check.check, nullptr, check.floor) >= check.floor;
    });
  };
  if (scratch.near_.empty()) return 1.0;
  const int points = line_samples(step);
  for (int i = 1; i <= points; ++i) {
    if (clear(static_cast<double>(i) / points)) continue;
    double safe = static_cast<double>(i - 1) / points, blocked = static_cast<double>(i) / points;
    for (int b = 0; b < params_.bisections; ++b) {
      const double mid = 0.5 * (safe + blocked);
      (clear(mid) ? safe : blocked) = mid;
    }
    return safe;
  }
  return 1.0;
}

inline void Guard::slide_step(const JointsRef& sent, const JointsRef& read, const JointsRef& next, double dt,
                              Scratch& scratch, SideStep& out, const std::vector<OtherBody>& others,
                              const Opening& opening, const StepBounds* bounds) const {
  for (const JointsRef* q : {&sent, &read, &next}) model_.chain.check_joints(*q);
  require::positive(dt, "dt");
  if (sent.size() > kMostStepJoints)
    throw std::invalid_argument("slide_step takes at most " + std::to_string(kMostStepJoints) + " joints");
  // The first call sizes the storage of each branch, also when its step is 0 or free, so that no later call takes heap
  // memory.
  for (Eigen::VectorXd* v : {&scratch.lowest_, &scratch.highest_, &scratch.gradient_, &scratch.on_line_})
    v->resize(sent.size());
  scratch.hand_.resize(6, sent.size());
  for (Context* ctx : {&scratch.ctx_, &scratch.read_, &scratch.line_}) context(sized(*ctx), others, opening);
  scratch.near_.reserve(check_count(scratch.ctx_));
  range_from(sent, joint_lower_, joint_upper_, scratch.lowest_, scratch.highest_);
  if (bounds) {
    model_.chain.check_joints(bounds->least);
    model_.chain.check_joints(bounds->most);
    scratch.lowest_ = scratch.lowest_.cwiseMax((sent + bounds->least).cwiseMin(sent).cwiseMin(next));
    scratch.highest_ = scratch.highest_.cwiseMin((sent + bounds->most).cwiseMax(sent).cwiseMax(next));
  }
  out.q = next.cwiseMax(scratch.lowest_).cwiseMin(scratch.highest_);
  out.slowest.reset();
  out.slid = false;
  out.part = 1.0;
  const double farthest = (out.q - sent).cwiseAbs().maxCoeff();
  if (!(farthest > 0.0)) return;
  const NearestStep::Vector wish = out.q - sent;

  const bool lags = read != sent;
  Context& at_sent = scratch.ctx_;
  Context* const poses[] = {&at_sent, &scratch.read_};
  const int pose_count = lags ? 2 : 1;
  pose(at_sent, sent);
  if (lags) pose(scratch.read_, read, false);
  find_near_checks(at_sent, farthest, scratch.near_);
  ScaleBound whole;
  for (int i = 0; i < pose_count; ++i) {
    model_.chain.link_motions(poses[i]->f, wish, poses[i]->motion);
    slow_near_sides(*poses[i], wish, dt, whole);
  }

  NearestStep& nearest = scratch.nearest_;
  const bool free = whole.s == 1.0 && scratch.near_.empty();
  if (!free) nearest.start(hand_metric(at_sent, scratch.hand_), wish);
  const auto growth = [&] { return std::min(1.0, farthest / nearest.step().cwiseAbs().maxCoeff()); };
  // True once a pass finds the line of a step that keeps the speeds and the range clear of each side.
  bool solved = free;
  LineFind line;
  for (int pass = 0; pass < slide::kPasses && !solved; ++pass) {
    if (out.slid || whole.s < 1.0) {
      out.slid = true;
      if (hold_the_speeds(scratch, sent, lags, dt) == NearestStep::Hold::kNoStep) break;
    }
    const NearestStep::Hold held = hold_the_line(scratch, sent, growth(), line);
    solved = !line.below();
    if (solved) break;
    out.slid = true;
    if (!whole.slowest && line.below_side) whole.slowest = Slowest{Slowest::Kind::kSide, *line.below_side};
    if (held == NearestStep::Hold::kNoStep) break;
  }

  // With no such step, the wish slows as a whole: speed_scale keeps each speed, and the cut on the line each floor.
  out.slid = out.slid && solved;
  out.slowest = whole.slowest;
  out.part = out.slid ? growth() : whole.s;
  NearestStep::Vector step = out.slid ? nearest.step() : wish;
  step *= out.part;
  if (!solved || line.below() || line.cut) {
    const double clear = clear_part(scratch, sent, step);
    out.part *= clear;
    step *= clear;
  }
  if (!others.empty()) {
    ScaleBound bodies;
    for (int i = 0; i < pose_count; ++i) {
      model_.chain.link_motions(poses[i]->f, step, poses[i]->motion);
      slow_near_others(*poses[i], step, dt, bodies);
    }
    out.part *= bodies.s;
    step *= bodies.s;
    if (bodies.slowest) out.slowest = bodies.slowest;
  }
  if (out.slid || out.part < 1.0) out.q = sent + step;
}

}  // namespace shared_kinematics
