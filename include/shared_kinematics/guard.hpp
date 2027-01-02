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

#include "chain.hpp"
#include "checks.hpp"
#include "geometry.hpp"
#include "model.hpp"
#include "nearest_step.hpp"
#include "rate_limiter.hpp"

namespace shared_kinematics {

// A `surface` side is a real desk or wall; a `virtual` side is a line that an operator sets.
enum class SideKind { kSurface, kVirtual };

// One side of the box in the rig frame. A point x is inside when n . x + d >= 0.
// An allowance is how far past the side a part may go; a negative allowance keeps the part inside by a margin.
struct Plane {
  std::string name;
  SideKind kind = SideKind::kSurface;
  Eigen::Vector3d n = Eigen::Vector3d::UnitZ();
  double d = 0.0;
  double pad_allowance = 0.0;
  double rigid_allowance = 0.0;
};

// What a side takes from a move that goes toward it.
enum class SideRule {
  // A step slows as a whole, so it keeps its direction and stops at the side. A clip slides once, by the least change
  // of the joints.
  kWholeStep,
  // Only the part toward the side goes, by the least motion of the hand: the hand keeps its motion along the side. For
  // an arm of at most kMostStepJoints joints.
  kTowardPart,
};

struct GuardParams {
  // How far below its floor a check may fall between two checked points of a move, m.
  double path_tolerance = 0.001;
  int least_samples = 16;
  int bisections = 8;
  // Near a floor, a part moves toward it at most this gain times its distance to the floor, 1/s.
  double approach_gain = 2.0;
  // A pad meets the top of a side that it may pass at most at this speed, m/s.
  double touch_speed = 0.05;
  // The least clearance to another body, m.
  double other_clearance = 0.05;
  // The most that a part moves between two capsule sets of a swept move, m.
  double swept_spacing = 0.01;
  int max_swept_samples = 64;
  // The least clearance of a gripper self pair, m. The other self pairs keep their own clearance or
  // SelfCollision::clearance.
  double gripper_clearance = 0.01;
  // Clip keeps a target this far inside each joint limit, rad.
  double joint_limit_margin = 0.0;
  // What a side takes from a move in clip and in GuardedStream. slide_step always takes only the part toward the side.
  SideRule side_rule = SideRule::kWholeStep;
  // Whether a self pair turns a move along its limit, as a side does. Off, it stops the move there.
  bool self_slides = false;
};

// A capsule in the rig frame, for example a part of the other arm.
struct WorldCapsule {
  Eigen::Vector3d a = Eigen::Vector3d::Zero();
  Eigen::Vector3d b = Eigen::Vector3d::Zero();
  double radius = 0.0;
};

// The capsules of one other body, or the capsules that one committed move of it sweeps.
using OtherBody = std::vector<WorldCapsule>;

// The gripper opening over a call, from 0 (closed) to 1 (open): a part with hull offsets meets a side at its lowest
// corner over the openings between `start` and `end`. A gripper move gives the opening at each end of it. The default
// holds every opening.
struct Opening {
  double start = 0.0;
  double end = 1.0;

  Opening() = default;
  Opening(double at) : start(at), end(at) {}  // one opening
  Opening(double start_, double end_) : start(start_), end(end_) {}
};

struct ClipResult {
  Eigen::VectorXd q;                     // the committed target
  double fraction = 1.0;                 // the part of the straight move that the first walk keeps
  std::vector<std::string> bound_sides;  // the sides that stopped the move
  bool self_bound = false;               // a self pair stopped the move
  std::vector<int> others_bound;         // the other bodies that stopped the move
  bool slid = false;                     // the target slid along the binding checks
  std::vector<int> joint_limit;          // the joints whose target clip moved inside the joint range
};

// ScaleResult::slowest names another body as this prefix and its index.
inline constexpr const char* kOtherPrefix = "other:";

struct ScaleResult {
  double s = 1.0;
  std::optional<std::string> slowest;  // the side, or "other:<index>", that set s; none when s is 1
};

// What set the factor of a speed_scale: side `index` of Guard::planes(), or other body `index`.
struct Slowest {
  enum class Kind { kSide, kOther };
  Kind kind = Kind::kSide;
  int index = 0;
};

// The speed_scale of a Guard::Scratch call. It names what set s by index, so it holds no string.
struct ScaleBound {
  double s = 1.0;
  std::optional<Slowest> slowest;  // none when s is 1
};

// The step of a Guard::slide_step.
struct SideStep {
  Eigen::VectorXd q;               // the joints after the step
  std::optional<Slowest> slowest;  // the side or the other body that takes the most of the step; none for neither
  // A side, or a self pair with self_slides, took the part toward it out of the step. False with a side in `slowest`
  // when no step keeps every bound: then the step slows as a whole, as with speed_scale.
  bool slid = false;
  double part = 1.0;  // the part that the step keeps on its line at a self pair, another body or its fastest joint
};

struct PlaneDistance {
  std::string side;
  std::string body;
  double distance;  // m past the side is negative
  double floor;     // the least distance that the box allows
  Eigen::VectorXd gradient;
};

struct PairDistance {
  std::string pair;
  double clearance;
  Eigen::VectorXd gradient;
};

struct OtherDistance {
  int other;
  std::string body;
  double clearance;
  Eigen::VectorXd gradient;
};

struct Distances {
  std::vector<PlaneDistance> planes;
  std::vector<PairDistance> pairs;
  std::vector<OtherDistance> others;
};

// The box and clearance guard of one arm.
class Guard {
 public:
  // The work storage of the calls that take a Scratch. The Guard keeps none, so one Guard serves many threads.
  // After the first call with a guard, a call with that guard takes no heap memory; the first slide_step sizes storage
  // of its own. A Scratch that moves to a guard with another joint count takes heap memory again on that call.
  class Scratch;

  explicit Guard(ArmModel model, std::vector<Plane> planes = {}, GuardParams params = {})
      : model_(std::move(model)), planes_(std::move(planes)), params_(params) {
    model_.validate();
    require::positive(params_.path_tolerance, "GuardParams.path_tolerance");
    require::at_least(params_.least_samples, 1, "GuardParams.least_samples");
    require::at_least(params_.bisections, 0, "GuardParams.bisections");
    require::nonnegative(params_.approach_gain, "GuardParams.approach_gain");
    require::nonnegative(params_.touch_speed, "GuardParams.touch_speed");
    require::nonnegative(params_.other_clearance, "GuardParams.other_clearance");
    require::positive(params_.swept_spacing, "GuardParams.swept_spacing");
    require::at_least(params_.max_swept_samples, 1, "GuardParams.max_swept_samples");
    require::nonnegative(params_.gripper_clearance, "GuardParams.gripper_clearance");
    require::nonnegative(params_.joint_limit_margin, "GuardParams.joint_limit_margin");
    const double margin = params_.joint_limit_margin;
    const Chain& chain = model_.chain;
    for (int j = 0; j < chain.joint_count(); ++j)
      if (!(chain.lower_limits()(j) + margin <= chain.upper_limits()(j) - margin))
        throw std::invalid_argument("GuardParams.joint_limit_margin leaves no range for joint " + std::to_string(j));
    joint_lower_ = (chain.lower_limits().array() + margin).matrix();
    joint_upper_ = (chain.upper_limits().array() - margin).matrix();
    const Eigen::Isometry3d& base_in_rig = model_.base_pose;
    for (Plane& plane : planes_) {
      const double norm = require::direction(plane.n, "the normal n of side " + plane.name);
      require::finite(plane.d, "the offset d of side " + plane.name);
      // An allowance keeps its sign: a negative one is a margin inside the side.
      require::finite(plane.pad_allowance, "the pad_allowance of side " + plane.name);
      require::finite(plane.rigid_allowance, "the rigid_allowance of side " + plane.name);
      plane.n /= norm;
      plane.d /= norm;
      // n . (R x + t) + d = (R^T n) . x + (n . t + d)
      base_planes_.push_back(
          {base_in_rig.linear().transpose() * plane.n, plane.n.dot(base_in_rig.translation()) + plane.d});
    }
    if (params_.side_rule == SideRule::kTowardPart && model_.chain.joint_count() > kMostStepJoints)
      throw std::invalid_argument("the side rule kTowardPart takes at most " + std::to_string(kMostStepJoints) +
                                  " joints");
    place_hand();
    const int nj = model_.chain.joint_count();
    for (std::size_t i = 0; i < model_.bodies.size(); ++i)
      if (model_.bodies[i].in_planes) plane_bodies_.push_back(static_cast<int>(i));
    body_reach_.assign(model_.bodies.size(), Eigen::VectorXd::Zero(nj));
    plane_reach_.assign(model_.bodies.size(), Eigen::VectorXd::Zero(nj));
    plane_rate_ = Eigen::VectorXd::Zero(nj);
    body_rate_ = Eigen::VectorXd::Zero(nj);
    for (std::size_t i = 0; i < model_.bodies.size(); ++i) {
      const Body& body = model_.bodies[i];
      const Capsule& c = body.capsule;
      const double reach = std::max(c.a.norm(), c.b.norm());
      model_.chain.reach_bounds(c.link, reach, model_.chain.moving_joints(c.link), body_reach_[i]);
      body_rate_ = body_rate_.cwiseMax(body_reach_[i]);
      // A side meets a hull at a corner, which can be farther from the link origin than the capsule ends.
      double corner_reach = 0.0;
      for_each_hull_offset(body, [&](const Eigen::Vector3d& offset) {
        for (Eigen::Index k = 0; k < body.hull.rows(); ++k)
          corner_reach = std::max(corner_reach, (body.hull.row(k).transpose() + offset).norm());
      });
      model_.chain.reach_bounds(c.link, std::max(reach, corner_reach), model_.chain.moving_joints(c.link),
                                plane_reach_[i]);
      if (body.in_planes) plane_rate_ = plane_rate_.cwiseMax(plane_reach_[i]);
    }
    self_rate_ = Eigen::VectorXd::Zero(nj);
    for (const SelfPair& pair : model_.self.pairs) {
      double excess = 0.0;
      for (int i : pair.a)
        for (int j : pair.b) {
          const Capsule &a = model_.self.capsules[i], &b = model_.self.capsules[j];
          add_self_rate(b, a);
          add_self_rate(a, b);
          excess = std::max(excess, closest_points_excess((a.b - a.a).norm(), (b.b - b.a).norm(), pair.parallel));
        }
      self_excess_.push_back(excess);
    }
  }

  const ArmModel& model() const { return model_; }
  const std::vector<Plane>& planes() const { return planes_; }
  const GuardParams& params() const { return params_; }
  // The joint range of clip: joint_limit_margin inside the limits of the chain.
  const Eigen::VectorXd& joint_lower() const { return joint_lower_; }
  const Eigen::VectorXd& joint_upper() const { return joint_upper_; }

  // For each joint, the most that a self-pair clearance changes per radian of that joint.
  const Eigen::VectorXd& self_rate_bounds() const { return self_rate_; }
  // For each joint, the most that a plane distance changes per radian of that joint.
  const Eigen::VectorXd& plane_rate_bounds() const { return plane_rate_; }

  // The clearance limit of self pair `pair`: gripper_clearance for a gripper pair, else the pair's own clearance,
  // else the clearance of the self-collision model. clip keeps the pair at this limit, or at its clearance at q_from
  // when that is lower.
  // It takes no heap memory.
  double self_pair_limit(int pair) const {
    require::index(pair, static_cast<int>(model_.self.pairs.size()), "the self pair index");
    const SelfPair& p = model_.self.pairs[pair];
    return p.gripper ? params_.gripper_clearance : p.clearance.value_or(model_.self.clearance);
  }

  // The target is q_to with each joint kept joint_limit_margin inside its limits, or at its value at q_from when
  // q_from is past that. The result is the point of the straight joint move from q_from to the target farthest
  // along it whose path keeps each check at its floor. The floor of a check is its limit, or its value at q_from
  // less kFloorRounding when that is less. When a side, another body or a self pair with self_slides stops the move,
  // one slide drops the rest of the move along the binding checks and walks again.
  ClipResult clip(const Eigen::VectorXd& q_from, const Eigen::VectorXd& q_to,
                  const std::vector<OtherBody>& others = {}, const Opening& opening = {}) const {
    model_.chain.check_joints(q_from);
    model_.chain.check_joints(q_to);
    ClipResult result;
    Eigen::VectorXd lowest, highest;
    joint_range_from(q_from, lowest, highest);
    const Eigen::VectorXd target = q_to.cwiseMax(lowest).cwiseMin(highest);
    for (int j = 0; j < target.size(); ++j)
      if (target(j) != q_to(j)) result.joint_limit.push_back(j);
    Context ctx;
    context(ctx, others, opening);
    result.q = target;
    if (check_count(ctx) == 0) return result;
    const std::vector<double> floors = floors_at(ctx, q_from);
    const Walk first = walk(ctx, floors, q_from, target);
    if (!first.stopped) return result;
    const Eigen::VectorXd stop = q_from + first.safe * (target - q_from);
    result.q = stop;
    result.fraction = first.safe;
    const std::vector<int> binding = failing(ctx, floors, q_from + first.blocked * (target - q_from));
    note_binding(ctx, binding, result);
    const bool slide =
        std::any_of(binding.begin(), binding.end(), [&](int k) { return slides(locate(ctx, k)); });
    if (!slide) return result;
    if (params_.side_rule == SideRule::kTowardPart)
      take_slide(ctx, floors, q_from, hand_slide(ctx, floors, q_from, target, lowest, highest), target, result);
    // Each slide keeps every floor, so the one by the joints is safe where the hand has no nearer move.
    if (!result.slid)
      take_slide(ctx, floors, q_from, joint_slide(ctx, binding, stop, target, lowest, highest), target, result);
    return result;
  }

  // The part in [0, 1] of the straight joint move from q_from to q_to that stays in the joint range of clip.
  double range_part(const Eigen::VectorXd& q_from, const Eigen::VectorXd& q_to) const {
    model_.chain.check_joints(q_from);
    model_.chain.check_joints(q_to);
    Eigen::VectorXd lowest, highest;
    joint_range_from(q_from, lowest, highest);
    double part = 1.0;
    for (Eigen::Index j = 0; j < q_to.size(); ++j) {
      if (q_to(j) > highest(j)) part = std::min(part, (highest(j) - q_from(j)) / (q_to(j) - q_from(j)));
      if (q_to(j) < lowest(j)) part = std::min(part, (lowest(j) - q_from(j)) / (q_to(j) - q_from(j)));
    }
    return part;
  }

  // One factor in [0, 1] on the joint step dq_step of a tick of dt seconds. Near a floor, each part moves toward
  // it at most approach_gain times its distance to the floor. A pad that may pass a side meets the side at most at
  // touch_speed, and slows linearly to 0 at its floor. The floor of an other-body check is the floor that clip
  // uses: other_clearance, or the least clearance of the part to that body when that is less.
  ScaleResult speed_scale(const Eigen::VectorXd& q, const Eigen::VectorXd& dq_step, double dt,
                          const std::vector<OtherBody>& others = {}, const Opening& opening = {}) const {
    Scratch scratch;
    const ScaleBound bound = speed_scale(q, dq_step, dt, scratch, others, opening);
    ScaleResult result{bound.s, std::nullopt};
    if (bound.slowest) result.slowest = name_of(*bound.slowest);
    return result;
  }

  // The name of `slowest` in a ScaleResult: the side, or kOtherPrefix and the index of the other body.
  std::string name_of(const Slowest& slowest) const {
    if (slowest.kind == Slowest::Kind::kOther) return kOtherPrefix + std::to_string(slowest.index);
    return planes_.at(slowest.index).name;
  }

  // speed_scale in the storage of `scratch`.
  ScaleBound speed_scale(const JointsRef& q, const JointsRef& dq_step, double dt, Scratch& scratch,
                         const std::vector<OtherBody>& others = {}, const Opening& opening = {}) const {
    model_.chain.check_joints(q);
    model_.chain.check_joints(dq_step);
    require::positive(dt, "dt");
    ScaleBound result;
    if (planes_.empty() && others.empty()) return result;
    Context& ctx = sized(scratch);
    context(ctx, others, opening);
    pose(ctx, q, false);
    model_.chain.link_motions(ctx.f, dq_step, ctx.motion);
    slow_near_sides(ctx, dq_step, dt, result);
    slow_near_others(ctx, dq_step, dt, result);
    return result;
  }

  // The step of a tick of dt seconds from the joints `sent` toward `next`, for the joints `read` of the arm: `next`
  // with each joint in the joint range of clip, less only the part of the step that goes toward a side faster than
  // speed_scale lets it, at `sent` and at `read`. So an arm at a side goes on along it. Over the straight step no part
  // falls below its floor of clip, by more than path_tolerance between two checked points. The part that goes is the
  // least motion of the hand, so a step straight into a side leaves no motion along it. No joint turns farther than the
  // farthest joint of the whole step. A slide gives a joint motion of another, so with `bounds`, the step_bounds of a
  // RateLimiter, each joint also turns between its bound and rest, or as far as the step to `next` turns it. With none,
  // the caller applies its joint speed caps again. A self pair and another body cut the step on its line. A step that
  // nothing cuts comes back bit for bit. The arm has at most kMostStepJoints joints.
  void slide_step(const JointsRef& sent, const JointsRef& read, const JointsRef& next, double dt, Scratch& scratch,
                  SideStep& out, const std::vector<OtherBody>& others = {}, const Opening& opening = {},
                  const StepBounds* bounds = nullptr) const;

  // slide_step with its own storage.
  SideStep slide_step(const JointsRef& sent, const JointsRef& read, const JointsRef& next, double dt,
                      const std::vector<OtherBody>& others = {}, const Opening& opening = {},
                      const StepBounds* bounds = nullptr) const {
    Scratch scratch;
    SideStep out;
    slide_step(sent, read, next, dt, scratch, out, others, opening, bounds);
    return out;
  }

  // Each plane distance of each bounded part, each self-pair clearance, and each clearance to another body, with
  // its gradient in the joints.
  Distances distances(const Eigen::VectorXd& q, const std::vector<OtherBody>& others = {},
                      const Opening& opening = {}) const {
    Scratch scratch;
    Distances out;
    distances(q, scratch, out, others, opening);
    return out;
  }

  // distances into `out`, in the storage of `scratch`.
  void distances(const JointsRef& q, Scratch& scratch, Distances& out, const std::vector<OtherBody>& others = {},
                 const Opening& opening = {}) const {
    model_.chain.check_joints(q);
    Context& ctx = sized(scratch);
    context(ctx, others, opening);
    pose(ctx, q);
    const int pairs = static_cast<int>(model_.self.pairs.size());
    const int in_planes = static_cast<int>(planes_.size() * plane_bodies_.size());
    resize_keeping(out.pairs, pairs, scratch.spare_pairs_);
    resize_keeping(out.planes, in_planes, scratch.spare_planes_);
    resize_keeping(out.others, check_count(ctx) - pairs - in_planes, scratch.spare_others_);
    for (int k = 0; k < check_count(ctx); ++k) {
      const Location at = locate(ctx, k);
      if (at.kind == kSelf) {
        PairDistance& row = out.pairs[k];
        row.pair = model_.self.pairs[at.index].name;
        row.clearance = evaluate(ctx, k, &row.gradient);
      } else if (at.kind == kPlane) {
        const Body& b = model_.bodies[at.body];
        PlaneDistance& row = out.planes[k - pairs];
        row.side = planes_[at.index].name;
        row.body = b.capsule.name;
        row.distance = evaluate(ctx, k, &row.gradient);
        row.floor = -allowance_of(planes_[at.index], b.role);
      } else {
        OtherDistance& row = out.others[k - pairs - in_planes];
        row.other = at.index;
        row.body = model_.bodies[at.body].capsule.name;
        row.clearance = evaluate(ctx, k, &row.gradient);
      }
    }
  }

  // The value of each check of distances() at q, in its order, with no gradient: each self-pair clearance, then each
  // plane distance of each bounded part, then each clearance to another body.
  std::vector<double> check_values(const Eigen::VectorXd& q, const std::vector<OtherBody>& others = {},
                                   const Opening& opening = {}) const {
    Scratch scratch;
    std::vector<double> out;
    check_values(q, scratch, out, others, opening);
    return out;
  }

  // check_values into `out`, in the storage of `scratch`. A plane distance of `below` or more may be that of the
  // capsule, a lower bound of the hull distance. So a caller that needs the hull only near a side saves the rest.
  void check_values(const JointsRef& q, Scratch& scratch, std::vector<double>& out,
                    const std::vector<OtherBody>& others = {}, const Opening& opening = {},
                    double below = std::numeric_limits<double>::infinity()) const {
    model_.chain.check_joints(q);
    Context& ctx = sized(scratch);
    context(ctx, others, opening);
    pose(ctx, q);
    out.clear();
    out.reserve(check_count(ctx));
    for (const SelfPair& pair : model_.self.pairs) out.push_back(nearest_of(ctx, pair).clearance);
    for (std::size_t p = 0; p < planes_.size(); ++p)
      for (int i : plane_bodies_) out.push_back(plane_value(ctx, p, i, below));
    for (int k = static_cast<int>(out.size()); k < check_count(ctx); ++k) out.push_back(evaluate(ctx, k, nullptr));
  }

  // The capsules of every body at q, in the rig frame.
  OtherBody capsules_at(const Eigen::VectorXd& q) const {
    model_.chain.check_joints(q);
    return sweep(q, q, 0);
  }

  // Capsules in the rig frame that hold every body over the straight joint move from q_from to q_to.
  OtherBody swept_capsules(const Eigen::VectorXd& q_from, const Eigen::VectorXd& q_to) const {
    model_.chain.check_joints(q_from);
    model_.chain.check_joints(q_to);
    double longest = 0.0;
    for (const Eigen::VectorXd& reach : body_reach_)
      longest = std::max(longest, reach.dot((q_to - q_from).cwiseAbs()));
    // Clamped as a double: the quotient can be past the int range. Fewer steps grow each capsule more.
    const int steps = static_cast<int>(
        std::clamp(std::ceil(longest / params_.swept_spacing), 1.0, static_cast<double>(params_.max_swept_samples)));
    return sweep(q_from, q_to, steps);
  }

 private:
  // The joint range of a move from q_from: range_from on [joint_lower, joint_upper].
  void joint_range_from(const Eigen::VectorXd& q_from, Eigen::VectorXd& lowest, Eigen::VectorXd& highest) const {
    lowest.resize(q_from.size());
    highest.resize(q_from.size());
    range_from(q_from, joint_lower_, joint_upper_, lowest, highest);
  }

  enum Kind { kSelf, kPlane, kOther };

  struct BaseCapsule {
    Eigen::Vector3d a, b;
    double radius;
    Eigen::Vector3d center;
    double bound;  // the farthest point of the capsule from its center
  };

  using Segment = std::pair<Eigen::Vector3d, Eigen::Vector3d>;

  struct Context {
    // The first other_count hold the other bodies. The rest keep their storage for a later call.
    std::vector<std::vector<BaseCapsule>> others;
    std::size_t other_count = 0;
    Frames f;
    std::vector<Segment> self_seg;
    std::vector<Segment> body_seg;
    // For each body with a hull, the hull offsets at the opening of the call; see place_hulls.
    std::vector<std::vector<Eigen::Vector3d>> hull_offsets;
    Eigen::VectorXd ga, gb;  // the gradients of the two sides of a self pair
    // The motion of each link on the step of the call; see Chain::link_motions.
    std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> motion;
  };

  // For each other body and each bounded body, the capsules of the other body that one walk can bring below the
  // floor. Empty: every capsule.
  using Near = std::vector<std::vector<std::vector<int>>>;

  struct Walk {
    double safe = 1.0;
    double blocked = 1.0;
    bool stopped = false;
  };

  struct Location {
    Kind kind;
    int index;  // the self pair, the plane, or the other body
    int body;   // the bounded body; -1 for a self pair
  };

  void add_self_rate(const Capsule& moving, const Capsule& other) {
    std::vector<int> joints;
    const auto& theirs = model_.chain.moving_joints(other.link);
    for (int j : model_.chain.moving_joints(moving.link))
      if (std::find(theirs.begin(), theirs.end(), j) == theirs.end()) joints.push_back(j);
    model_.chain.reach_bounds(moving.link, std::max(moving.a.norm(), moving.b.norm()), joints, self_rate_);
  }

  // Whether a check that stops a clip turns the move along its limit.
  bool slides(const Location& at) const { return at.kind != kSelf || params_.self_slides; }

  static double allowance_of(const Plane& plane, Role role) {
    return role == Role::kPad ? plane.pad_allowance : plane.rigid_allowance;
  }

  double allowed_speed(Role role, double allowance, double to_floor) const {
    if (to_floor <= 0) return 0.0;
    if (role == Role::kPad && allowance > 0) {
      if (to_floor < allowance) return params_.touch_speed * to_floor / allowance;
      return params_.touch_speed + params_.approach_gain * (to_floor - allowance);
    }
    return params_.approach_gain * to_floor;
  }

  // A point of a part that a side bounds.
  struct SidePoint {
    std::size_t plane;
    int body;
    Eigen::Index point;  // the hull corner, or the end 0 or 1 of the capsule of a part with no hull
  };

  // Calls visit(at, approach, to_floor) for each point `at` of a part that may set the scale below `s`: its speed
  // toward the side, m/s, and its distance to its floor, m, at the pose in ctx on the step `dq_step` of dt s, whose
  // link motions are in ctx.
  template <typename Visit>
  void each_approach(const Context& ctx, const JointsRef& dq_step, double dt, const double& s, Visit visit) const {
    for (std::size_t p = 0; p < planes_.size(); ++p) {
      const auto& [n, d] = base_planes_[p];
      for (int i : plane_bodies_) {
        const Body& body = model_.bodies[i];
        const double allowance = allowance_of(planes_[p], body.role);
        if (body.hull.rows() > 0) {
          limit_corners(ctx, p, i, dq_step, dt, s, [&](double approach, double to, Eigen::Index corner) {
            visit(SidePoint{p, i, corner}, approach, to + allowance);
          });
          continue;
        }
        for (int end : {0, 1}) {
          const Eigen::Vector3d& at = end == 0 ? ctx.body_seg[i].first : ctx.body_seg[i].second;
          const double to_floor = n.dot(at) + d - body.capsule.radius + allowance;
          const double approach = -n.dot(velocity_at(ctx, body.capsule.link, at, dt));
          visit(SidePoint{p, i, end}, approach, to_floor);
        }
      }
    }
  }

  // The velocity, m/s, of the point `p` of `link` on the step of dt s whose link motions are in ctx.
  static Eigen::Vector3d velocity_at(const Context& ctx, int link, const Eigen::Vector3d& p, double dt) {
    return (ctx.motion[link].first.cross(p) + ctx.motion[link].second) / dt;
  }

  // Lowers `scale` to the factor at which a point with the speed `approach` moves at the speed `allowed`.
  static void slow_to(ScaleBound& scale, double approach, double allowed, const Slowest& slowest) {
    // A ratio, not allowed >= s * approach: that product underflows to 0 at a subnormal s.
    if (approach <= 0 || allowed / approach >= scale.s) return;
    scale.s = std::max(0.0, allowed / approach);
    scale.slowest = slowest;
  }

  // The speed at which `at` may move toward its side, `to_floor` over its floor.
  double allowed_at(const SidePoint& at, double to_floor) const {
    const Role role = model_.bodies[at.body].role;
    return allowed_speed(role, allowance_of(planes_[at.plane], role), to_floor);
  }

  // The part of speed_scale at the sides: lowers `scale` for the step `dq_step`, at the pose and on the link motions in
  // ctx.
  void slow_near_sides(const Context& ctx, const JointsRef& dq_step, double dt, ScaleBound& scale) const {
    each_approach(ctx, dq_step, dt, scale.s, [&](const SidePoint& at, double approach, double to_floor) {
      slow_to(scale, approach, allowed_at(at, to_floor), {Slowest::Kind::kSide, static_cast<int>(at.plane)});
    });
  }

  // The part of speed_scale at the other bodies: lowers `scale` for the step `dq_step`, at the pose and on the link
  // motions in ctx.
  void slow_near_others(Context& ctx, const JointsRef& dq_step, double dt, ScaleBound& scale) const {
    const int first_other = static_cast<int>(model_.self.pairs.size() + planes_.size() * plane_bodies_.size());
    for (std::size_t k = 0; k < ctx.other_count; ++k) {
      const Slowest other{Slowest::Kind::kOther, static_cast<int>(k)};
      for (std::size_t i = 0; i < model_.bodies.size(); ++i) {
        const Body& body = model_.bodies[i];
        const auto& [a, b] = ctx.body_seg[i];
        const Eigen::Vector3d center = 0.5 * (a + b);
        const double bound = 0.5 * (b - a).norm() + body.capsule.radius;
        const double fastest = body_reach_[i].dot(dq_step.cwiseAbs()) / dt;
        std::optional<double> floor;
        for (const BaseCapsule& c : ctx.others[k]) {
          const double least = (center - c.center).norm() - bound - c.bound - params_.other_clearance;
          if (least > 0 && params_.approach_gain * least >= scale.s * fastest) continue;
          if (!floor) {
            const int check = first_other + static_cast<int>(k * model_.bodies.size() + i);
            floor = std::min(params_.other_clearance, evaluate(ctx, check, nullptr));
          }
          // On parallel axes the closest points form an interval, so its possible ends are held too: the ends
          // of the part and the points of the part nearest to the ends of the other capsule.
          const Eigen::Vector3d nearest = closest_points_of_segments(a, b, c.a, c.b).first;
          const Eigen::Vector3d nearest_to_ca = closest_points_of_segments(a, b, c.a, c.a).first;
          const Eigen::Vector3d nearest_to_cb = closest_points_of_segments(a, b, c.b, c.b).first;
          for (const Eigen::Vector3d& p : {nearest, a, b, nearest_to_ca, nearest_to_cb}) {
            const Eigen::Vector3d o = closest_points_of_segments(p, p, c.a, c.b).second;
            const double distance = (p - o).norm();
            const double to_floor = distance - body.capsule.radius - c.radius - *floor;
            if (distance < 1e-12) continue;  // the axes meet here: no move brings this point nearer
            const Eigen::Vector3d away = (p - o) / distance;
            const double approach = -away.dot(velocity_at(ctx, body.capsule.link, p, dt));
            slow_to(scale, approach, params_.approach_gain * std::max(0.0, to_floor), other);
          }
        }
      }
    }
  }

  // The context of `scratch`, with room for each call of this guard, so that the first call of one kind sizes it for
  // all kinds but slide_step, which works on more storage.
  Context& sized(Scratch& scratch) const { return sized(scratch.ctx_); }

  Context& sized(Context& ctx) const {
    const std::size_t links = static_cast<std::size_t>(model_.chain.link_count());
    ctx.f.reserve(links);
    ctx.self_seg.reserve(model_.self.capsules.size());
    ctx.body_seg.reserve(model_.bodies.size());
    ctx.hull_offsets.resize(model_.bodies.size());
    for (std::size_t i = 0; i < model_.bodies.size(); ++i)
      if (model_.bodies[i].hull.rows() > 0)
        ctx.hull_offsets[i].reserve(std::max<std::size_t>(1, model_.bodies[i].hull_offsets.size()));
    ctx.ga.resize(model_.chain.joint_count());
    ctx.gb.resize(model_.chain.joint_count());
    ctx.motion.reserve(links);
    return ctx;
  }

  // Sets the size of `rows` to `count`, and keeps the heap storage of each row: a row past `count` moves to the top of
  // `spare`, and a new row is the top row of `spare`. So each row comes back to its own index.
  template <typename Row>
  static void resize_keeping(std::vector<Row>& rows, std::size_t count, std::vector<Row>& spare) {
    while (rows.size() > count) {
      spare.push_back(std::move(rows.back()));
      rows.pop_back();
    }
    while (rows.size() < count && !spare.empty()) {
      rows.push_back(std::move(spare.back()));
      spare.pop_back();
    }
    if (rows.size() == count) return;
    rows.resize(count);
    spare.reserve(count);  // room for every row, so that a later move to `spare` takes no heap memory
  }

  // Fills ctx.others with `others` in the base frame, and ctx.hull_offsets for `opening`.
  void context(Context& ctx, const std::vector<OtherBody>& others, const Opening& opening) const {
    place_hulls(ctx, opening);
    const Eigen::Isometry3d rig_to_base = model_.base_pose.inverse();
    if (ctx.others.size() < others.size()) ctx.others.resize(others.size());
    ctx.other_count = others.size();
    for (std::size_t k = 0; k < others.size(); ++k) {
      std::vector<BaseCapsule>& capsules = ctx.others[k];
      capsules.clear();
      capsules.reserve(others[k].size());
      for (const WorldCapsule& w : others[k]) {
        require::finite(w.a, "point a of a capsule of another body");
        require::finite(w.b, "point b of a capsule of another body");
        require::nonnegative(w.radius, "the radius of a capsule of another body");
        const Eigen::Vector3d a = rig_to_base * w.a, b = rig_to_base * w.b;
        capsules.push_back({a, b, w.radius, 0.5 * (a + b), 0.5 * (b - a).norm() + w.radius});
      }
    }
  }

  // For each body with a hull, the hull offset at each end of the opening range and at each row of hull_offsets inside
  // it; 0 for a hull that does not move. A corner moves on a line between two rows, so it is lowest over the range at
  // one of these. A body has at most as many as its rows.
  void place_hulls(Context& ctx, const Opening& opening) const {
    require::fraction(opening.start, "the start of the opening");
    require::fraction(opening.end, "the end of the opening");
    const double low = std::min(opening.start, opening.end), high = std::max(opening.start, opening.end);
    ctx.hull_offsets.resize(model_.bodies.size());
    for (std::size_t i = 0; i < model_.bodies.size(); ++i) {
      const std::vector<HullOffset>& rows = model_.bodies[i].hull_offsets;
      std::vector<Eigen::Vector3d>& out = ctx.hull_offsets[i];
      out.clear();
      if (model_.bodies[i].hull.rows() == 0) continue;
      if (rows.empty()) {
        out.push_back(Eigen::Vector3d::Zero());
        continue;
      }
      out.push_back(offset_at(rows, low));
      for (const HullOffset& row : rows)
        if (row.opening > low && row.opening < high) out.push_back(row.offset);
      if (high > low) out.push_back(offset_at(rows, high));
    }
  }

  // The hull offset at `opening`, linear between the two rows around it. It is the offset of a row at its opening.
  static Eigen::Vector3d offset_at(const std::vector<HullOffset>& rows, double opening) {
    std::size_t i = 1;
    while (i + 1 < rows.size() && rows[i].opening < opening) ++i;
    const HullOffset& a = rows[i - 1];
    const HullOffset& b = rows[i];
    const double u = (opening - a.opening) / (b.opening - a.opening);
    return (1.0 - u) * a.offset + u * b.offset;
  }

  int check_count(const Context& ctx) const {
    return static_cast<int>(model_.self.pairs.size() + planes_.size() * plane_bodies_.size() +
                            ctx.other_count * model_.bodies.size());
  }

  Location locate(const Context& ctx, int k) const {
    const int pairs = static_cast<int>(model_.self.pairs.size());
    if (k < pairs) return {kSelf, k, -1};
    k -= pairs;
    const int per_plane = static_cast<int>(plane_bodies_.size());
    const int in_planes = static_cast<int>(planes_.size()) * per_plane;
    if (k < in_planes) return {kPlane, k / per_plane, plane_bodies_[k % per_plane]};
    k -= in_planes;
    const int per_other = static_cast<int>(model_.bodies.size());
    if (k >= static_cast<int>(ctx.other_count) * per_other) throw std::out_of_range("no such check");
    return {kOther, k / per_other, k % per_other};
  }

  void pose(Context& ctx, const JointsRef& q, bool self = true) const {
    model_.chain.frames(q, ctx.f);
    ctx.self_seg.resize(self ? model_.self.capsules.size() : 0);
    for (std::size_t i = 0; i < ctx.self_seg.size(); ++i) {
      const Capsule& c = model_.self.capsules[i];
      ctx.self_seg[i] = {ctx.f[c.link] * c.a, ctx.f[c.link] * c.b};
    }
    ctx.body_seg.resize(model_.bodies.size());
    for (std::size_t i = 0; i < model_.bodies.size(); ++i) {
      const Capsule& c = model_.bodies[i].capsule;
      ctx.body_seg[i] = {ctx.f[c.link] * c.a, ctx.f[c.link] * c.b};
    }
  }

  // The closest capsules of a self pair at the pose in ctx: the first pair of capsules with the least clearance.
  struct Nearest {
    double clearance = std::numeric_limits<double>::infinity();
    double distance = 0.0;
    int a = -1, b = -1;
    Eigen::Vector3d pa, pb;
  };

  Nearest nearest_of(const Context& ctx, const SelfPair& pair) const {
    Nearest out;
    for (int i : pair.a)
      for (int j : pair.b) {
        const auto [pa, pb] = closest_points_of_segments(ctx.self_seg[i].first, ctx.self_seg[i].second,
                                                         ctx.self_seg[j].first, ctx.self_seg[j].second, pair.parallel);
        const double distance = (pa - pb).norm();
        const double clearance = distance - model_.self.capsules[i].radius - model_.self.capsules[j].radius;
        if (!(clearance < out.clearance)) continue;
        out = {clearance, distance, i, j, pa, pb};
      }
    return out;
  }

  // The distance of the capsule of bounded body `body` to plane `plane` at the pose in ctx; past the side is negative.
  double capsule_value(const Context& ctx, std::size_t plane, int body) const {
    const auto& [n, d] = base_planes_[plane];
    const Segment& seg = ctx.body_seg[body];
    return std::min(n.dot(seg.first), n.dot(seg.second)) + d - model_.bodies[body].capsule.radius;
  }

  // The distance of bounded body `body` to plane `plane` at the pose in ctx: that of its lowest hull corner, or of its
  // capsule when it has no hull. A capsule value of `below` or more stands for the hull, which the capsule holds.
  double plane_value(const Context& ctx, std::size_t plane, int body,
                     double below = std::numeric_limits<double>::infinity()) const {
    const double capsule = capsule_value(ctx, plane, body);
    if (model_.bodies[body].hull.rows() == 0 || capsule >= below) return capsule;
    return lowest_corner(ctx, plane, body).value;
  }

  struct Corner {
    double value;  // n . x + d at the corner
    Eigen::Index row;
    Eigen::Vector3d offset;  // the hull offset that puts the corner there
  };

  // The plane `plane` in the axes of the link of body `body` at the pose in ctx: n . (R x + t) + d = nl . x + dl.
  std::pair<Eigen::Vector3d, double> plane_in_link(const Context& ctx, std::size_t plane, int body) const {
    const auto& [n, d] = base_planes_[plane];
    const Eigen::Isometry3d& f = ctx.f[model_.bodies[body].capsule.link];
    return {f.linear().transpose() * n, n.dot(f.translation()) + d};
  }

  // The hull corner of body `body` nearest to plane `plane`, or past it farthest, at the pose and the openings in ctx.
  // An offset moves each corner alike, so the lowest corner sits at the lowest offset.
  Corner lowest_corner(const Context& ctx, std::size_t plane, int body) const {
    const auto [nl, dl] = plane_in_link(ctx, plane, body);
    const PointRows& hull = model_.bodies[body].hull;
    Corner lowest{std::numeric_limits<double>::infinity(), 0, Eigen::Vector3d::Zero()};
    for (Eigen::Index k = 0; k < hull.rows(); ++k) {
      const double value = hull(k, 0) * nl.x() + hull(k, 1) * nl.y() + hull(k, 2) * nl.z();
      if (value < lowest.value) {
        lowest.value = value;
        lowest.row = k;
      }
    }
    double shift = std::numeric_limits<double>::infinity();
    for (const Eigen::Vector3d& offset : ctx.hull_offsets[body])
      if (nl.dot(offset) < shift) {
        shift = nl.dot(offset);
        lowest.offset = offset;
      }
    lowest.value += shift + dl;
    return lowest;
  }

  // Calls bound(approach, to, corner) for each hull corner of body `body` that may set the scale below `s`: its speed
  // toward plane `plane` in m/s and its distance n . x + d, on the link motions and at the hull offsets in ctx, for a
  // step of dt s. The capsule, which holds the hull, and the fastest point of the link skip the corners when none can
  // bind.
  template <typename Bound>
  void limit_corners(const Context& ctx, std::size_t plane, int body, const JointsRef& dq_step, double dt, double s,
                     Bound bound) const {
    const Body& b = model_.bodies[body];
    const std::pair<Eigen::Vector3d, Eigen::Vector3d>& motion = ctx.motion[b.capsule.link];
    const double allowance = allowance_of(planes_[plane], b.role);
    const double fastest = plane_reach_[body].dot(dq_step.cwiseAbs()) / dt;
    // A ratio, as in speed_scale: s * fastest underflows to 0 at a subnormal s.
    const double nearest_allowed = allowed_speed(b.role, allowance, capsule_value(ctx, plane, body) + allowance);
    if (!(fastest > 0) || nearest_allowed / fastest >= s) return;
    const Eigen::Vector3d& n = base_planes_[plane].first;
    const Eigen::Vector3d across_step = n.cross(motion.first);
    // The fastest approach of a point of the capsule, m. 1e-15 m and the part 1e-9 of s are above the rounding of a
    // corner.
    const auto approach_of = [&](const Eigen::Vector3d& p) { return -(across_step.dot(p) + n.dot(motion.second)); };
    const Segment& ends = ctx.body_seg[body];
    const double top = std::max(approach_of(ends.first), approach_of(ends.second)) +
                       b.capsule.radius * across_step.norm() + 1e-15;
    if (top <= 0 || nearest_allowed * dt / top >= s * (1 + 1e-9)) return;
    const auto [nl, dl] = plane_in_link(ctx, plane, body);
    // The speed of x = R h + t along n is (n x w) . x + n . v, so it is cl . h + el in link axes.
    const Eigen::Vector3d across = across_step / dt;
    const Eigen::Isometry3d& f = ctx.f[b.capsule.link];
    const Eigen::Vector3d cl = f.linear().transpose() * across;
    const double el = across.dot(f.translation()) + n.dot(motion.second) / dt;
    // An offset adds the same speed away from the side, cl . o, and distance, nl . o, to each corner. Over two or more
    // offsets, a corner takes the least of each: its fastest approach and its least distance.
    double away = std::numeric_limits<double>::infinity(), nearer = std::numeric_limits<double>::infinity();
    for (const Eigen::Vector3d& offset : ctx.hull_offsets[body]) {
      away = std::min(away, cl.dot(offset));
      nearer = std::min(nearer, nl.dot(offset));
    }
    const PointRows& hull = b.hull;
    for (Eigen::Index k = 0; k < hull.rows(); ++k) {
      const Eigen::Vector3d h = hull.row(k).transpose();
      bound(-(cl.dot(h) + el + away), nl.dot(h) + dl + nearer, k);
    }
  }

  // The value of check k at the pose in ctx, and its gradient into `gradient` when that is not null. With a finite
  // `below` and no gradient, an other-body check may stop at the first capsule below `below`, and a plane check of a
  // body with a hull may give its capsule value when that is `below` or more. An other-body check reads only the
  // capsules in `near`.
  double evaluate(Context& ctx, int k, Eigen::VectorXd* gradient,
                  double below = std::numeric_limits<double>::infinity(), const Near& near = {}) const {
    const Location at = locate(ctx, k);
    double value = std::numeric_limits<double>::infinity();
    if (gradient) gradient->setZero(model_.chain.joint_count());
    if (at.kind == kSelf) {
      const Nearest near_pair = nearest_of(ctx, model_.self.pairs[at.index]);
      value = near_pair.clearance;
      if (!gradient || near_pair.a < 0) return value;
      // Crossed axes give no direction to push apart.
      const Eigen::Vector3d& pa = near_pair.pa;
      const Eigen::Vector3d& pb = near_pair.pb;
      const Eigen::Vector3d n = near_pair.distance > 1e-9 ? Eigen::Vector3d((pa - pb) / near_pair.distance)
                                                           : Eigen::Vector3d::Zero();
      model_.chain.point_speed_along(ctx.f, model_.self.capsules[near_pair.a].link, pa, n, ctx.ga);
      model_.chain.point_speed_along(ctx.f, model_.self.capsules[near_pair.b].link, pb, n, ctx.gb);
      *gradient = ctx.ga - ctx.gb;
      return value;
    }
    const Body& body = model_.bodies[at.body];
    const Segment& seg = ctx.body_seg[at.body];
    if (at.kind == kPlane) {
      if (!gradient) return plane_value(ctx, at.index, at.body, below);
      const Eigen::Vector3d& n = base_planes_[at.index].first;
      if (body.hull.rows() > 0) {
        const Corner lowest = lowest_corner(ctx, at.index, at.body);
        const Eigen::Vector3d corner =
            ctx.f[body.capsule.link] * Eigen::Vector3d(body.hull.row(lowest.row).transpose() + lowest.offset);
        model_.chain.point_speed_along(ctx.f, body.capsule.link, corner, n, *gradient);
        return lowest.value;
      }
      const Eigen::Vector3d& end = n.dot(seg.first) <= n.dot(seg.second) ? seg.first : seg.second;
      model_.chain.point_speed_along(ctx.f, body.capsule.link, end, n, *gradient);
      return capsule_value(ctx, at.index, at.body);
    }
    const Eigen::Vector3d center = 0.5 * (seg.first + seg.second);
    const double bound = 0.5 * (seg.second - seg.first).norm() + body.capsule.radius;
    const std::vector<BaseCapsule>& capsules = ctx.others[at.index];
    const std::vector<int>* kept = near.empty() ? nullptr : &near[at.index][at.body];
    const std::size_t count = kept ? kept->size() : capsules.size();
    for (std::size_t n = 0; n < count; ++n) {
      const BaseCapsule& c = capsules[kept ? (*kept)[n] : n];
      if ((center - c.center).norm() - bound - c.bound >= std::min(value, below)) continue;
      const auto [p, o] = closest_points_of_segments(seg.first, seg.second, c.a, c.b);
      const double distance = (p - o).norm();
      const double clearance = distance - body.capsule.radius - c.radius;
      if (!(clearance < value)) continue;
      value = clearance;
      if (gradient) {
        const Eigen::Vector3d n = distance > 1e-9 ? Eigen::Vector3d((p - o) / distance) : Eigen::Vector3d::Zero();
        model_.chain.point_speed_along(ctx.f, body.capsule.link, p, n, *gradient);
      } else if (std::isfinite(below) && value < below) {
        return value;
      }
    }
    return value;
  }

  // The value of the other-body check k at the pose in ctx where it is less than `most`, else `most` or more.
  double other_clearance(const Context& ctx, int k, double most) const {
    const Location at = locate(ctx, k);
    const auto& [a, b] = ctx.body_seg[at.body];
    const double radius = model_.bodies[at.body].capsule.radius;
    const Eigen::Vector3d center = 0.5 * (a + b);
    const double bound = 0.5 * (b - a).norm() + radius;
    double value = std::numeric_limits<double>::infinity();
    for (const BaseCapsule& c : ctx.others[at.index]) {
      if ((center - c.center).norm() - bound - c.bound >= std::min(value, most)) continue;
      const auto [p, o] = closest_points_of_segments(a, b, c.a, c.b);
      value = std::min(value, (p - o).norm() - radius - c.radius);
    }
    return value;
  }

  double limit_of(const Context& ctx, int k) const {
    const Location at = locate(ctx, k);
    if (at.kind == kSelf) return self_pair_limit(at.index);
    if (at.kind == kPlane) return -allowance_of(planes_[at.index], model_.bodies[at.body].role);
    return params_.other_clearance;
  }

  // A check that a move does not change still rounds by about 1e-16 m in each frame product. The floor at the value
  // of q_from sits this far below it, m: far above that rounding, and far below path_tolerance.
  static constexpr double kFloorRounding = 1e-9;

  std::vector<double> floors_at(Context& ctx, const Eigen::VectorXd& q) const {
    pose(ctx, q);
    std::vector<double> floors(check_count(ctx));
    for (int k = 0; k < check_count(ctx); ++k) {
      const double limit = limit_of(ctx, k);
      // A capsule at this clearance or more leaves the floor at the limit.
      const double highest = limit + kFloorRounding;
      const double value = locate(ctx, k).kind == kOther ? other_clearance(ctx, k, highest) : evaluate(ctx, k, nullptr);
      floors[k] = std::min(limit, value - kFloorRounding);
    }
    return floors;
  }

  bool clear(Context& ctx, const std::vector<double>& floors, const Eigen::VectorXd& q, const Near& near) const {
    pose(ctx, q);
    for (int k = 0; k < check_count(ctx); ++k)
      if (evaluate(ctx, k, nullptr, floors[k], near) < floors[k]) return false;
    return true;
  }

  std::vector<int> failing(Context& ctx, const std::vector<double>& floors, const Eigen::VectorXd& q) const {
    pose(ctx, q);
    std::vector<int> out;
    for (int k = 0; k < check_count(ctx); ++k)
      if (evaluate(ctx, k, nullptr, floors[k]) < floors[k]) out.push_back(k);
    return out;
  }

  void note_binding(const Context& ctx, const std::vector<int>& binding, ClipResult& result) const {
    for (int k : binding) {
      const Location at = locate(ctx, k);
      if (at.kind == kSelf) {
        result.self_bound = true;
      } else if (at.kind == kPlane) {
        const std::string& name = planes_[at.index].name;
        if (std::find(result.bound_sides.begin(), result.bound_sides.end(), name) == result.bound_sides.end())
          result.bound_sides.push_back(name);
      } else if (std::find(result.others_bound.begin(), result.others_bound.end(), at.index) ==
                 result.others_bound.end()) {
        result.others_bound.push_back(at.index);
      }
    }
  }

  // For each bounded body, the other capsules that it can come below its floor to on a move of `moved` from `from`.
  Near near_on_move(Context& ctx, const std::vector<double>& floors, const Eigen::VectorXd& from,
                    const Eigen::VectorXd& moved) const {
    Near near;
    if (ctx.other_count == 0) return near;
    pose(ctx, from);
    const int first = static_cast<int>(model_.self.pairs.size() + planes_.size() * plane_bodies_.size());
    const int per_other = static_cast<int>(model_.bodies.size());
    near.resize(ctx.other_count);
    for (std::size_t k = 0; k < ctx.other_count; ++k) {
      near[k].resize(model_.bodies.size());
      for (std::size_t i = 0; i < model_.bodies.size(); ++i) {
        const Segment& seg = ctx.body_seg[i];
        const Eigen::Vector3d center = 0.5 * (seg.first + seg.second);
        const double radius = model_.bodies[i].capsule.radius, length = (seg.second - seg.first).norm();
        const double change = body_reach_[i].dot(moved), bound = 0.5 * length + radius;
        const double floor = floors[first + static_cast<int>(k) * per_other + static_cast<int>(i)];
        for (std::size_t c = 0; c < ctx.others[k].size(); ++c) {
          const BaseCapsule& other = ctx.others[k][c];
          if ((center - other.center).norm() - bound - change - other.bound >= floor) continue;
          const auto [p, o] = closest_points_of_segments(seg.first, seg.second, other.a, other.b);
          const double excess = closest_points_excess(length, (other.b - other.a).norm());
          const double least = (p - o).norm() - radius - other.radius - excess - kFloorRounding;
          if (least - change < floor) near[k][i].push_back(static_cast<int>(c));
        }
      }
    }
    return near;
  }

  // The number of points of a move, 1 or more, between two of which a check that changes at most by `change` over the
  // move falls at most path_tolerance.
  int samples_for(double change) const {
    // A count past the int range is refused: fewer samples would let a check fall more than path_tolerance.
    const double needed = std::ceil(change / (2 * params_.path_tolerance));
    if (!(needed <= std::numeric_limits<int>::max()))
      throw std::invalid_argument("the move needs more than " + std::to_string(std::numeric_limits<int>::max()) +
                                  " samples at this path_tolerance");
    return std::max(1, static_cast<int>(needed));
  }

  // The checks that can be at their floors at a point of a straight move. A self clearance changes by at most
  // self_rate_ times the joint motion, and a plane distance by plane_reach_ times it, so a check over its floor needs
  // no look for the part of the move that this bound gives. The looks go forward along the move. A clearance to another
  // body needs a look at each point where a capsule of that body is in `near`, and no look where none is.
  class DueChecks {
   public:
    DueChecks(const Guard& guard, const Context& ctx, const std::vector<double>& floors, const Eigen::VectorXd& moved,
              const Near& near)
        : floors_(&floors), self_excess_(&guard.self_excess_) {
      const int pairs = static_cast<int>(guard.model_.self.pairs.size());
      const int bounded = pairs + static_cast<int>(guard.planes_.size() * guard.plane_bodies_.size());
      from_.assign(bounded, 0.0);
      for (const auto& bodies : near)
        for (const std::vector<int>& capsules : bodies)
          from_.push_back(capsules.empty() ? std::numeric_limits<double>::infinity() : 0.0);
      change_.assign(bounded, guard.self_rate_.dot(moved));
      for (int k = pairs; k < bounded; ++k) change_[k] = guard.plane_reach_[guard.locate(ctx, k).body].dot(moved);
    }

    // Whether check `k` can be below its floor at `part` of the move.
    bool due(int k, double part) const { return part >= from_[k]; }
    // Whether a check can be below its floor at `part` of the move.
    bool any(double part) const {
      return std::any_of(from_.begin(), from_.end(), [&](double from) { return part >= from; });
    }
    // Take the value of check `k` at `part` of the move, or a lower bound of it.
    void saw(int k, double part, double value) {
      if (!is_bounded(k)) return;
      const double excess = k < static_cast<int>(self_excess_->size()) ? (*self_excess_)[k] : 0.0;
      const double over = value - (*floors_)[k] - kFloorRounding - excess;
      if (over > 0.0) from_[k] = part + over / std::max(change_[k], kFloorRounding);
    }

   private:
    // Whether check `k` is a self pair or a plane check.
    bool is_bounded(int k) const { return k < static_cast<int>(change_.size()); }

    const std::vector<double>* floors_;
    const std::vector<double>* self_excess_;
    std::vector<double> from_;    // per check, the part of the move from which it is due
    std::vector<double> change_;  // per bounded check, the most that its value changes over the move, m
  };

  // `clear` at `part` of the straight move from `from` to `to`, with a look only at the checks that are due.
  bool clear_at(Context& ctx, const std::vector<double>& floors, const Eigen::VectorXd& from, const Eigen::VectorXd& to,
                double part, const Near& near, DueChecks& checks) const {
    if (!checks.any(part)) return true;
    pose(ctx, from + part * (to - from));
    for (int k = 0; k < check_count(ctx); ++k) {
      if (!checks.due(k, part)) continue;
      const double value = evaluate(ctx, k, nullptr, floors[k], near);
      if (value < floors[k]) return false;
      checks.saw(k, part, value);
    }
    return true;
  }

  // The walk of positronic-franka#32: enough samples that a check falls at most path_tolerance below its floor
  // between two of them, at least least_samples, then bisections at the first blocked sample.
  Walk walk(Context& ctx, const std::vector<double>& floors, const Eigen::VectorXd& from,
            const Eigen::VectorXd& to) const {
    const Eigen::VectorXd moved = (to - from).cwiseAbs();
    double change_over_move = self_rate_.dot(moved);
    if (!planes_.empty()) change_over_move = std::max(change_over_move, plane_rate_.dot(moved));
    if (ctx.other_count > 0) change_over_move = std::max(change_over_move, body_rate_.dot(moved));
    const int samples = std::max(params_.least_samples, samples_for(change_over_move));
    const Near near = near_on_move(ctx, floors, from, moved);
    DueChecks checks(*this, ctx, floors, moved, near);
    double safe = 0.0;
    for (int i = 1; i <= samples; ++i) {
      const double s = static_cast<double>(i) / samples;
      if (clear_at(ctx, floors, from, to, s, near, checks)) {
        safe = s;
        continue;
      }
      double blocked = s;
      for (int b = 0; b < params_.bisections; ++b) {
        const double mid = 0.5 * (safe + blocked);
        (clear(ctx, floors, from + mid * (to - from), near) ? safe : blocked) = mid;
      }
      return {safe, blocked, true};
    }
    return {};
  }

  // Ends `result` at the slide from `from` to `end`, as far as its floors let it, when that is nearer to `target` than
  // the stop in `result`.
  void take_slide(Context& ctx, const std::vector<double>& floors, const Eigen::VectorXd& from,
                  const std::optional<Eigen::VectorXd>& end, const Eigen::VectorXd& target, ClipResult& result) const {
    if (!end) return;
    // The fast loop plays the straight move from `from`, so the walk checks that move to the slid target.
    const Walk line = walk(ctx, floors, from, *end);
    const Eigen::VectorXd slid = line.stopped ? Eigen::VectorXd(from + line.safe * (*end - from)) : *end;
    if (miss(ctx, slid, target) >= miss(ctx, result.q, target)) return;
    result.q = slid;
    result.slid = true;
    if (line.stopped) note_binding(ctx, failing(ctx, floors, from + line.blocked * (*end - from)), result);
  }

  // The end of the clip slide of SideRule::kWholeStep: from `stop`, the part of the rest of the move that lowers no
  // check in `binding`, by the least change of the joints. None when no part is left.
  std::optional<Eigen::VectorXd> joint_slide(Context& ctx, const std::vector<int>& binding, const Eigen::VectorXd& stop,
                                             const Eigen::VectorXd& target, const Eigen::VectorXd& lowest,
                                             const Eigen::VectorXd& highest) const {
    pose(ctx, stop);
    Eigen::MatrixXd g(binding.size(), stop.size());
    Eigen::VectorXd gradient;
    for (std::size_t r = 0; r < binding.size(); ++r) {
      evaluate(ctx, binding[r], &gradient);
      g.row(r) = gradient.transpose();
    }
    const Eigen::VectorXd rest = project_onto_cone(target - stop, g);
    if (rest.norm() < 1e-12) return std::nullopt;
    return (stop + rest).cwiseMax(lowest).cwiseMin(highest).eval();
  }

  // How far `q` is from the target of a clip: over the joints, or by the pose of the hand with SideRule::kTowardPart.
  double miss(Context& ctx, const Eigen::VectorXd& q, const Eigen::VectorXd& target) const {
    return params_.side_rule == SideRule::kWholeStep ? (q - target).norm() : hand_miss(ctx, q, target);
  }

  // The Jacobian of the hand point: its motion, then the turn of its link.
  using HandJacobian = Eigen::Matrix<double, 6, Eigen::Dynamic>;

  // A check that a step can bring below its floor.
  struct NearCheck {
    int check;
    double floor;
  };

  // The rest of a slide, in guard_slide.hpp.
  void place_hand();
  double hand_miss(Context& ctx, const Eigen::VectorXd& q, const Eigen::VectorXd& target) const;
  NearestStep::Matrix hand_metric(const Context& ctx, HandJacobian& hand) const;
  // A check that the line of a move goes below its floor.
  struct Shortfall {
    int check;
    double by;    // the most that the end of the move must rise for it, m
    double part;  // where on the line, and 0 for the way that the move leaves its start
  };
  std::vector<Shortfall> line_shortfalls(Context& ctx, const std::vector<double>& floors, const Eigen::VectorXd& from,
                                         const Eigen::VectorXd& step, int points) const;
  std::optional<Eigen::VectorXd> hand_slide(Context& ctx, const std::vector<double>& floors,
                                            const Eigen::VectorXd& from, const Eigen::VectorXd& target,
                                            const Eigen::VectorXd& lowest, const Eigen::VectorXd& highest) const;
  // What the points of the line of a step find: a side that the line goes below, whether it goes below a self pair that
  // slides, and whether another self pair or another body cuts it.
  struct LineFind {
    std::optional<int> below_side;
    bool below_pair = false;
    bool below() const { return below_side || below_pair; }
    bool cut = false;
  };
  void side_gradient(const Context& ctx, const SidePoint& at, Eigen::VectorXd& gradient) const;
  NearestStep::Hold hold_the_range(const JointsRef& from, const Eigen::VectorXd& lowest, const Eigen::VectorXd& highest,
                                   NearestStep& nearest) const;
  // A point that a step takes toward its side too fast, and how far the step may take it, m.
  struct TooFast {
    SidePoint at;
    double room;
  };
  std::optional<TooFast> fastest_past(Context& ctx, const JointsRef& step, double dt) const;
  NearestStep::Hold hold_the_speeds(Scratch& scratch, const JointsRef& sent, bool lags, double dt) const;
  NearestStep::Hold hold_the_line(Scratch& scratch, const JointsRef& sent, double growth, LineFind& line) const;
  void find_near_checks(Context& ctx, double farthest, std::vector<NearCheck>& near) const;
  double clear_part(Scratch& scratch, const JointsRef& sent, const JointsRef& step) const;
  int line_samples(const JointsRef& step) const;

  // The move nearest to `move` that lowers no check whose gradient is a row of g: min |x - move| subject to
  // g x >= 0, by an active set.
  static Eigen::VectorXd project_onto_cone(const Eigen::VectorXd& move, const Eigen::MatrixXd& g) {
    const int m = static_cast<int>(g.rows());
    std::vector<bool> active(m, false);
    for (int k = 0; k < m; ++k) active[k] = g.row(k).dot(move) < 0;
    for (int pass = 0; pass < 4 * m + 4; ++pass) {
      std::vector<int> rows;
      for (int k = 0; k < m; ++k)
        if (active[k]) rows.push_back(k);
      Eigen::VectorXd x = move, mu;
      if (!rows.empty()) {
        Eigen::MatrixXd ga(rows.size(), move.size());
        for (std::size_t r = 0; r < rows.size(); ++r) ga.row(r) = g.row(rows[r]);
        // x = move + ga^T mu, with ga x = 0.
        mu = (ga * ga.transpose()).completeOrthogonalDecomposition().solve(-ga * move);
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
      double worst = -1e-12;
      for (int k = 0; k < m; ++k)
        if (!active[k] && g.row(k).dot(x) < worst) {
          worst = g.row(k).dot(x);
          add = k;
        }
      if (add < 0) return x;
      active[add] = true;
    }
    return Eigen::VectorXd::Zero(move.size());
  }

  OtherBody sweep(const Eigen::VectorXd& from, const Eigen::VectorXd& to, int steps) const {
    OtherBody out;
    out.reserve(model_.bodies.size() * (steps + 1));
    const Eigen::VectorXd step = (to - from).cwiseAbs() / std::max(steps, 1);
    Frames f;
    for (int k = 0; k <= steps; ++k) {
      const Eigen::VectorXd q =
          steps == 0 ? from : Eigen::VectorXd(from + (static_cast<double>(k) / steps) * (to - from));
      model_.chain.frames(q, f);
      for (std::size_t i = 0; i < model_.bodies.size(); ++i) {
        const Capsule& c = model_.bodies[i].capsule;
        // A point moves at most body_reach . step between two sets, so it is within half of that of one of them.
        const double grow = steps == 0 ? 0.0 : 0.5 * body_reach_[i].dot(step);
        out.push_back({model_.base_pose * (f[c.link] * c.a), model_.base_pose * (f[c.link] * c.b), c.radius + grow});
      }
    }
    return out;
  }

  ArmModel model_;
  std::vector<Plane> planes_;
  GuardParams params_;
  Eigen::VectorXd joint_lower_, joint_upper_;
  std::vector<std::pair<Eigen::Vector3d, double>> base_planes_;
  std::vector<int> plane_bodies_;
  std::vector<Eigen::VectorXd> body_reach_;
  // For each body, the most that its distance to a side changes per radian of each joint.
  std::vector<Eigen::VectorXd> plane_reach_;
  Eigen::VectorXd self_rate_, plane_rate_, body_rate_;
  std::vector<double> self_excess_;  // per self pair, the most that its clearance exceeds the least one, m
  // The point that a slide keeps on its way: the middle of the pads, or the origin of the last link that moves.
  int hand_link_ = 0;
  Eigen::Vector3d hand_point_ = Eigen::Vector3d::Zero();

 public:
  // One Scratch serves one call at a time. It may pass between guards: a call sizes it to its guard. After the first
  // call with a guard, a call with that guard into the outputs of an earlier call takes no heap memory, unless it has
  // more other bodies, or more capsules in one, than any call before, or is the first slide_step. A count of rows that
  // falls and rises again takes no heap memory: the scratch keeps the rows that distances() takes off its Distances. So
  // give one scratch one Distances.
  class Scratch {
   private:
    friend class Guard;
    Context ctx_;
    // slide_step works on ctx_ at the joints sent, on read_ at the joints read, and on line_ along the step.
    Context read_, line_;
    Eigen::VectorXd lowest_, highest_;
    std::vector<NearCheck> near_;
    HandJacobian hand_;
    NearestStep nearest_;
    Eigen::VectorXd on_line_, gradient_;
    // The rows that distances() took off its Distances, for a later call.
    std::vector<PairDistance> spare_pairs_;
    std::vector<PlaneDistance> spare_planes_;
    std::vector<OtherDistance> spare_others_;
  };
};

}  // namespace shared_kinematics

#include "guard_slide.hpp"
