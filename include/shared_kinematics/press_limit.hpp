#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include "checks.hpp"
#include "guard.hpp"

namespace shared_kinematics {

// When a press limit acts. Each share is a part of the press cap.
struct PressParams {
  // The limit acts on a pad whose reference is lower than this over its side, m.
  double zone = 0.025;
  // A pad whose reference is lower than this over its side, m, goes down only with a force reading.
  double needs_reading_below = 0.010;
  double stop_share = 0.9;     // a pad goes no deeper at this press
  double yield_share = 0.85;   // a target that presses harder yields
  double hold_share = 0.8;     // the press of a target that yielded
  double release_share = 0.5;  // a press that yielded is one press until each pad is under this
};

// One pad that may pass its side, at the joints of the arm and at the joint reference that the arm holds.
struct PadPress {
  std::size_t row;              // its row in Distances::planes
  int link;                     // the link that carries it
  Eigen::Vector3d normal;       // the normal of its side in the base frame, toward the inside
  double distance;              // from its side at the joints of the arm, m
  double height;                // from its side at the reference, m, to first order
  double compliance;            // how far the joint springs give way at the pad, m/N
  double press;                 // the press of the joint springs, N; below 0 they pull the pad off its side
  std::optional<double> force;  // the measured press, N; none with no reading

  double most() const { return std::max(press, force.value_or(press)); }
};

// Where a joint target goes instead: up along the normal of the side of a pad, until the pad is at `level`, m.
struct PadRise {
  std::size_t pad;  // an index into the pads of the read
  double level;
  double rise;  // m, more than 0
};

// Limits the force with which a stiff arm presses a pad toward a side that the pad may pass. The arm holds its joint
// reference with a spring of `stiffness` per joint, Nm/rad, so a pad with the distance gradient g presses with
// (g . (q - ref)) / (g^T K^-1 g). That press has no delay. A measured force checks it, and the larger one counts.
//
// In each tick, `read` gives the pads, `most_speed` how fast each may go down, and `yield` a new place for a target
// that presses too hard. The driver slows its own motion. After the first read of a guard, no call takes heap
// memory in a scratch that the guard sized.
class PressLimit {
 public:
  explicit PressLimit(const JointsRef& stiffness, const PressParams& params = {}) : params_(params) {
    for (Eigen::Index j = 0; j < stiffness.size(); ++j) require::positive(stiffness(j), "a joint stiffness");
    require::positive(params.zone, "PressParams.zone");
    require::nonnegative(params.needs_reading_below, "PressParams.needs_reading_below");
    if (!(0 < params.release_share && params.release_share < params.hold_share &&
          params.hold_share < params.yield_share && params.yield_share < params.stop_share && params.stop_share <= 1))
      throw std::invalid_argument("the shares of PressParams are not 0 < release < hold < yield < stop <= 1");
    softness_ = stiffness.cwiseInverse();
  }

  // The pads of `rows` that may pass their side. `rows` holds the plane distances of `guard` at the joints `q` of the
  // arm. `force(n)` gives the measured force of the arm along -n, N, or none. The normal n is in the base frame of the
  // arm, not in the rig frame of the sides, so a wrench in the base frame needs no turn. `opening` is the gripper
  // opening of `rows`; yield and raised hold a target at the same one.
  template <typename Force>
  const std::vector<PadPress>& read(const Guard& guard, const std::vector<PlaneDistance>& rows, const JointsRef& q,
                                    const JointsRef& ref, const Force& force, const Opening& opening = {}) {
    if (q.size() != softness_.size() || ref.size() != softness_.size())
      throw std::invalid_argument("q and ref do not have the joint count of the stiffness");
    require::finite(q, "q");
    require::finite(ref, "ref");
    opening_ = opening;
    pads_.clear();
    pads_.reserve(rows.size());
    values_.reserve(guard.model().self.pairs.size() + rows.size());
    raised_ = ref;
    guard.model().chain.frames(raised_, frames_);
    jacobian_.resize(6, ref.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const PlaneDistance& row = rows[i];
      if (!(row.floor < 0.0)) continue;
      const double lead = row.gradient.dot(q - ref);
      const double compliance = row.gradient.dot(softness_.cwiseProduct(row.gradient));
      if (!(compliance > 0.0)) continue;  // no joint moves the pad toward its side
      const Eigen::Vector3d n = base_normal(guard, row.side);
      const std::optional<double> measured = force(n);
      if (measured) require::finite(*measured, "the measured force");
      pads_.push_back({i, link_of(guard, row.body), n, row.distance, row.distance - lead, compliance,
                       lead / compliance, measured});
    }
    return pads_;
  }
  const std::vector<PadPress>& pads() const { return pads_; }

  bool in_zone(const PadPress& pad) const { return pad.height < params_.zone; }
  // Whether the pad needs a force reading and has none.
  bool blind(const PadPress& pad) const { return !pad.force && pad.height < params_.needs_reading_below; }

  // The part of the touch speed at which `pad` may go deeper at its press now: 1 up to half of the stop press, then
  // down to 0 there. It falls to 0 from a tenth, so a pad does not creep to the stop press.
  double speed_share(const PadPress& pad, double cap) const {
    require::cap(cap, "the press cap");
    const double share = 2.0 * (1.0 - pad.most() / (params_.stop_share * cap));
    return share < 0.1 ? 0.0 : std::min(1.0, share);
  }

  // The most speed, m/s, at which `pad` may go down at the reference height `height`, m, now or later on a move.
  double most_speed(const PadPress& pad, double height, double cap, double touch_speed) const {
    require::finite(height, "the height of a pad");
    require::cap(cap, "the press cap");
    require::nonnegative(touch_speed, "the touch speed");
    if (!(height < params_.zone)) return std::numeric_limits<double>::infinity();
    if (!pad.force && height < params_.needs_reading_below) return 0.0;
    return speed_share(pad, cap) * touch_speed;
  }

  // Where the joint target `end` goes when it presses a pad of the last read too hard; none when it can stay. Call it
  // one time in a tick: a press that yielded makes each later target yield until release_share.
  std::optional<PadRise> yield(const Guard& guard, const JointsRef& end, double cap, Guard::Scratch& scratch) {
    require::cap(cap, "the press cap");
    guard.check_values(end, scratch, values_, {}, opening_);
    std::optional<PadRise> out;
    bool released = true;
    for (std::size_t i = 0; i < pads_.size(); ++i) {
      const PadPress& pad = pads_[i];
      if (!in_zone(pad)) continue;
      released = released && !blind(pad) && pad.most() < params_.release_share * cap;
      const double ends = height_in(guard, pad);
      const double level = yield_level(pad, ends, cap);
      if (level - ends > (out ? out->rise : 0.0)) out = PadRise{i, level, level - ends};
    }
    yielding_ = out || (yielding_ && !released);
    return out;
  }

  // `from` with the link of the pad moved along the normal of its side, and not turned, so that the pad is at the level
  // of `to`. Each step is to first order, so a rise of 40 mm moves the link up to 2 mm along the side. Each joint stays
  // inside its range.
  const Eigen::VectorXd& raised(const Guard& guard, const JointsRef& from, const PadRise& to, Guard::Scratch& scratch) {
    constexpr int kSteps = 6;
    constexpr double kDamping = 1e-5;
    const Chain& chain = guard.model().chain;
    const PadPress& pad = pads_.at(to.pad);
    chain.check_joints(from);
    require::finite(to.level, "the level of a rise");
    require::finite(to.rise, "the rise");
    raised_ = from;
    double rise = to.rise;
    for (int i = 0; i < kSteps && std::abs(rise) > 0.1 * kLevel; ++i) {
      chain.frames(raised_, frames_);
      chain.point_jacobian(frames_, pad.link, frames_[pad.link].translation(), jacobian_);
      Eigen::Matrix<double, 6, 1> up = Eigen::Matrix<double, 6, 1>::Zero();
      up.head<3>() = rise * pad.normal;
      Eigen::Matrix<double, 6, 6> gram = kDamping * Eigen::Matrix<double, 6, 6>::Identity();
      gram += jacobian_.lazyProduct(jacobian_.transpose());
      const Eigen::Matrix<double, 6, 1> pull = gram.ldlt().solve(up);
      raised_ += jacobian_.transpose().lazyProduct(pull);
      raised_ = raised_.cwiseMax(chain.lower_limits()).cwiseMin(chain.upper_limits());
      guard.check_values(raised_, scratch, values_, {}, opening_);
      rise = to.level - height_in(guard, pad);
    }
    return raised_;
  }

 private:
  // Two heights nearer than this, m, are level.
  static constexpr double kLevel = 1e-5;

  static Eigen::Vector3d base_normal(const Guard& guard, const std::string& side) {
    for (const Plane& plane : guard.planes())
      if (plane.name == side) return guard.model().base_pose.linear().transpose() * plane.n;
    throw std::invalid_argument("the guard has no side " + side);
  }

  static int link_of(const Guard& guard, const std::string& body) {
    for (const Body& b : guard.model().bodies)
      if (b.capsule.name == body) return b.capsule.link;
    throw std::invalid_argument("the guard has no body " + body);
  }

  // The distance of `pad` from its side in values_, which holds the self pairs first.
  double height_in(const Guard& guard, const PadPress& pad) const {
    return values_.at(guard.model().self.pairs.size() + pad.row);
  }

  // The height to which a target of `pad` at the height `end` yields, or `end` when it does not yield.
  double yield_level(const PadPress& pad, double end, double cap) const {
    if (!blind(pad) && pad.most() < (yielding_ ? params_.release_share : params_.yield_share) * cap) return end;
    const double least = pad.distance - params_.yield_share * cap * pad.compliance;
    const double hold = pad.distance - params_.hold_share * cap * pad.compliance;
    // With no reading, or with a measured force near the cap, the reference goes no deeper than now.
    if (blind(pad) || pad.force.value_or(0.0) >= params_.yield_share * cap)
      return end < std::max(least, pad.height - kLevel) ? std::max(hold, pad.height + 2.0 * kLevel) : end;
    return end < least ? hold : end;
  }

  PressParams params_;
  Eigen::VectorXd softness_;
  bool yielding_ = false;
  std::vector<PadPress> pads_;
  Opening opening_;
  std::vector<double> values_;
  Frames frames_;
  Eigen::Matrix<double, 6, Eigen::Dynamic> jacobian_;
  Eigen::VectorXd raised_;
};

}  // namespace shared_kinematics
