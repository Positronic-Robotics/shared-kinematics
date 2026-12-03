// The input of the clip fuzz target: the byte codec, the decoded case, and the scene that the case gives.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "fr3_fixture.hpp"
#include "shared_kinematics/shared_kinematics.hpp"

namespace clip_fuzz {

using Eigen::Vector3d;
using Eigen::VectorXd;
using shared_kinematics::GuardParams;
using shared_kinematics::OtherBody;
using shared_kinematics::Plane;
using shared_kinematics::SideKind;
using shared_kinematics::WorldCapsule;

// The FR3 test model as a rig runs it: the gripper bodies join the self pairs as the group "gripper", against each
// link two or more joints from the flange, as load_arm(..., gripper_self_pairs=True) builds them.
inline shared_kinematics::ArmModel rig_model(const Eigen::Isometry3d& base_pose = Eigen::Isometry3d::Identity()) {
  shared_kinematics::ArmModel m = fr3::model(base_pose);
  const int arm = static_cast<int>(m.self.capsules.size());
  std::vector<int> gripper;
  for (const shared_kinematics::Body& b : m.bodies)
    if (b.capsule.link == fr3::kFlange) {
      shared_kinematics::Capsule c = b.capsule;
      c.name = "gripper";
      gripper.push_back(static_cast<int>(m.self.capsules.size()));
      m.self.capsules.push_back(c);
    }
  const std::vector<int>& flange = m.chain.moving_joints(fr3::kFlange);
  std::vector<std::string> groups;
  for (int i = 0; i < arm; ++i) {
    const shared_kinematics::Capsule& c = m.self.capsules[i];
    if (std::find(groups.begin(), groups.end(), c.name) != groups.end()) continue;
    groups.push_back(c.name);
    const std::vector<int>& own = m.chain.moving_joints(c.link);
    int apart = 0;
    for (int j : flange) apart += std::find(own.begin(), own.end(), j) == own.end();
    for (int j : own) apart += std::find(flange.begin(), flange.end(), j) == flange.end();
    if (apart < 2) continue;
    shared_kinematics::SelfPair pair{c.name + "-gripper", {}, gripper, shared_kinematics::ParallelTest::kAngle, true};
    for (int k = 0; k < arm; ++k)
      if (m.self.capsules[k].name == c.name) pair.a.push_back(k);
    m.self.pairs.push_back(pair);
  }
  return m;
}

// A flag byte below kSpecials picks one of these values in place of the mapped value.
inline constexpr int kSpecials = 16;

inline double special(int i, double lo, double hi) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  const double values[kSpecials] = {0.0,
                                    -0.0,
                                    std::numeric_limits<double>::denorm_min(),
                                    -std::numeric_limits<double>::denorm_min(),
                                    std::numeric_limits<double>::min(),
                                    1e308,
                                    -1e308,
                                    inf,
                                    -inf,
                                    std::numeric_limits<double>::quiet_NaN(),
                                    lo,
                                    hi,
                                    0.5 * (lo + hi),
                                    std::nextafter(lo, -inf),
                                    std::nextafter(hi, inf),
                                    1e-12};
  return values[i % kSpecials];
}

// No flow builds a body or a side farther than this from the rig origin, m.
inline constexpr double kGeometryBound = 100.0;

// Reads a case from fuzz bytes. Past the end, each byte is 0.
class Reader {
 public:
  Reader(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {}

  void u8(std::uint8_t& x) { x = next(); }

  // A kind from one byte, modulo the kind count.
  template <typename Kind>
  void kind(Kind& x, Kind count) {
    x = static_cast<Kind>(next() % count);
  }

  // A real, with a finite special value clamped to +-kGeometryBound; NaN and the infinities stay.
  void length(double& x, double lo, double hi) {
    real(x, lo, hi);
    if (std::isfinite(x)) x = std::clamp(x, -kGeometryBound, kGeometryBound);
  }

  // A flag byte, then 4 bytes that map onto [lo, hi].
  void real(double& x, double lo, double hi) {
    const int flag = next();
    if (flag < kSpecials) {
      x = special(flag, lo, hi);
      return;
    }
    std::uint32_t u = 0;
    for (int i = 0; i < 4; ++i) u = (u << 8) | next();
    x = lo + (hi - lo) * (u / 4294967295.0);
  }

 private:
  std::uint8_t next() { return pos_ < size_ ? data_[pos_++] : 0; }

  const std::uint8_t* data_;
  std::size_t size_;
  std::size_t pos_ = 0;
};

// Writes a case as the bytes that Reader decodes back to it, to within 2^-32 of each range.
class Writer {
 public:
  void u8(std::uint8_t& x) { bytes.push_back(x); }

  template <typename Kind>
  void kind(Kind& x, Kind) {
    bytes.push_back(x);
  }

  void length(double& x, double lo, double hi) { real(x, lo, hi); }

  void real(double& x, double lo, double hi) {
    bytes.push_back(255);
    const double t = std::clamp((x - lo) / (hi - lo), 0.0, 1.0);
    const auto u = static_cast<std::uint32_t>(std::llround(t * 4294967295.0));
    for (int shift = 24; shift >= 0; shift -= 8) bytes.push_back(static_cast<std::uint8_t>(u >> shift));
  }

  std::vector<std::uint8_t> bytes;
};

enum Target : std::uint8_t { kNear, kFar, kPastLimit, kSpecial, kTargets };
enum BoxKind : std::uint8_t { kNoBox, kPlanes, kRigBox, kBoxKinds };

struct PlaneSpec {
  double polar = 0, azimuth = 0, d = 0;
  std::uint8_t surface = 1;
  double pad_allowance = 0, rigid_allowance = 0;
};

struct CapsuleSpec {
  Vector3d a = Vector3d::Zero(), b = Vector3d::Zero();
  double radius = 0;
};

// A list of capsules, or the swept move of a second FR3 between two joint sets.
struct OtherSpec {
  std::uint8_t swept = 0;
  std::vector<CapsuleSpec> capsules;
  double x = 0, y = 0, yaw = 0;
  VectorXd q_a = VectorXd::Zero(7), q_b = VectorXd::Zero(7);
};

struct Case {
  std::uint8_t params = 0;
  std::uint8_t moved_base = 0;
  Vector3d shift = Vector3d::Zero(), angles = Vector3d::Zero();
  VectorXd q_from = VectorXd::Zero(7);
  Target target = kFar;
  VectorXd values = VectorXd::Zero(7);  // kNear: the step; kFar and kPastLimit: q_to
  std::uint8_t joint = 0, upper_side = 0, special_value = 0;
  double past_by = 0;
  BoxKind box = kNoBox;
  std::vector<PlaneSpec> planes;
  std::array<double, 6> rig_shift{};
  std::array<double, 12> rig_tilt{};
  std::vector<OtherSpec> others;
  double cut = 0.5;  // the point of the committed move that clip must not cut again
  std::uint8_t tuned = 0;  // odd: the four values below replace those of the parameter set
  double joint_limit_margin = 0.0, gripper_clearance = 0.01, approach_gain = 2.0, touch_speed = 0.05;
};

inline constexpr double kPi = 3.141592653589793;

// A joint value: the joint range plus 10% on each side.
inline double joint_lo(int j) { return fr3::kLower[j] - 0.1 * (fr3::kUpper[j] - fr3::kLower[j]); }
inline double joint_hi(int j) { return fr3::kUpper[j] + 0.1 * (fr3::kUpper[j] - fr3::kLower[j]); }

template <typename IO>
void joints(IO& io, VectorXd& q) {
  q.resize(7);
  for (int j = 0; j < 7; ++j) io.real(q(j), joint_lo(j), joint_hi(j));
}

// One field order for Reader and Writer. A count byte is taken modulo its range where it is used.
template <typename IO>
void serialize(IO& io, Case& c) {
  io.u8(c.params);
  io.u8(c.moved_base);
  if (c.moved_base % 2) {
    for (int i = 0; i < 3; ++i) io.length(c.shift(i), -1.0, 1.0);
    for (int i = 0; i < 3; ++i) io.real(c.angles(i), -kPi, kPi);
  }
  joints(io, c.q_from);
  io.kind(c.target, kTargets);
  switch (c.target) {
    case kNear:
      c.values.resize(7);
      for (int j = 0; j < 7; ++j) io.real(c.values(j), -0.05, 0.05);
      break;
    case kFar:
      joints(io, c.values);
      break;
    case kPastLimit:
      joints(io, c.values);
      io.u8(c.joint);
      io.u8(c.upper_side);
      io.real(c.past_by, 0.0, 0.5);
      break;
    default:
      io.u8(c.joint);
      io.u8(c.special_value);
  }
  io.kind(c.box, kBoxKinds);
  if (c.box == kPlanes) {
    auto count = static_cast<std::uint8_t>(c.planes.size());
    io.u8(count);
    c.planes.resize(count % 7);
    for (PlaneSpec& p : c.planes) {
      io.real(p.polar, 0.0, kPi);
      io.real(p.azimuth, -kPi, kPi);
      io.length(p.d, -1.5, 1.5);
      io.u8(p.surface);
      io.length(p.pad_allowance, -0.05, 0.05);
      io.length(p.rigid_allowance, -0.05, 0.05);
    }
  } else if (c.box == kRigBox) {
    for (double& s : c.rig_shift) io.length(s, -0.1, 0.1);
    for (double& t : c.rig_tilt) io.real(t, -0.1, 0.1);
  }
  auto count = static_cast<std::uint8_t>(c.others.size());
  io.u8(count);
  c.others.resize(count % 3);
  for (OtherSpec& o : c.others) {
    io.u8(o.swept);
    if (o.swept % 2) {
      io.length(o.x, -2.0, 2.0);
      io.length(o.y, -2.0, 2.0);
      io.real(o.yaw, -kPi, kPi);
      joints(io, o.q_a);
      joints(io, o.q_b);
    } else {
      auto n = static_cast<std::uint8_t>(o.capsules.empty() ? 0 : o.capsules.size() - 1);
      io.u8(n);
      o.capsules.resize(n % 12 + 1);
      for (CapsuleSpec& s : o.capsules) {
        for (int i = 0; i < 3; ++i) io.length(s.a(i), -1.5, 1.5);
        for (int i = 0; i < 3; ++i) io.length(s.b(i), -1.5, 1.5);
        io.length(s.radius, 0.0, 0.2);
      }
    }
  }
  io.real(c.cut, 0.0, 1.0);
  // Last, so an input that ends after `cut` decodes to the same case as before.
  io.u8(c.tuned);
  if (c.tuned % 2) {
    io.real(c.joint_limit_margin, 0.0, 0.3);
    io.real(c.gripper_clearance, 0.0, 0.1);
    io.real(c.approach_gain, 0.0, 10.0);
    io.real(c.touch_speed, 0.0, 0.5);
  }
}

inline Case decode(const std::uint8_t* data, std::size_t size) {
  Reader in(data, size);
  Case c;
  serialize(in, c);
  return c;
}

inline std::vector<std::uint8_t> encode(Case c) {
  Writer out;
  serialize(out, c);
  return out.bytes;
}

// The straight joint move of a second FR3 whose base is at `base_pose` in the rig frame.
struct ArmMove {
  Eigen::Isometry3d base_pose = Eigen::Isometry3d::Identity();
  VectorXd q_a, q_b;
};

// The arguments of one Guard and one clip call.
struct Scene {
  GuardParams params;
  Eigen::Isometry3d base_pose = Eigen::Isometry3d::Identity();
  std::vector<Plane> planes;
  std::vector<OtherBody> others;
  std::vector<std::optional<ArmMove>> moves;  // per other body: the second-arm move that it sweeps, if any
  VectorXd q_from, q_to;
  double cut = 0.5;
};

inline GuardParams params_of(int i) {
  GuardParams p;
  switch (i % 4) {
    case 1:
      p.path_tolerance = 0.0005;
      p.least_samples = 1;
      p.bisections = 0;
      break;
    case 2:
      p.path_tolerance = 0.002;
      p.bisections = 12;
      p.other_clearance = 0.0;
      break;
    case 3:
      p.other_clearance = 0.1;
      p.swept_spacing = 0.05;
      p.max_swept_samples = 8;
      break;
    default:
      break;
  }
  return p;
}

// The parameter set of a case, with its four tuned values when `tuned` is odd.
inline GuardParams scene_params(const Case& c) {
  GuardParams p = params_of(c.params);
  if (c.tuned % 2) {
    p.joint_limit_margin = c.joint_limit_margin;
    p.gripper_clearance = c.gripper_clearance;
    p.approach_gain = c.approach_gain;
    p.touch_speed = c.touch_speed;
  }
  return p;
}

// Whether the guard must take these parameters: each in its range and finite, and a joint limit margin that leaves
// each FR3 joint a range.
inline bool params_valid(const GuardParams& p) {
  const auto nonnegative = [](double x) { return std::isfinite(x) && x >= 0; };
  const auto positive = [](double x) { return std::isfinite(x) && x > 0; };
  bool out = positive(p.path_tolerance) && p.least_samples >= 1 && p.bisections >= 0 &&
             nonnegative(p.approach_gain) && nonnegative(p.touch_speed) && nonnegative(p.other_clearance) &&
             positive(p.swept_spacing) && p.max_swept_samples >= 1 && nonnegative(p.gripper_clearance) &&
             nonnegative(p.joint_limit_margin);
  for (int j = 0; j < 7 && out; ++j)
    out = fr3::kLower[j] + p.joint_limit_margin <= fr3::kUpper[j] - p.joint_limit_margin;
  return out;
}

// P1: the guard takes valid parameters and refuses the others with std::invalid_argument. Gives the fault, if any.
inline std::optional<std::string> params_refusal(const GuardParams& p) {
  bool took = true;
  try {
    shared_kinematics::Guard(rig_model(), {}, p);
  } catch (const std::invalid_argument&) {
    took = false;
  }
  if (took == params_valid(p)) return std::nullopt;
  std::ostringstream what;
  what.precision(17);
  what << "the guard " << (took ? "takes" : "refuses") << " joint_limit_margin " << p.joint_limit_margin
       << ", gripper_clearance " << p.gripper_clearance << ", approach_gain " << p.approach_gain << ", touch_speed "
       << p.touch_speed;
  return what.str();
}

inline Eigen::Matrix3d turn(double z, double y, double x) {
  return (Eigen::AngleAxisd(z, Vector3d::UnitZ()) * Eigen::AngleAxisd(y, Vector3d::UnitY()) *
          Eigen::AngleAxisd(x, Vector3d::UnitX()))
      .toRotationMatrix();
}

inline Vector3d unit(double polar, double azimuth) {
  return {std::sin(polar) * std::cos(azimuth), std::sin(polar) * std::sin(azimuth), std::cos(polar)};
}

// A rig box around a base at the origin: desk, front, back, left, right, ceiling. The desk is 7 cm below the base,
// clear of the link1 capsule.
inline std::vector<Plane> rig_box(const Case& c) {
  struct Side {
    const char* name;
    Vector3d n;
    double d;
    SideKind kind;
    double pad, rigid;
  };
  const std::array<Side, 6> sides = {{
      {"desk", Vector3d(0, 0, 1), 0.07, SideKind::kSurface, 0.01, -0.005},
      {"front", Vector3d(-1, 0, 0), 0.9, SideKind::kSurface, 0.0, -0.005},
      {"back", Vector3d(1, 0, 0), 0.35, SideKind::kVirtual, 0.0, -0.01},
      {"left", Vector3d(0, -1, 0), 0.7, SideKind::kVirtual, 0.0, -0.01},
      {"right", Vector3d(0, 1, 0), 0.7, SideKind::kVirtual, 0.0, -0.01},
      {"ceiling", Vector3d(0, 0, -1), 1.3, SideKind::kVirtual, 0.0, -0.01},
  }};
  std::vector<Plane> out;
  for (std::size_t i = 0; i < sides.size(); ++i) {
    const Side& s = sides[i];
    const Vector3d n = turn(0.0, c.rig_tilt[2 * i], c.rig_tilt[2 * i + 1]) * s.n;
    out.push_back({s.name, s.kind, n, s.d + c.rig_shift[i], s.pad, s.rigid});
  }
  return out;
}

// The scene of a case. Raises std::invalid_argument when the swept move of a second arm cannot be built.
inline Scene scene_of(const Case& c) {
  Scene s;
  s.params = scene_params(c);
  if (c.moved_base % 2) {
    s.base_pose.linear() = turn(c.angles(0), c.angles(1), c.angles(2));
    s.base_pose.translation() = c.shift;
  }
  s.q_from = c.q_from;
  switch (c.target) {
    case kNear:
      s.q_to = c.q_from + c.values;
      break;
    case kFar:
      s.q_to = c.values;
      break;
    case kPastLimit: {
      s.q_to = c.values;
      const int j = c.joint % 7;
      s.q_to(j) = c.upper_side % 2 ? fr3::kUpper[j] + c.past_by : fr3::kLower[j] - c.past_by;
      break;
    }
    default: {
      s.q_to = c.q_from;
      const int j = c.joint % 7;
      s.q_to(j) = special(c.special_value, joint_lo(j), joint_hi(j));
    }
  }
  if (c.box == kPlanes) {
    for (std::size_t i = 0; i < c.planes.size(); ++i) {
      const PlaneSpec& p = c.planes[i];
      s.planes.push_back({"p" + std::to_string(i), p.surface % 2 ? SideKind::kSurface : SideKind::kVirtual,
                          unit(p.polar, p.azimuth), p.d, p.pad_allowance, p.rigid_allowance});
    }
  } else if (c.box == kRigBox) {
    s.planes = rig_box(c);
  }
  for (const OtherSpec& o : c.others) {
    if (o.swept % 2) {
      Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
      pose.translation() = Vector3d(o.x, o.y, 0.0);
      pose.linear() = turn(o.yaw, 0.0, 0.0);
      s.others.push_back(shared_kinematics::Guard(rig_model(pose), {}, s.params).swept_capsules(o.q_a, o.q_b));
      s.moves.push_back(ArmMove{pose, o.q_a, o.q_b});
    } else {
      OtherBody body;
      for (const CapsuleSpec& cs : o.capsules) body.push_back({cs.a, cs.b, cs.radius});
      s.others.push_back(body);
      s.moves.push_back(std::nullopt);
    }
  }
  s.cut = std::isfinite(c.cut) ? std::clamp(c.cut, 0.0, 1.0) : 0.5;
  return s;
}

}  // namespace clip_fuzz
