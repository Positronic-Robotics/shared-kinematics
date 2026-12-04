// The oracles of the clip fuzz target. O1 checks the result with no geometry. O2 walks the committed move densely
// with its own FK, segment distance and arm model (fr3_shape).
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "clip_case.hpp"

#ifndef SK_FUZZ_URDF
#error "define SK_FUZZ_URDF as the path of data/fr3.urdf"
#endif

namespace clip_fuzz {

using Eigen::Matrix3d;
using shared_kinematics::ClipResult;
using shared_kinematics::Guard;

// ---- XML ----------------------------------------------------------------------------------------------------

inline std::string read_file(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot read " + path);
  std::stringstream text;
  text << file.rdbuf();
  return text.str();
}

// A file of data/, the directory of SK_FUZZ_URDF.
inline std::string data_file(const std::string& name) {
  const std::string urdf = SK_FUZZ_URDF;
  return urdf.substr(0, urdf.find_last_of('/') + 1) + name;
}

inline std::string without_comments(std::string xml) {
  for (std::size_t at = xml.find("<!--"); at != std::string::npos; at = xml.find("<!--", at)) {
    const std::size_t end = xml.find("-->", at);
    if (end == std::string::npos) throw std::runtime_error("an XML comment has no end");
    xml.erase(at, end + 3 - at);
  }
  return xml;
}

// Each element <tag ...>...</tag> or <tag .../> of `xml`, in file order. Two elements of one tag do not nest.
inline std::vector<std::string> elements(const std::string& xml, const std::string& tag) {
  std::vector<std::string> out;
  const std::string open = "<" + tag, close = "</" + tag + ">";
  for (std::size_t at = xml.find(open); at != std::string::npos; at = xml.find(open, at + 1)) {
    const char after = xml[at + open.size()];
    if (!std::isspace(static_cast<unsigned char>(after)) && after != '>' && after != '/') continue;
    const std::size_t head = xml.find('>', at);
    if (head == std::string::npos) throw std::runtime_error("a <" + tag + " tag has no end");
    std::size_t end = head + 1;
    if (xml[head - 1] != '/') {
      const std::size_t closing = xml.find(close, head);
      if (closing == std::string::npos) throw std::runtime_error("a <" + tag + "> element has no " + close);
      end = closing + close.size();
    }
    out.push_back(xml.substr(at, end - at));
  }
  return out;
}

// The value of attribute `name` in the first tag `tag` of `xml`, or "".
inline std::string attribute(const std::string& xml, const std::string& tag, const std::string& name) {
  const std::size_t open = xml.find("<" + tag + " ");
  if (open == std::string::npos) return "";
  const std::string element = xml.substr(open, xml.find('>', open) - open);
  const std::size_t at = element.find(" " + name + "=\"");
  if (at == std::string::npos) return "";
  const std::size_t from = at + name.size() + 3;
  return element.substr(from, element.find('"', from) - from);
}

inline double number(const std::string& text, const std::string& what) {
  std::istringstream in(text);
  double x = 0;
  if (!(in >> x)) throw std::runtime_error(what + " is not a number: '" + text + "'");
  return x;
}

inline Vector3d triple(const std::string& text, const Vector3d& absent) {
  if (text.empty()) return absent;
  std::istringstream in(text);
  Vector3d v;
  if (!(in >> v.x() >> v.y() >> v.z())) throw std::runtime_error("not three numbers: '" + text + "'");
  return v;
}

// ---- FK from a URDF -----------------------------------------------------------------------------------------

struct Frame {
  Matrix3d r = Matrix3d::Identity();
  Vector3d t = Vector3d::Zero();
  Frame then(const Frame& f) const { return {r * f.r, r * f.t + t}; }
  Vector3d of(const Vector3d& p) const { return r * p + t; }
};

inline Matrix3d rpy(double roll, double pitch, double yaw) {
  const double cr = std::cos(roll), sr = std::sin(roll), cp = std::cos(pitch), sp = std::sin(pitch),
               cy = std::cos(yaw), sy = std::sin(yaw);
  Matrix3d m;
  m << cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,  //
      sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,   //
      -sp, cp * sr, cp * cr;
  return m;
}

// Rodrigues: a turn of `angle` about the unit `axis`.
inline Matrix3d rodrigues(const Vector3d& axis, double angle) {
  Matrix3d k;
  k << 0, -axis.z(), axis.y(), axis.z(), 0, -axis.x(), -axis.y(), axis.x(), 0;
  return Matrix3d::Identity() + std::sin(angle) * k + (1 - std::cos(angle)) * k * k;
}

// The origin of the first <origin> tag of `xml`: translation xyz, then fixed-axis roll, pitch, yaw.
inline Frame origin_of(const std::string& xml) {
  const Vector3d angles = triple(attribute(xml, "origin", "rpy"), Vector3d::Zero());
  return {rpy(angles.x(), angles.y(), angles.z()), triple(attribute(xml, "origin", "xyz"), Vector3d::Zero())};
}

// The link tree of a URDF from its root, each link after its parent. The revolute joints are numbered in that order.
class UrdfChain {
 public:
  explicit UrdfChain(const std::string& text) {
    const std::string xml = without_comments(text);
    struct Raw {
      std::string name, parent, child;
      Joint joint;
    };
    std::vector<Raw> raws;
    std::set<std::string> children;
    for (const std::string& block : elements(xml, "joint")) {
      Raw raw{attribute(block, "joint", "name"), attribute(block, "parent", "link"), attribute(block, "child", "link"),
              {}};
      raw.joint.origin = origin_of(block);
      if (attribute(block, "joint", "type") == "revolute") {
        raw.joint.axis = triple(attribute(block, "axis", "xyz"), Vector3d::UnitX()).normalized();
        raw.joint.revolute = 0;  // numbered below, in link order
        const std::string lower = attribute(block, "limit", "lower"), upper = attribute(block, "limit", "upper");
        if (!lower.empty()) raw.joint.lower = number(lower, raw.name + " lower limit");
        if (!upper.empty()) raw.joint.upper = number(upper, raw.name + " upper limit");
      }
      if (!children.insert(raw.child).second) throw std::runtime_error("link " + raw.child + " has two parents");
      raws.push_back(raw);
    }
    std::vector<std::string> roots;
    for (const std::string& block : elements(xml, "link")) {
      const std::string name = attribute(block, "link", "name");
      if (!children.count(name)) roots.push_back(name);
    }
    if (roots.size() != 1) throw std::runtime_error("the URDF has " + std::to_string(roots.size()) + " root links");
    links_ = {roots[0]};
    joints_ = {Joint{}};
    moving_ = {{}};
    for (std::size_t at = 0; at < links_.size(); ++at)
      for (const Raw& raw : raws) {
        if (raw.parent != links_[at]) continue;
        Joint j = raw.joint;
        j.parent = static_cast<int>(at);
        moving_.push_back(moving_[at]);
        if (j.revolute >= 0) {
          j.revolute = static_cast<int>(names_.size());
          names_.push_back(raw.name);
          lower_.push_back(j.lower);
          upper_.push_back(j.upper);
          moving_.back().push_back(j.revolute);
        }
        links_.push_back(raw.child);
        joints_.push_back(j);
      }
    if (links_.size() != raws.size() + 1) throw std::runtime_error("a joint of the URDF is not under its root");
  }

  int joint_count() const { return static_cast<int>(names_.size()); }
  // The revolute joints in their number order, and their limits; a joint with no <limit> has none.
  const std::vector<std::string>& joint_names() const { return names_; }
  VectorXd lower_limits() const { return Eigen::Map<const VectorXd>(lower_.data(), lower_.size()); }
  VectorXd upper_limits() const { return Eigen::Map<const VectorXd>(upper_.data(), upper_.size()); }
  // The revolute joints that move each link.
  const std::vector<std::vector<int>>& moving() const { return moving_; }
  int index_of(const std::string& link) const {
    const auto it = std::find(links_.begin(), links_.end(), link);
    return it == links_.end() ? -1 : static_cast<int>(it - links_.begin());
  }

  // Each link of `links` and the links above it.
  std::vector<bool> with_parents(const std::vector<int>& links) const {
    std::vector<bool> out(links_.size(), false);
    for (int l : links)
      for (; l >= 0 && !out[l]; l = joints_[l].parent) out[l] = true;
    return out;
  }

  int link_count() const { return static_cast<int>(links_.size()); }
  int parent(int link) const { return joints_[link].parent; }

  // The frame of link i > 0 from the frame of its parent.
  Frame frame(int i, const Frame& parent, const VectorXd& q) const {
    const Joint& j = joints_[i];
    Frame f = parent.then(j.origin);
    if (j.revolute >= 0) f.r = f.r * rodrigues(j.axis, q(j.revolute));
    return f;
  }

  // The rig-frame frame of each link, in link order. With `only`, the other frames keep their old value.
  void frames(const Frame& base, const VectorXd& q, std::vector<Frame>& out,
              const std::vector<bool>* only = nullptr) const {
    out.resize(links_.size());
    out[0] = base;
    for (std::size_t i = 1; i < links_.size(); ++i)
      if (!only || (*only)[i]) out[i] = frame(static_cast<int>(i), out[joints_[i].parent], q);
  }

  // For each revolute joint, a bound on the distance from its axis of a point of `link` within `extent` of the link
  // origin; 0 for a joint that does not move the link.
  VectorXd reach(int link, double extent) const {
    VectorXd out = VectorXd::Zero(joint_count());
    for (int l = link; l > 0; l = joints_[l].parent) {
      if (joints_[l].revolute >= 0) out(joints_[l].revolute) = extent;
      extent += joints_[l].origin.t.norm();
    }
    return out;
  }

 private:
  // The joint above a link.
  struct Joint {
    int parent = -1;
    Frame origin;
    int revolute = -1;
    Vector3d axis = Vector3d::UnitZ();
    double lower = -std::numeric_limits<double>::infinity(), upper = std::numeric_limits<double>::infinity();
  };

  std::vector<std::string> links_;
  std::vector<Joint> joints_;
  std::vector<std::vector<int>> moving_;
  std::vector<std::string> names_;
  std::vector<double> lower_, upper_;
};

// The URDF that the FR3 driver reports, as the core reads it.
inline const UrdfChain& fr3_urdf() {
  static const UrdfChain chain(read_file(SK_FUZZ_URDF));
  return chain;
}

// The FR3 arm of franka_description with its self-collision links <link>_sc. O2 reads its FK from it.
inline const UrdfChain& franka_urdf() {
  static const UrdfChain chain(read_file(data_file("franka_description/fr3_sc.urdf")));
  return chain;
}

// ---- The arm model of O2 ------------------------------------------------------------------------------------

// A capsule on a link of the O2 chain: the segment [a, b] in link axes, grown by `radius`.
struct Part {
  std::string name;
  int link = 0;
  Vector3d a = Vector3d::Zero(), b = Vector3d::Zero();
  double radius = 0.0;
  bool pad = false;       // a pad may pass a side by the pad allowance of that side
  bool in_planes = true;  // false for a part that no joint moves
};

// Two groups of self capsules that keep a clearance.
struct PartPair {
  std::string name;
  std::vector<int> a, b;
  double clearance = 0.0;  // m
  bool gripper = false;    // the pair keeps GuardParams::gripper_clearance in place of `clearance`
  bool skipped = false;    // the SRDF skips the pair: the links cannot meet inside the joint limits
};

// The arm model of O2: the self capsules (each named by its group), the self pairs, and the bounded bodies.
struct ArmShape {
  std::vector<Part> self;
  std::vector<PartPair> pairs;
  std::vector<Part> bodies;
};

// The hand-checked part of the O2 model: what franka_description does not hold.
namespace fr3_table {
// The least clearance of an FR3 self pair, m: positronic-franka 0.12.3. The FR3 reflex stopped moves at 0.064 m.
inline constexpr double kSelfClearance = 0.09;
// The gripper of the C++ test model on the flange link8: a rigid capsule on the flange z axis from 0.01 m to 0.11 m,
// 0.045 m in radius, and the pad point 0.155 m out, where the closed pads of a 2F-85 meet.
inline constexpr const char* kFlange = "link8";
// The gripper joins the self pairs as this group, as load_arm(..., gripper_self_pairs=True) does on a rig.
inline constexpr const char* kGripperGroup = "gripper";
inline constexpr double kGripperFrom = 0.01, kGripperTo = 0.11, kGripperRadius = 0.045, kPadPoint = 0.155;
}  // namespace fr3_table

// The self capsules of each link <name>_sc of franka_description: a cylinder and its two end spheres each.
inline std::vector<Part> sc_capsules(const UrdfChain& urdf, const std::string& xml) {
  std::vector<Part> out;
  const std::string suffix = "_sc";
  for (const std::string& link : elements(xml, "link")) {
    const std::string name = attribute(link, "link", "name");
    if (name.size() <= suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
      continue;
    const std::string owner = name.substr(0, name.size() - suffix.size());
    const std::vector<std::string> solids = elements(link, "collision");
    if (solids.size() % 3 != 0) throw std::runtime_error(name + " does not hold a cylinder and two spheres per capsule");
    for (std::size_t i = 0; i < solids.size(); i += 3) {
      const std::string what = name + " capsule " + std::to_string(i / 3);
      const std::string &cylinder = solids[i], &first = solids[i + 1], &second = solids[i + 2];
      if (attribute(cylinder, "cylinder", "radius").empty() || attribute(first, "sphere", "radius").empty() ||
          attribute(second, "sphere", "radius").empty())
        throw std::runtime_error(what + " is not a cylinder and two spheres");
      const double radius = number(attribute(cylinder, "cylinder", "radius"), what + " radius");
      const double length = number(attribute(cylinder, "cylinder", "length"), what + " length");
      const Frame axes = origin_of(cylinder);
      Part part{owner, urdf.index_of(name), origin_of(first).t, origin_of(second).t, radius};
      if (part.link < 0) throw std::runtime_error("the chain has no link " + name);
      const Vector3d along = part.b - part.a;
      const bool fits = number(attribute(first, "sphere", "radius"), what) == radius &&
                        number(attribute(second, "sphere", "radius"), what) == radius &&
                        std::abs(along.norm() - length) < 1e-9 && (0.5 * (part.a + part.b) - axes.t).norm() < 1e-9 &&
                        along.cross(axes.r.col(2)).norm() < 1e-9;
      if (!fits) throw std::runtime_error(what + ": the spheres are not the ends of the cylinder");
      part.in_planes = !urdf.moving()[part.link].empty();
      out.push_back(part);
    }
  }
  return out;
}

// The link pairs that the disable_collisions rows of an SRDF name, each in name order.
inline std::set<std::pair<std::string, std::string>> srdf_skipped(const std::string& srdf) {
  std::set<std::pair<std::string, std::string>> out;
  for (const std::string& row : elements(without_comments(srdf), "disable_collisions")) {
    const std::string a = attribute(row, "disable_collisions", "link1"), b = attribute(row, "disable_collisions", "link2");
    out.insert({std::min(a, b), std::max(a, b)});
  }
  return out;
}

// Every pair of self groups with two or more joints between them, each checked on its own. A pair with the gripper
// keeps the gripper clearance. An arm pair that the SRDF does not skip keeps `clearance`; a skipped pair keeps 0, so
// its capsules may not meet.
inline std::vector<PartPair> every_pair(const UrdfChain& urdf, const std::vector<Part>& parts,
                                        const std::set<std::pair<std::string, std::string>>& skipped,
                                        double clearance) {
  std::vector<std::string> groups;
  std::vector<int> link;
  for (const Part& p : parts)
    if (std::find(groups.begin(), groups.end(), p.name) == groups.end()) groups.push_back(p.name), link.push_back(p.link);
  const auto joints_between = [&](int a, int b) {
    const auto &x = urdf.moving()[a], &y = urdf.moving()[b];
    int n = 0;
    for (int j : x) n += std::find(y.begin(), y.end(), j) == y.end();
    for (int j : y) n += std::find(x.begin(), x.end(), j) == x.end();
    return n;
  };
  std::vector<PartPair> out;
  for (std::size_t i = 0; i < groups.size(); ++i)
    for (std::size_t j = i + 1; j < groups.size(); ++j) {
      if (joints_between(link[i], link[j]) < 2) continue;
      PartPair pair{groups[i] + "-" + groups[j], {}, {}, 0.0, false, false};
      if (groups[i] == fr3_table::kGripperGroup || groups[j] == fr3_table::kGripperGroup)
        pair.gripper = true;
      else if (skipped.count({std::min(groups[i], groups[j]), std::max(groups[i], groups[j])}))
        pair.skipped = true;
      else
        pair.clearance = clearance;
      for (int k = 0; k < static_cast<int>(parts.size()); ++k) {
        if (parts[k].name == groups[i]) pair.a.push_back(k);
        if (parts[k].name == groups[j]) pair.b.push_back(k);
      }
      out.push_back(pair);
    }
  return out;
}

// The FR3 model of O2: the capsules of the franka_description <link>_sc links, the skipped pairs of its SRDF, and the
// table above. The bodies are the self capsules and the gripper of the table, as the C++ test model has them. The
// gripper also joins the self pairs.
inline ArmShape fr3_shape(const UrdfChain& urdf, const std::string& urdf_xml, const std::string& srdf_xml) {
  using namespace fr3_table;
  ArmShape out;
  out.self = sc_capsules(urdf, without_comments(urdf_xml));
  out.bodies = out.self;
  const int flange = urdf.index_of(kFlange);
  if (flange < 0) throw std::runtime_error(std::string("the chain has no link ") + kFlange);
  const Part gripper{"gripper", flange, kGripperFrom * Vector3d::UnitZ(), kGripperTo * Vector3d::UnitZ(),
                     kGripperRadius, false, true};
  const Part pads{"pads", flange, kPadPoint * Vector3d::UnitZ(), kPadPoint * Vector3d::UnitZ(), 0.0, true, true};
  out.bodies.push_back(gripper);
  out.bodies.push_back(pads);
  for (Part part : {gripper, pads}) {
    part.name = kGripperGroup;
    out.self.push_back(part);
  }
  out.pairs = every_pair(urdf, out.self, srdf_skipped(srdf_xml), kSelfClearance);
  return out;
}

inline const ArmShape& fr3_shape() {
  static const ArmShape shape = fr3_shape(franka_urdf(), read_file(data_file("franka_description/fr3_sc.urdf")),
                                          read_file(data_file("franka_description/fr3.srdf")));
  return shape;
}

// ---- Distances ----------------------------------------------------------------------------------------------

// Long double holds the difference of two coordinates near the double limit.
using Point = Eigen::Matrix<long double, 3, 1>;

inline long double point_to_segment(const Point& p, const Point& a, const Point& b) {
  const Point ab = b - a;
  const long double len2 = ab.squaredNorm();
  const long double t = len2 > 0 ? std::clamp((p - a).dot(ab) / len2, 0.0L, 1.0L) : 0.0L;
  return (a + t * ab - p).norm();
}

// The least distance of two segments: the four end-to-segment distances, or the interior closest pair.
inline double segment_distance(const Vector3d& p0d, const Vector3d& p1d, const Vector3d& q0d, const Vector3d& q1d) {
  const Point p0 = p0d.cast<long double>(), p1 = p1d.cast<long double>(), q0 = q0d.cast<long double>(),
              q1 = q1d.cast<long double>();
  long double best = std::min({point_to_segment(p0, q0, q1), point_to_segment(p1, q0, q1),
                               point_to_segment(q0, p0, p1), point_to_segment(q1, p0, p1)});
  const Point u = p1 - p0, v = q1 - q0, w = p0 - q0;
  const long double a = u.dot(u), b = u.dot(v), c = v.dot(v), d = u.dot(w), e = v.dot(w);
  const long double det = a * c - b * b;
  if (det > 1e-14L * a * c && det > 0) {
    const long double s = (b * e - c * d) / det, t = (a * e - b * d) / det;
    if (s > 0 && s < 1 && t > 0 && t < 1) best = std::min(best, (w + s * u - t * v).norm());
  }
  return static_cast<double>(best);
}

// ---- O2 -----------------------------------------------------------------------------------------------------

// The checks of the guard in rig-frame geometry from the O2 FK and model: self pairs, part-side pairs, part-other
// pairs.
class Geometry {
 public:
  Geometry(const UrdfChain& urdf, const ArmShape& shape, const Scene& scene) : urdf_(urdf) {
    base_.r = scene.base_pose.linear();
    base_.t = scene.base_pose.translation();
    frames_.resize(urdf.link_count());
    stamps_.assign(urdf.link_count(), -1);
    const auto end_of = [&](const Part& p) {
      return End{p.link, p.a, p.b, p.radius, urdf.reach(p.link, std::max(p.a.norm(), p.b.norm()))};
    };
    for (const PartPair& pair : shape.pairs) {
      Check k{kSelf, pair.gripper ? scene.params.gripper_clearance : pair.clearance, {}, {}, -1, "self " + pair.name};
      for (int i : pair.a) k.a.push_back(end_of(shape.self[i]));
      for (int j : pair.b) k.b.push_back(end_of(shape.self[j]));
      checks_.push_back(k);
    }
    for (const Plane& p : scene.planes) {
      const double norm = p.n.norm();
      planes_.push_back({p.n / norm, p.d / norm});
      for (const Part& b : shape.bodies) {
        if (!b.in_planes) continue;
        const double limit = -(b.pad ? p.pad_allowance : p.rigid_allowance);
        checks_.push_back({kPlane, limit, {end_of(b)}, {}, static_cast<int>(planes_.size()) - 1, p.name + " " + b.name});
      }
    }
    for (const OtherBody& other : scene.others) {
      others_.push_back(tree_of(other));
      for (const Part& b : shape.bodies)
        checks_.push_back({kOther, scene.params.other_clearance, {end_of(b)}, {}, static_cast<int>(others_.size()) - 1,
                           "other " + std::to_string(others_.size() - 1) + " " + b.name});
    }
    nearest_.assign(checks_.size(), -1);
  }

  int count() const { return static_cast<int>(checks_.size()); }
  double limit(int k) const { return checks_[k].limit; }
  // "self <pair>", "<side> <body>" or "other <index> <body>".
  const std::string& name(int k) const { return checks_[k].name; }

  // The most that check k changes per unit of the move fraction on the move dq: on each side, the fastest point.
  double rate(int k, const VectorXd& dq) const {
    const auto fastest = [&](const std::vector<End>& side) {
      double r = 0.0;
      for (const End& e : side) r = std::max(r, e.reach.dot(dq.cwiseAbs()));
      return r;
    };
    return fastest(checks_[k].a) + fastest(checks_[k].b);
  }

  // value() computes the frames that it reads, at the last pose.
  void pose(const VectorXd& q) const {
    q_ = q;
    ++pose_;
  }

  // The value of check k at the last pose.
  double value(int k) const {
    const Check& c = checks_[k];
    const auto at = [&](const End& e) { return std::make_pair(frame(e.link).of(e.a), frame(e.link).of(e.b)); };
    if (c.kind == kSelf) {
      double least = std::numeric_limits<double>::infinity();
      for (const End& ea : c.a)
        for (const End& eb : c.b) {
          const auto [a0, a1] = at(ea);
          const auto [b0, b1] = at(eb);
          least = std::min(least, segment_distance(a0, a1, b0, b1) - ea.radius - eb.radius);
        }
      return least;
    }
    const End& e = c.a[0];
    const auto [p0, p1] = at(e);
    if (c.kind == kPlane) {
      const auto& [n, d] = planes_[c.index];
      return std::min(n.dot(p0), n.dot(p1)) + d - e.radius;
    }
    return least_to(others_[c.index], p0, p1, e.radius, nearest_[k]);
  }

 private:
  enum Kind { kSelf, kPlane, kOther };
  struct End {
    int link;
    Vector3d a, b;
    double radius;
    VectorXd reach;  // per joint, the farthest of a and b from the joint axis
  };
  struct Check {
    Kind kind;
    double limit;
    std::vector<End> a, b;  // b is empty for a plane or another body
    int index;              // the plane or the other body
    std::string name;
  };
  struct Ball {
    Vector3d a, b;
    double radius;
    Vector3d center;
    double bound;  // the farthest point of the capsule from center
  };
  // A node of a bounding-sphere tree over the balls [from, to): their centers lie within `spread` of `center`, and
  // `reach` is their largest bound. A leaf has no children.
  struct Node {
    Vector3d center;
    double spread, reach;
    int from, to;
    int left = -1, right = -1;
  };
  // The capsules of another body: the finite balls in a tree, and the others, which the tree never skips.
  struct Tree {
    std::vector<Ball> balls;
    std::vector<Node> nodes;  // nodes[0] is the root
    std::vector<Ball> loose;
  };

  static constexpr int kLeafBalls = 4;
  static constexpr double kNodeMargin = 1e-9;

  static Tree tree_of(const OtherBody& other) {
    Tree t;
    for (const WorldCapsule& w : other) {
      const Ball ball{w.a, w.b, w.radius, 0.5 * (w.a + w.b), 0.5 * (w.b - w.a).stableNorm() + w.radius};
      const bool finite = ball.a.allFinite() && ball.b.allFinite() && std::isfinite(ball.bound);
      (finite ? t.balls : t.loose).push_back(ball);
    }
    if (!t.balls.empty()) grow(t, 0, static_cast<int>(t.balls.size()));
    return t;
  }

  // Adds the node of the balls [from, to) and its subtree; returns its index.
  static int grow(Tree& t, int from, int to) {
    Vector3d low = t.balls[from].center, high = low;
    for (int j = from; j < to; ++j) {
      low = low.cwiseMin(t.balls[j].center);
      high = high.cwiseMax(t.balls[j].center);
    }
    Node n{0.5 * (low + high), 0.0, -std::numeric_limits<double>::infinity(), from, to};
    for (int j = from; j < to; ++j) {
      n.spread = std::max(n.spread, (t.balls[j].center - n.center).stableNorm());
      n.reach = std::max(n.reach, t.balls[j].bound);
    }
    // A margin far above the rounding of the center distances keeps each skip of a node sound.
    n.spread = n.spread * (1 + kNodeMargin) + kNodeMargin * (1 + n.center.cwiseAbs().maxCoeff());
    const int at = static_cast<int>(t.nodes.size());
    t.nodes.push_back(n);
    if (to - from > kLeafBalls) {
      int axis = 0;
      (high - low).maxCoeff(&axis);
      const int mid = from + (to - from) / 2;
      std::nth_element(t.balls.begin() + from, t.balls.begin() + mid, t.balls.begin() + to,
                       [axis](const Ball& x, const Ball& y) { return x.center(axis) < y.center(axis); });
      const int left = grow(t, from, mid), right = grow(t, mid, to);
      t.nodes[at].left = left;
      t.nodes[at].right = right;
    }
    return at;
  }

  // The frame of a link at the last pose, computed at its first read. A link that no joint moves keeps its first frame.
  const Frame& frame(int link) const {
    if (stamps_[link] != pose_ && !(stamps_[link] >= 0 && urdf_.moving()[link].empty())) {
      frames_[link] = link == 0 ? base_ : urdf_.frame(link, frame(urdf_.parent(link)), q_);
      stamps_[link] = pose_;
    }
    return frames_[link];
  }

  // The least clearance of the capsule [p0, p1] grown by `radius` to the capsules of `tree`. The ball `nearest` gave
  // the least clearance at the sample before, so it goes first; then it is the ball of this sample.
  double least_to(const Tree& tree, const Vector3d& p0, const Vector3d& p1, double radius, int& nearest) const {
    double least = std::numeric_limits<double>::infinity();
    const Vector3d center = 0.5 * (p0 + p1);
    const double bound = 0.5 * (p1 - p0).norm() + radius;
    // Lower bounds from the bounding spheres; NaN or infinite bounds skip nothing. The reach comes last: a reach
    // far above the distances (a capsule of 1e300 m) gives the same bound to a node and to each of its balls.
    const auto below = [&](const Node& n) {
      return ((center - n.center).stableNorm() * (1 - kNodeMargin) - n.spread - bound) - n.reach;
    };
    // Lowers `least` to the clearance to w when that is less; true when it does.
    const auto lowers_least = [&](const Ball& w) {
      if ((center - w.center).stableNorm() - bound - w.bound >= least) return false;
      const double v = segment_distance(p0, p1, w.a, w.b) - radius - w.radius;
      if (!(v < least)) return false;
      least = v;
      return true;
    };
    const int first = nearest;
    if (first >= 0) lowers_least(tree.balls[first]);
    for (const Ball& w : tree.loose) lowers_least(w);
    // Depth first, the nearer child first, so that `least` falls early and skips most nodes.
    stack_.clear();
    if (!tree.nodes.empty()) stack_.push_back({0, -std::numeric_limits<double>::infinity()});
    while (!stack_.empty()) {
      const auto [k, lower] = stack_.back();
      stack_.pop_back();
      if (lower >= least) continue;
      const Node& n = tree.nodes[k];
      if (n.left < 0) {
        for (int j = n.from; j < n.to; ++j)
          if (j != first && lowers_least(tree.balls[j])) nearest = j;
        continue;
      }
      const Node &l = tree.nodes[n.left], &r = tree.nodes[n.right];
      const double to_l = below(l), to_r = below(r);
      if (to_l < to_r) {
        stack_.push_back({n.right, to_r});
        stack_.push_back({n.left, to_l});
      } else {
        stack_.push_back({n.left, to_l});
        stack_.push_back({n.right, to_r});
      }
    }
    return least;
  }

  const UrdfChain& urdf_;
  Frame base_;
  std::vector<std::pair<Vector3d, double>> planes_;
  std::vector<Tree> others_;
  std::vector<Check> checks_;
  mutable VectorXd q_;
  mutable long pose_ = 0;
  mutable std::vector<Frame> frames_;
  mutable std::vector<long> stamps_;  // per link, the pose of its frame in frames_
  mutable std::vector<int> nearest_;  // per check of another body, the ball that gave its last value; -1 before
  mutable std::vector<std::pair<int, double>> stack_;  // the nodes that value() still reads, with their lower bounds
};

// Between two O2 samples a check falls at most this far below the lower of floor - tolerance and the first sample, m.
inline constexpr double kSampleSpacing = 1e-4;

// The move fraction from a sample of a check at `margin` above its floor to the next sample. The check changes at
// most `rate` per unit fraction, so on that step it falls at most max(margin + tolerance, kSampleSpacing).
inline double sample_step(double margin, double tolerance, double rate) {
  if (!(rate > 0)) return std::numeric_limits<double>::infinity();
  return std::max(margin + tolerance, kSampleSpacing) / rate;
}

struct Sweep {
  bool finite = true;
  double worst = std::numeric_limits<double>::infinity();      // the least value - floor over the samples
  double worst_at = 0.0;                                       // the move fraction of that sample
  double certified = std::numeric_limits<double>::infinity();  // a lower bound of value - floor on the whole move
  std::vector<double> least, least_at;                         // per check: the least value - floor, and where
};

// Walks the straight move from q_from to q_to and reads each check again after its sample_step.
template <typename Checks>
Sweep sweep(const Checks& g, const VectorXd& q_from, const VectorXd& q_to, double tolerance) {
  Sweep out;
  const int n = g.count();
  if (n == 0) return out;
  const VectorXd dq = q_to - q_from;
  std::vector<double> floors(n), rates(n), next(n, 0.0);
  out.least.assign(n, std::numeric_limits<double>::infinity());
  out.least_at.assign(n, 0.0);
  g.pose(q_from);
  for (int k = 0; k < n; ++k) {
    floors[k] = std::min(g.value(k), g.limit(k));
    rates[k] = g.rate(k, dq);
  }
  constexpr double inf = std::numeric_limits<double>::infinity();
  double s = 0.0;
  VectorXd q = q_from;
  while (true) {
    q = q_from + s * dq;
    g.pose(q);
    for (int k = 0; k < n; ++k) {
      if (next[k] > s) continue;
      const double v = g.value(k);
      if (std::isnan(v) || v == -inf || !std::isfinite(floors[k])) {
        out.finite = false;
        return out;
      }
      const double margin = v - floors[k];
      if (margin < out.least[k]) {
        out.least[k] = margin;
        out.least_at[k] = s;
      }
      if (margin < out.worst) {
        out.worst = margin;
        out.worst_at = s;
      }
      const double step = sample_step(margin, tolerance, rates[k]);
      out.certified = std::min(out.certified, margin - rates[k] * std::min(step, 1.0 - s));
      next[k] = s + step;
    }
    if (s >= 1.0) break;
    s = std::min(1.0, *std::min_element(next.begin(), next.end()));
  }
  return out;
}

// ---- The swept move of a second arm ------------------------------------------------------------------------

// O2 places the second arm at samples of its move where no point moves farther than this between two samples, m.
inline constexpr double kArmSpacing = 0.001;
// A longer move gets fewer samples than its spacing asks: each sample check stays sound, only sparser.
inline constexpr double kMostArmSamples = 100000;
// A body of the second arm may reach this far out of the swept capsules, m: rounding.
inline constexpr double kCoverTolerance = 1e-9;

// How far a capsule [a, b] grown by `radius` reaches out of capsule w; 0 or less when w holds it. The distance to a
// segment is convex, so the farthest point of [a, b] from w is an end.
inline double outside(const Vector3d& a, const Vector3d& b, double radius, const WorldCapsule& w) {
  const auto to_segment = [&](const Vector3d& p) {
    const Vector3d ab = w.b - w.a;
    const double len2 = ab.squaredNorm();
    const double t = len2 > 0 ? std::clamp((p - w.a).dot(ab) / len2, 0.0, 1.0) : 0.0;
    return (w.a + t * ab - p).norm();
  };
  return std::max(to_segment(a), to_segment(b)) + radius - w.radius;
}

struct Cover {
  double excess = -std::numeric_limits<double>::infinity();  // the farthest that a body reaches out of the capsules
  double at = 0.0;                                           // the move fraction of that sample
  std::string body;
};

// The later samples at which a capsule surely still holds a body that reaches `held` out of it now; each sample moves a
// point of the body at most `travel`. Half of the tolerance and half of the room absorb rounding.
inline int samples_held(double held, double travel, int steps) {
  const double room = 0.5 * kCoverTolerance - held;
  if (!(room > 0)) return 0;
  if (!(travel > 0)) return steps;
  return static_cast<int>(std::min(0.5 * room / travel, static_cast<double>(steps)));
}

// Lowers `least` to the least excess of [a, b] grown by `radius` over the capsules [from, to), and sets `holder` to
// that capsule. Stops once `least` is at most `enough`.
inline void find_holder(const Vector3d& a, const Vector3d& b, double radius, const OtherBody& capsules,
                        std::size_t from, std::size_t to, double enough, double& least, std::size_t& holder) {
  for (std::size_t j = from; j < to && least > enough; ++j) {
    const double e = outside(a, b, radius, capsules[j]);
    if (e < least) {
      least = e;
      holder = j;
    }
  }
}

// A body whose holder is known to hold it for fewer samples than this looks for a roomier holder.
inline constexpr int kShortHold = 64;
// The swept capsules come in move order, so cover looks for a roomier holder this many list places either side.
inline constexpr int kNearHolders = 16;

// How far the bodies of the second arm reach out of `capsules` over the arm's move, from the O2 FK and model: at each
// sample, each body must lie in one capsule. Cover skips each sample at which samples_held shows that every body stays
// in its holder; a body that no capsule holds is never skipped, so the result is that of a check of every sample.
inline Cover cover(const UrdfChain& urdf, const ArmShape& shape, const ArmMove& move, const OtherBody& capsules) {
  constexpr double kNone = std::numeric_limits<double>::infinity();
  Cover out;
  const VectorXd dq = move.q_b - move.q_a;
  if (!dq.allFinite()) return out;
  std::vector<VectorXd> reach;
  double longest = 0.0;
  for (const Part& b : shape.bodies) {
    reach.push_back(urdf.reach(b.link, std::max(b.a.norm(), b.b.norm())));
    longest = std::max(longest, reach.back().dot(dq.cwiseAbs()));
  }
  const int steps = static_cast<int>(std::clamp(std::ceil(longest / kArmSpacing), 1.0, kMostArmSamples));
  std::vector<double> travel;  // per body, the most that a point moves from one sample to the next
  for (const VectorXd& r : reach) travel.push_back(r.dot(dq.cwiseAbs() / steps));
  const Frame base{move.base_pose.linear(), move.base_pose.translation()};
  std::vector<int> links;
  for (const Part& b : shape.bodies) links.push_back(b.link);
  const std::vector<bool> moved = urdf.with_parents(links);
  std::vector<Frame> f;
  std::vector<std::size_t> holder(shape.bodies.size(), 0);  // the capsule that held each body at its last sample
  std::vector<int> due(shape.bodies.size(), 0);            // per body, the first sample that its holder may not hold
  for (int k = 0; k <= steps; k = *std::min_element(due.begin(), due.end())) {
    const double s = static_cast<double>(k) / steps;
    urdf.frames(base, move.q_a + s * dq, f, &moved);
    for (std::size_t i = 0; i < shape.bodies.size(); ++i) {
      const Part& b = shape.bodies[i];
      const Vector3d p0 = f[b.link].of(b.a), p1 = f[b.link].of(b.b);
      double held = holder[i] < capsules.size() ? outside(p0, p1, b.radius, capsules[holder[i]]) : kNone;
      if (!(held <= kCoverTolerance)) {
        held = kNone;
        find_holder(p0, p1, b.radius, capsules, 0, capsules.size(), kCoverTolerance, held, holder[i]);
        if (held > out.excess) out = {held, s, b.name};
      }
      if (held <= kCoverTolerance && due[i] <= k && samples_held(held, travel[i], steps) < kShortHold) {
        const std::size_t last = holder[i], near = kNearHolders;
        find_holder(p0, p1, b.radius, capsules, last > near ? last - near : 0, std::min(capsules.size(), last + near + 1),
                    -kNone, held, holder[i]);
      }
      due[i] = std::max(due[i], k + 1 + samples_held(held, travel[i], steps));
    }
  }
  return out;
}

// ---- The run ------------------------------------------------------------------------------------------------

enum class Oracle { kO1, kO2 };

inline const char* name(Oracle o) { return o == Oracle::kO1 ? "O1" : "O2"; }

struct Finding {
  Oracle oracle;
  std::string what;
  bool known = false;  // a defect that a named case in tests/test_fuzz_cases.cpp records
};

inline bool inside_limits(const VectorXd& q, const VectorXd& lower, const VectorXd& upper) {
  return (q.array() >= lower.array()).all() && (q.array() <= upper.array()).all();
}

inline std::string text(const VectorXd& q) {
  std::ostringstream out;
  out.precision(17);
  out << q.transpose();
  return out.str();
}

// The core may read a check up to this much higher than the oracle: the #32 parallel test of the FR3 pairs.
inline constexpr double kSlack = 1e-4;

// The O2 checks that a named case in tests/test_fuzz_cases.cpp records as a known defect.
inline const std::vector<std::string> kKnownChecks = {"self link1-link3", "self link2-link6", "self link3-link7"};

// O1 and O2 on one clip result.
inline std::vector<Finding> check(const Guard& guard, const Scene& s, const ClipResult& r) {
  std::vector<Finding> out;
  // The joint limits of the URDF that the driver reports.
  const VectorXd lower = fr3_urdf().lower_limits(), upper = fr3_urdf().upper_limits();
  if (r.q.size() != s.q_from.size() || !r.q.allFinite()) return {{Oracle::kO1, "the target is not 7 finite joints"}};
  if (!(r.fraction >= 0.0 && r.fraction <= 1.0)) out.push_back({Oracle::kO1, "fraction is outside [0, 1]"});
  const bool named = !r.bound_sides.empty() || !r.others_bound.empty() || r.self_bound;
  if (r.fraction < 1.0 && !named) out.push_back({Oracle::kO1, "the move stops and names no binding check"});
  for (int k : r.others_bound)
    if (k < 0 || k >= static_cast<int>(s.others.size())) out.push_back({Oracle::kO1, "others_bound names no other body"});
  for (const std::string& side : r.bound_sides)
    if (std::none_of(s.planes.begin(), s.planes.end(), [&](const Plane& p) { return p.name == side; }))
      out.push_back({Oracle::kO1, "bound_sides names no side: " + side});
  // Clip walks to q_to kept the margin inside each joint limit, or no further out than q_from.
  const VectorXd margin = VectorXd::Constant(s.q_from.size(), s.params.joint_limit_margin);
  const VectorXd lowest = (lower + margin).cwiseMin(s.q_from), highest = (upper - margin).cwiseMax(s.q_from);
  const VectorXd target = s.q_to.cwiseMax(lowest).cwiseMin(highest);
  if (!r.slid) {
    const VectorXd on_move = s.q_from + r.fraction * (target - s.q_from);
    const double scale = 1.0 + (target - s.q_from).cwiseAbs().maxCoeff();
    if ((r.q - on_move).cwiseAbs().maxCoeff() > 1e-12 * scale)
      out.push_back({Oracle::kO1, "an unslid target is off the move: " + text(r.q)});
  } else if (r.fraction >= 1.0) {
    out.push_back({Oracle::kO1, "the target slid on a move that did not stop"});
  }
  if (!inside_limits(r.q, lowest, highest)) out.push_back({Oracle::kO1, "the target is past a joint limit: " + text(r.q)});

  // The capsules of a second arm hold its whole move, so a clearance to them is a clearance to the arm.
  for (std::size_t k = 0; k < s.moves.size(); ++k) {
    if (!s.moves[k]) continue;
    const Cover c = cover(franka_urdf(), fr3_shape(), *s.moves[k], s.others[k]);
    if (c.excess > kCoverTolerance) {
      std::ostringstream what;
      what << "the swept capsules of other body " << k << " leave " << c.body << " of the second arm out by "
           << c.excess * 1e3 << " mm at fraction " << c.at;
      out.push_back({Oracle::kO2, what.str()});
    }
  }
  // The SRDF skips a pair because the links cannot meet inside the joint limits. From a start past them, O2 does not
  // check that pair.
  ArmShape shape = fr3_shape();
  if (!inside_limits(s.q_from, lower, upper))
    shape.pairs.erase(std::remove_if(shape.pairs.begin(), shape.pairs.end(), [](const PartPair& p) { return p.skipped; }),
                      shape.pairs.end());
  const Geometry geometry(franka_urdf(), shape, s);
  const Sweep committed = sweep(geometry, s.q_from, r.q, s.params.path_tolerance);
  if (!committed.finite) {
    out.push_back({Oracle::kO2, "a check of an accepted scene is not finite"});
    return out;
  }
  const double deepest = -s.params.path_tolerance - kSlack;
  for (int k = 0; k < geometry.count(); ++k) {
    if (!(committed.least[k] < deepest)) continue;
    std::ostringstream what;
    what << geometry.name(k) << ": the committed move goes " << -committed.least[k] * 1e3
         << " mm below a floor at fraction " << committed.least_at[k];
    const bool known = std::find(kKnownChecks.begin(), kKnownChecks.end(), geometry.name(k)) != kKnownChecks.end();
    out.push_back({Oracle::kO2, what.str(), known});
  }
  // Every check stays above its floor on the committed move, so a walk of clip on any part of it cannot stop.
  if (committed.certified > kSlack) {
    for (double u : {1.0, s.cut}) {
      // Rounding can put a point of the move 1 ulp past a joint limit, where clip clamps it.
      const VectorXd part = (s.q_from + u * (r.q - s.q_from)).cwiseMax(lowest).cwiseMin(highest);
      if (guard.clip(s.q_from, part, s.others).q != part)
        out.push_back({Oracle::kO1, "clip cuts the committed move again at fraction " + std::to_string(u)});
    }
  }
  return out;
}

// Whether clip must take this scene: finite inputs of normal size, so the sample count fits an int.
inline bool normal_size(const Scene& s) {
  const auto small = [](const auto& x, double most) { return x.allFinite() && x.cwiseAbs().maxCoeff() <= most; };
  if (!small(s.q_from, 10.0) || !small(s.q_to, 10.0) || !small(s.base_pose.translation(), kGeometryBound))
    return false;
  for (const OtherBody& o : s.others)
    for (const WorldCapsule& w : o)
      if (!small(w.a, kGeometryBound) || !small(w.b, kGeometryBound) ||
          !(std::isfinite(w.radius) && w.radius >= 0))
        return false;
  return true;
}

// Builds the scene and the guard, runs clip, and checks it. A scene that the guard refuses gives no finding.
inline std::vector<Finding> run(const Case& c) {
  Scene s;
  std::optional<Guard> guard;
  try {
    s = scene_of(c);
    guard.emplace(rig_model(s.base_pose), s.planes, s.params);
  } catch (const std::invalid_argument&) {
    return {};
  }
  ClipResult r;
  try {
    r = guard->clip(s.q_from, s.q_to, s.others);
  } catch (const std::invalid_argument& e) {
    if (normal_size(s)) return {{Oracle::kO1, std::string("clip refuses a scene of normal size: ") + e.what()}};
    return {};
  } catch (const std::exception& e) {
    return {{Oracle::kO1, std::string("clip raises a type other than std::invalid_argument: ") + e.what()}};
  } catch (...) {
    return {{Oracle::kO1, "clip raises a value that is not a std::exception"}};
  }
  return check(*guard, s, r);
}

}  // namespace clip_fuzz
