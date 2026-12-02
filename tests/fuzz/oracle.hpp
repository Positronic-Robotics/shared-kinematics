// The oracles of the clip fuzz target. O1 checks the result with no geometry. O2 walks the committed move densely
// with its own FK, read from the URDF, and its own segment distance; it shares only the capsule table with the core.
#pragma once

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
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
using shared_kinematics::ArmModel;
using shared_kinematics::Capsule;
using shared_kinematics::ClipResult;
using shared_kinematics::Guard;
using shared_kinematics::Role;

// ---- FK from the URDF ---------------------------------------------------------------------------------------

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

inline Vector3d triple(const std::string& text, const Vector3d& absent) {
  if (text.empty()) return absent;
  std::istringstream in(text);
  Vector3d v;
  in >> v.x() >> v.y() >> v.z();
  return v;
}

// The serial chain of a URDF: each joint after its parent, the revolute joints numbered in file order.
class UrdfChain {
 public:
  explicit UrdfChain(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path);
    std::stringstream text;
    text << file.rdbuf();
    const std::string xml = text.str();
    links_ = {"base"};
    moving_ = {{}};
    for (std::size_t at = xml.find("<joint "); at != std::string::npos; at = xml.find("<joint ", at + 1)) {
      const std::string block = xml.substr(at, xml.find("</joint>", at) - at);
      Joint j;
      const std::string parent = attribute(block, "parent", "link");
      j.parent = index_of(parent);
      if (j.parent < 0) throw std::runtime_error("joint before its parent link " + parent);
      links_.push_back(attribute(block, "child", "link"));
      const Vector3d xyz = triple(attribute(block, "origin", "xyz"), Vector3d::Zero());
      const Vector3d angles = triple(attribute(block, "origin", "rpy"), Vector3d::Zero());
      j.origin = {rpy(angles.x(), angles.y(), angles.z()), xyz};
      moving_.push_back(moving_[j.parent]);
      if (attribute(block, "joint", "type") == "revolute") {
        j.revolute = revolute_++;
        j.axis = triple(attribute(block, "axis", "xyz"), Vector3d::UnitX()).normalized();
        moving_.back().push_back(j.revolute);
      }
      joints_.push_back(j);
    }
  }

  int joint_count() const { return revolute_; }
  // The revolute joints that move each link.
  const std::vector<std::vector<int>>& moving() const { return moving_; }
  int index_of(const std::string& link) const {
    const auto it = std::find(links_.begin(), links_.end(), link);
    return it == links_.end() ? -1 : static_cast<int>(it - links_.begin());
  }

  // The rig-frame frame of each link, in link order.
  void frames(const Frame& base, const VectorXd& q, std::vector<Frame>& out) const {
    out.resize(links_.size());
    out[0] = base;
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      const Joint& j = joints_[i];
      Frame f = out[j.parent].then(j.origin);
      if (j.revolute >= 0) f.r = f.r * rodrigues(j.axis, q(j.revolute));
      out[i + 1] = f;
    }
  }

  // For each revolute joint, a bound on how far a point within `extent` of its link origin is from the joint.
  VectorXd reach(double extent) const {
    VectorXd out = VectorXd::Zero(revolute_);
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      if (joints_[i].revolute < 0) continue;
      double r = extent;
      for (std::size_t k = i + 1; k < joints_.size(); ++k) r += joints_[k].origin.t.norm();
      out(joints_[i].revolute) = r;
    }
    return out;
  }

 private:
  struct Joint {
    int parent = -1;
    Frame origin;
    int revolute = -1;
    Vector3d axis = Vector3d::UnitZ();
  };

  std::vector<std::string> links_;
  std::vector<std::vector<int>> moving_;
  std::vector<Joint> joints_;
  int revolute_ = 0;
};

inline const UrdfChain& fr3_urdf() {
  static const UrdfChain chain(SK_FUZZ_URDF);
  return chain;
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

// The checks of the guard in rig-frame geometry from the URDF FK: self pairs, part-side pairs, part-other pairs.
class Geometry {
 public:
  Geometry(const UrdfChain& urdf, const ArmModel& model, const Scene& scene) : urdf_(urdf) {
    base_.r = scene.base_pose.linear();
    base_.t = scene.base_pose.translation();
    double extent = 0.0;
    const auto link_of = [&](const Capsule& c) {
      extent = std::max({extent, c.a.norm(), c.b.norm()});
      const std::string& name = model.chain.link(c.link).name;
      const int i = urdf.index_of(name);
      if (i < 0) throw std::runtime_error("the URDF has no link " + name);
      return i;
    };
    std::vector<int> self_links, body_links;
    for (const Capsule& c : model.self.capsules) self_links.push_back(link_of(c));
    for (const auto& b : model.bodies) body_links.push_back(link_of(b.capsule));
    reach_ = urdf.reach(extent);
    const auto joints_of = [&](std::vector<int> links) {
      std::vector<int> out;
      for (int link : links) out.insert(out.end(), urdf.moving()[link].begin(), urdf.moving()[link].end());
      std::sort(out.begin(), out.end());
      out.erase(std::unique(out.begin(), out.end()), out.end());
      return out;
    };
    const auto ends = [&](int link, const Capsule& c) { return End{link, c.a, c.b, c.radius}; };
    for (const auto& pair : model.self.pairs) {
      Check k{kSelf, model.self.clearance, 2.0, {}, {}, {}, -1};
      std::vector<int> links;
      for (int i : pair.a) k.a.push_back(ends(self_links[i], model.self.capsules[i])), links.push_back(self_links[i]);
      for (int j : pair.b) k.b.push_back(ends(self_links[j], model.self.capsules[j])), links.push_back(self_links[j]);
      k.joints = joints_of(links);
      checks_.push_back(k);
    }
    for (const Plane& p : scene.planes) {
      const double norm = p.n.norm();
      planes_.push_back({p.n / norm, p.d / norm});
      for (std::size_t i = 0; i < model.bodies.size(); ++i) {
        const auto& b = model.bodies[i];
        if (!b.in_planes) continue;
        const double limit = -(b.role == Role::kPad ? p.pad_allowance : p.rigid_allowance);
        checks_.push_back({kPlane, limit, 1.0, {ends(body_links[i], b.capsule)}, {}, joints_of({body_links[i]}),
                           static_cast<int>(planes_.size()) - 1});
      }
    }
    for (const OtherBody& other : scene.others) {
      std::vector<Ball> balls;
      for (const WorldCapsule& w : other)
        balls.push_back({w.a, w.b, w.radius, 0.5 * (w.a + w.b), 0.5 * (w.b - w.a).stableNorm() + w.radius});
      others_.push_back(balls);
      for (std::size_t i = 0; i < model.bodies.size(); ++i)
        checks_.push_back({kOther, scene.params.other_clearance, 1.0, {ends(body_links[i], model.bodies[i].capsule)},
                           {}, joints_of({body_links[i]}), static_cast<int>(others_.size()) - 1});
    }
  }

  int count() const { return static_cast<int>(checks_.size()); }
  double limit(int k) const { return checks_[k].limit; }

  // The most that check k changes per unit of the move fraction on the move dq.
  double rate(int k, const VectorXd& dq) const {
    double r = 0.0;
    for (int j : checks_[k].joints) r += reach_(j) * std::abs(dq(j));
    return checks_[k].factor * r;
  }

  // The most that any point of the arm moves per unit of the move fraction on the move dq.
  double fastest(const VectorXd& dq) const { return reach_.dot(dq.cwiseAbs()); }

  void pose(const VectorXd& q) const { urdf_.frames(base_, q, frames_); }

  // The value of check k at the last pose.
  double value(int k) const {
    const Check& c = checks_[k];
    const auto at = [&](const End& e) { return std::make_pair(frames_[e.link].of(e.a), frames_[e.link].of(e.b)); };
    double least = std::numeric_limits<double>::infinity();
    if (c.kind == kSelf) {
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
    const Vector3d center = 0.5 * (p0 + p1);
    const double bound = 0.5 * (p1 - p0).norm() + e.radius;
    for (const Ball& w : others_[c.index]) {
      // A lower bound from the bounding spheres; NaN or infinite bounds skip nothing.
      if ((center - w.center).stableNorm() - bound - w.bound >= least) continue;
      least = std::min(least, segment_distance(p0, p1, w.a, w.b) - e.radius - w.radius);
    }
    return least;
  }

 private:
  enum Kind { kSelf, kPlane, kOther };
  struct End {
    int link;
    Vector3d a, b;
    double radius;
  };
  struct Check {
    Kind kind;
    double limit;
    double factor;  // 2 when both sides of the check move
    std::vector<End> a, b;
    std::vector<int> joints;
    int index;  // the plane or the other body
  };
  struct Ball {
    Vector3d a, b;
    double radius;
    Vector3d center;
    double bound;
  };

  const UrdfChain& urdf_;
  Frame base_;
  VectorXd reach_;
  std::vector<std::pair<Vector3d, double>> planes_;
  std::vector<std::vector<Ball>> others_;
  std::vector<Check> checks_;
  mutable std::vector<Frame> frames_;
};

// The fastest point moves at most this far between two O2 samples of a check, m.
inline constexpr double kSampleSpacing = 1e-4;
// O2 takes at most this many samples of a check; a longer move gets a wider spacing.
inline constexpr int kMostSamples = 200000;

struct Sweep {
  bool finite = true;
  double worst = std::numeric_limits<double>::infinity();      // the least value - floor over the samples
  double worst_at = 0.0;                                       // the move fraction of that sample
  double certified = std::numeric_limits<double>::infinity();  // a lower bound of value - floor on the whole move
};

// Walks the straight move from q_from to q_to. From a sample at margin m above floor - tolerance, a check next
// reads m / rate further on, and at most kSampleSpacing of the fastest point closer.
inline Sweep sweep(const Geometry& g, const VectorXd& q_from, const VectorXd& q_to, double tolerance) {
  Sweep out;
  const int n = g.count();
  if (n == 0) return out;
  const VectorXd dq = q_to - q_from;
  std::vector<double> floors(n), rates(n), next(n, 0.0);
  g.pose(q_from);
  for (int k = 0; k < n; ++k) {
    floors[k] = std::min(g.value(k), g.limit(k));
    rates[k] = g.rate(k, dq);
  }
  const double least_step = std::max(kSampleSpacing / std::max(g.fastest(dq), 1e-300), 1.0 / kMostSamples);
  constexpr double inf = std::numeric_limits<double>::infinity();
  double s = 0.0;
  while (true) {
    g.pose(q_from + s * dq);
    for (int k = 0; k < n; ++k) {
      if (next[k] > s) continue;
      const double v = g.value(k);
      if (std::isnan(v) || v == -inf || !std::isfinite(floors[k])) {
        out.finite = false;
        return out;
      }
      const double margin = v - floors[k];
      if (margin < out.worst) {
        out.worst = margin;
        out.worst_at = s;
      }
      const double step = rates[k] > 0 ? std::max((margin + tolerance) / rates[k], least_step) : inf;
      out.certified = std::min(out.certified, margin - rates[k] * std::min(step, 1.0 - s));
      next[k] = s + step;
    }
    if (s >= 1.0) break;
    s = std::min(1.0, *std::min_element(next.begin(), next.end()));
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

// A known defect: the core squares the length of an other capsule, so past 1e154 m the square is infinite and
// clip ignores the capsule. The scene without those capsules.
inline Scene without_overlong_capsules(Scene s) {
  for (OtherBody& o : s.others)
    o.erase(std::remove_if(o.begin(), o.end(),
                           [](const WorldCapsule& w) { return !std::isfinite((w.b - w.a).squaredNorm()); }),
            o.end());
  return s;
}

#ifdef SK_FUZZ_JOINT_LIMIT_CLAMP
inline constexpr bool kJointLimitClampLanded = true;
#else
inline constexpr bool kJointLimitClampLanded = false;
#endif

// The core may read a check up to this much higher than the oracle: the #32 parallel test of the FR3 pairs.
inline constexpr double kSlack = 1e-4;

// O1 and O2 on one clip result.
inline std::vector<Finding> check(const Guard& guard, const Scene& s, const ClipResult& r) {
  std::vector<Finding> out;
  const auto& chain = guard.model().chain;
  const VectorXd &lower = chain.lower_limits(), &upper = chain.upper_limits();
  if (r.q.size() != s.q_from.size() || !r.q.allFinite()) return {{Oracle::kO1, "the target is not 7 finite joints"}};
  if (!(r.fraction >= 0.0 && r.fraction <= 1.0)) out.push_back({Oracle::kO1, "fraction is outside [0, 1]"});
  const bool named = !r.bound_sides.empty() || !r.others_bound.empty() || r.self_bound;
  if (r.fraction < 1.0 && !named) out.push_back({Oracle::kO1, "the move stops and names no binding check"});
  for (int k : r.others_bound)
    if (k < 0 || k >= static_cast<int>(s.others.size())) out.push_back({Oracle::kO1, "others_bound names no other body"});
  for (const std::string& side : r.bound_sides)
    if (std::none_of(s.planes.begin(), s.planes.end(), [&](const Plane& p) { return p.name == side; }))
      out.push_back({Oracle::kO1, "bound_sides names no side: " + side});
  if (!r.slid) {
    const VectorXd on_move = s.q_from + r.fraction * (s.q_to - s.q_from);
    const double scale = 1.0 + (s.q_to - s.q_from).cwiseAbs().maxCoeff();
    if ((r.q - on_move).cwiseAbs().maxCoeff() > 1e-12 * scale)
      out.push_back({Oracle::kO1, "an unslid target is off the move: " + text(r.q)});
  } else {
    if (r.fraction >= 1.0) out.push_back({Oracle::kO1, "the target slid on a move that did not stop"});
    if (!inside_limits(r.q, lower.cwiseMin(s.q_from), upper.cwiseMax(s.q_from)))
      out.push_back({Oracle::kO1, "a slid target is past a joint limit: " + text(r.q)});
  }
  if (inside_limits(s.q_from, lower, upper) && !inside_limits(r.q, lower, upper))
    out.push_back({Oracle::kO1, "the target is past a joint limit: " + text(r.q), !kJointLimitClampLanded});

  // Past this base offset the rig-frame points of the arm keep no millimetres in a double.
  if (!(s.base_pose.translation().cwiseAbs().maxCoeff() <= 1e3)) return out;
  const Geometry geometry(fr3_urdf(), guard.model(), s);
  const Sweep committed = sweep(geometry, s.q_from, r.q, s.params.path_tolerance);
  if (!committed.finite) {
    out.push_back({Oracle::kO2, "a check of an accepted scene is not finite"});
    return out;
  }
  const double deepest = -s.params.path_tolerance - kSlack;
  if (committed.worst < deepest) {
    std::ostringstream what;
    what << "the committed move goes " << -committed.worst * 1e3 << " mm below a floor at fraction "
         << committed.worst_at;
    const Scene known_cut = without_overlong_capsules(s);
    const Geometry rest(fr3_urdf(), guard.model(), known_cut);
    const bool known = sweep(rest, s.q_from, r.q, s.params.path_tolerance).worst >= deepest;
    if (known) what << ", only past an other capsule longer than 1e154 m, which clip ignores";
    out.push_back({Oracle::kO2, what.str(), known});
  }
  // Every check stays above its floor on the committed move, so a walk of clip on any part of it cannot stop.
  if (committed.certified > kSlack) {
    for (double u : {1.0, s.cut}) {
      const VectorXd part = s.q_from + u * (r.q - s.q_from);
      if (guard.clip(s.q_from, part, s.others).q != part)
        out.push_back({Oracle::kO1, "clip cuts the committed move again at fraction " + std::to_string(u)});
    }
  }
  return out;
}

// Whether clip must take this scene: finite inputs of normal size, so the sample count fits an int.
inline bool normal_size(const Scene& s) {
  const auto small = [](const auto& x, double most) { return x.allFinite() && x.cwiseAbs().maxCoeff() <= most; };
  if (!small(s.q_from, 10.0) || !small(s.q_to, 10.0) || !small(s.base_pose.translation(), 1e3)) return false;
  for (const OtherBody& o : s.others)
    for (const WorldCapsule& w : o)
      if (!small(w.a, 1e3) || !small(w.b, 1e3) || !(w.radius >= 0 && w.radius <= 1e3)) return false;
  return true;
}

// Builds the scene and the guard, runs clip, and checks it. A scene that the guard refuses gives no finding.
inline std::vector<Finding> run(const Case& c) {
  Scene s;
  std::optional<Guard> guard;
  try {
    s = scene_of(c);
    guard.emplace(fr3::model(s.base_pose), s.planes, s.params);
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
