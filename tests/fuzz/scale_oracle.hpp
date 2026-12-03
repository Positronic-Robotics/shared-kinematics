// The properties of the fuzz target T2: speed_scale, distances and capsules_at on the scenes of the clip fuzz
// target. S1-S6 check speed_scale, D1-D4 check distances against capsules_at, C1 checks capsules_at.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "oracle.hpp"

namespace scale_fuzz {

using clip_fuzz::Case;
using clip_fuzz::Scene;
using Eigen::VectorXd;
using shared_kinematics::Distances;
using shared_kinematics::Guard;
using shared_kinematics::OtherBody;
using shared_kinematics::ScaleResult;

struct Finding {
  std::string property;
  std::string what;
};

// One tick of the fast loop: the joint step and its time. The step is 1/100 of the clip move of the case.
struct Tick {
  VectorXd q, dq;
  double dt = 0.001;
};

inline Tick tick_of(const Scene& s) { return {s.q_from, 0.01 * (s.q_to - s.q_from), 0.0005 + 0.0195 * s.cut}; }

// The core reads a self pair up to this much higher than the exact segment distance: the #32 parallel test.
inline constexpr double kSelfSlack = 1e-4;

// clip_fuzz::segment_distance takes axes with a squared sine below 1e-14 as parallel and reads only their ends.
// On two such axes that cross, it reads up to this much per m of length above the exact distance.
inline constexpr double kOracleParallelSine = 1e-7;

inline std::string text(double x) {
  std::ostringstream out;
  out.precision(17);
  out << x;
  return out.str();
}

// Whether each nonzero number of the step and the scene has a magnitude of at least 1e-50. A product of a few such
// numbers keeps its relative precision, so half the step halves it exactly.
inline bool no_tiny(const Scene& s, const Tick& t) {
  const auto ok = [](double x) { return x == 0.0 || std::abs(x) >= 1e-50; };
  const auto all = [&](const auto& v) { return std::all_of(v.data(), v.data() + v.size(), ok); };
  bool out = all(t.q) && all(t.dq) && ok(t.dt) && all(s.base_pose.matrix());
  for (const auto& p : s.planes) out = out && all(p.n) && ok(p.d);
  for (const OtherBody& o : s.others)
    for (const auto& w : o) out = out && all(w.a) && all(w.b) && ok(w.radius);
  return out;
}

inline double largest(const OtherBody& capsules) {
  double out = 0.0;
  for (const auto& c : capsules) out = std::max({out, c.a.cwiseAbs().maxCoeff(), c.b.cwiseAbs().maxCoeff()});
  return out;
}

// S1: s is in [0, 1]. S2: slowest is set exactly when s < 1. S3: slowest names a side or "other:<k>" of a body.
// S5: a zero step gives 1. On a scene of normal size, S4: half the step gives min(1, 2 s).
inline std::vector<Finding> check_scale(const Scene& s, const Tick& t, const ScaleResult& full,
                                        const ScaleResult& half, const ScaleResult& still) {
  const bool normal = clip_fuzz::normal_size(s);
  std::vector<Finding> out;
  if (!(full.s >= 0.0 && full.s <= 1.0)) out.push_back({"S1", "s is outside [0, 1]: " + text(full.s)});
  if (full.slowest.has_value() != (full.s < 1.0))
    out.push_back({"S2", "slowest is " + std::string(full.slowest ? "set" : "unset") + " at s = " + text(full.s)});
  if (full.slowest) {
    const std::string& name = *full.slowest;
    bool known = std::any_of(s.planes.begin(), s.planes.end(), [&](const auto& p) { return p.name == name; });
    for (std::size_t k = 0; k < s.others.size(); ++k) known = known || name == "other:" + std::to_string(k);
    if (!known) out.push_back({"S3", "slowest names an unknown side or body: " + name});
  }
  // Half the step halves each part speed exactly, so each speed ratio doubles.
  if (normal && no_tiny(s, t) && full.s >= 0.0 && full.s <= 1.0) {
    const double expected = std::min(1.0, 2.0 * full.s);
    if (!(std::abs(half.s - expected) <= 1e-12 + 1e-9 * expected))
      out.push_back({"S4", "half the step gives " + text(half.s) + " at s = " + text(full.s)});
  }
  if (still.s != 1.0 || still.slowest) out.push_back({"S5", "a zero step gives " + text(still.s)});
  return out;
}

// On a scene of normal size:
// D1: each value and gradient is finite, and the counts match the model.
// D2: a plane distance is min(n . a, n . b) + d - radius of a body of that name at capsules_at, with floor -allowance.
// D3: a self-pair clearance is the least segment distance less the radii, or up to kSelfSlack above it.
// D4: a clearance to another body is the least segment distance less the radii, to within the parallel test.
// D3 and D4 take a clearance up to kOracleParallelSine per m of length below the segment distance of the oracle.
// S6: a part past a side that moves further out gets s = 0.
inline std::vector<Finding> check_distances(const Guard& g, const Scene& s, const Tick& t, const Distances& d,
                                            const OtherBody& at, const ScaleResult& full) {
  std::vector<Finding> out;
  if (!clip_fuzz::normal_size(s)) return out;
  const auto& model = g.model();
  const auto& planes = g.planes();
  const auto in_planes = static_cast<std::size_t>(
      std::count_if(model.bodies.begin(), model.bodies.end(), [](const auto& b) { return b.in_planes; }));
  if (d.planes.size() != planes.size() * in_planes || d.pairs.size() != model.self.pairs.size() ||
      d.others.size() != s.others.size() * model.bodies.size())
    return {{"D1", "the counts of planes, pairs or others differ from the model"}};
  if (at.size() != model.bodies.size()) return out;
  double scale = 1.0 + largest(at);
  for (const OtherBody& o : s.others) scale = std::max(scale, 1.0 + largest(o));

  for (const auto& p : d.planes) {
    if (!std::isfinite(p.distance) || !p.gradient.allFinite()) {
      out.push_back({"D1", "the distance of " + p.body + " to " + p.side + " is not finite"});
      continue;
    }
    const auto side = std::find_if(planes.begin(), planes.end(), [&](const auto& x) { return x.name == p.side; });
    if (side == planes.end()) {
      out.push_back({"D2", "the distance names an unknown side " + p.side});
      continue;
    }
    bool matched = false;
    for (std::size_t i = 0; i < model.bodies.size() && !matched; ++i) {
      const auto& b = model.bodies[i];
      if (!b.in_planes || b.capsule.name != p.body) continue;
      const double floor = -(b.role == shared_kinematics::Role::kPad ? side->pad_allowance : side->rigid_allowance);
      const double own = std::min(side->n.dot(at[i].a), side->n.dot(at[i].b)) + side->d - at[i].radius;
      matched = p.floor == floor && std::abs(p.distance - own) <= 1e-9 * (scale + std::abs(side->d));
    }
    if (!matched) out.push_back({"D2", "the distance of " + p.body + " to " + p.side + " is " + text(p.distance)});
    // The gradient is the change of the distance at its nearer end; speed_scale reads the same end. A change below
    // 1e-12 m per m of reach is rounding.
    const double along = p.gradient.dot(t.dq);
    if (p.distance < p.floor - 1e-12 * scale && along < -1e-12 * scale * t.dq.lpNorm<1>() && full.s != 0.0)
      out.push_back({"S6", p.body + " is past " + p.side + " and moves further out at s = " + text(full.s)});
  }

  // The body with the link, ends and radius of a self capsule; capsules_at gives its ends in the rig frame.
  const auto body_of = [&](int self) {
    const auto& c = model.self.capsules[self];
    for (std::size_t i = 0; i < model.bodies.size(); ++i) {
      const auto& b = model.bodies[i].capsule;
      if (b.link == c.link && b.a == c.a && b.b == c.b && b.radius == c.radius) return static_cast<int>(i);
    }
    return -1;
  };
  for (std::size_t k = 0; k < d.pairs.size(); ++k) {
    const auto& p = d.pairs[k];
    if (!std::isfinite(p.clearance) || !p.gradient.allFinite()) {
      out.push_back({"D1", "the clearance of " + p.pair + " is not finite"});
      continue;
    }
    const auto& pair = model.self.pairs[k];
    double own = std::numeric_limits<double>::infinity(), longest = 0.0;
    bool each_is_a_body = true;
    for (int i : pair.a)
      for (int j : pair.b) {
        const int bi = body_of(i), bj = body_of(j);
        if (bi < 0 || bj < 0) {
          each_is_a_body = false;
          continue;
        }
        own = std::min(own, clip_fuzz::segment_distance(at[bi].a, at[bi].b, at[bj].a, at[bj].b) - at[bi].radius -
                                at[bj].radius);
        longest = std::max({longest, (at[bi].b - at[bi].a).norm(), (at[bj].b - at[bj].a).norm()});
      }
    if (pair.name != p.pair) out.push_back({"D3", "pair " + std::to_string(k) + " is " + p.pair});
    const double below = 1e-9 * scale + kOracleParallelSine * longest;
    if (each_is_a_body && !(p.clearance >= own - below && p.clearance <= own + kSelfSlack))
      out.push_back({"D3", "the clearance of " + p.pair + " is " + text(p.clearance) + " at a distance of " +
                               text(own)});
  }

  for (const auto& o : d.others) {
    if (std::isnan(o.clearance) || o.clearance == -std::numeric_limits<double>::infinity() ||
        !o.gradient.allFinite()) {
      out.push_back({"D1", "the clearance of " + o.body + " to other " + std::to_string(o.other) + " is not finite"});
      continue;
    }
    if (o.other < 0 || o.other >= static_cast<int>(s.others.size())) {
      out.push_back({"D4", "a clearance names other body " + std::to_string(o.other)});
      continue;
    }
    bool matched = false;
    for (std::size_t i = 0; i < model.bodies.size() && !matched; ++i) {
      if (model.bodies[i].capsule.name != o.body) continue;
      double own = std::numeric_limits<double>::infinity();
      double longest = (at[i].b - at[i].a).norm();
      for (const auto& w : s.others[o.other]) {
        own = std::min(own, clip_fuzz::segment_distance(at[i].a, at[i].b, w.a, w.b) - at[i].radius - w.radius);
        longest = std::max(longest, (w.b - w.a).norm());
      }
      // Below a squared sine of 1e-12 the core takes two axes as parallel and can read up to 1e-6 m per m high.
      const double above = 1e-5 + 2e-6 * longest;
      matched = (std::isinf(own) && std::isinf(o.clearance)) ||
                (o.clearance >= own - 1e-9 * scale - kOracleParallelSine * longest && o.clearance <= own + above);
    }
    if (!matched)
      out.push_back({"D4", "the clearance of " + o.body + " to other " + std::to_string(o.other) + " is " +
                               text(o.clearance)});
  }
  return out;
}

// C1: capsules_at gives one capsule per body, with finite ends, the radius of the body, and its length.
inline std::vector<Finding> check_capsules(const Guard& g, const OtherBody& at) {
  const auto& bodies = g.model().bodies;
  if (at.size() != bodies.size()) return {{"C1", "capsules_at gives " + std::to_string(at.size()) + " capsules"}};
  for (std::size_t i = 0; i < at.size(); ++i) {
    const auto& c = bodies[i].capsule;
    const double length = (c.b - c.a).norm();
    if (!at[i].a.allFinite() || !at[i].b.allFinite() || at[i].radius != c.radius ||
        std::abs((at[i].b - at[i].a).norm() - length) > 1e-9 * (1.0 + length))
      return {{"C1", "capsule " + std::to_string(i) + " (" + c.name + ") changes its radius or its length"}};
  }
  return {};
}

// Builds the scene and the guard, calls speed_scale, distances and capsules_at, and checks them. A scene that the
// guard refuses gives no finding.
inline std::vector<Finding> run(const Case& c) {
  Scene s;
  std::optional<Guard> guard;
  try {
    s = clip_fuzz::scene_of(c);
    guard.emplace(clip_fuzz::rig_model(s.base_pose), s.planes, s.params);
  } catch (const std::invalid_argument&) {
    return {};
  }
  const Tick t = tick_of(s);
  try {
    const ScaleResult full = guard->speed_scale(t.q, t.dq, t.dt, s.others);
    const ScaleResult half = guard->speed_scale(t.q, 0.5 * t.dq, t.dt, s.others);
    const ScaleResult still = guard->speed_scale(t.q, VectorXd::Zero(t.q.size()), t.dt, s.others);
    const Distances d = guard->distances(t.q, s.others);
    const OtherBody at = guard->capsules_at(t.q);
    std::vector<Finding> out = check_scale(s, t, full, half, still);
    for (const Finding& f : check_capsules(*guard, at)) out.push_back(f);
    for (const Finding& f : check_distances(*guard, s, t, d, at, full)) out.push_back(f);
    return out;
  } catch (const std::invalid_argument& e) {
    if (clip_fuzz::normal_size(s) && t.dq.allFinite())
      return {{"E", std::string("a call refuses a scene of normal size: ") + e.what()}};
    return {};
  } catch (const std::exception& e) {
    return {{"E", std::string("a call raises a type other than std::invalid_argument: ") + e.what()}};
  } catch (...) {
    return {{"E", "a call raises a value that is not a std::exception"}};
  }
}

}  // namespace scale_fuzz
