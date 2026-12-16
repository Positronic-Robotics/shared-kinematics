#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "chain.hpp"
#include "checks.hpp"

// The joint step that keeps the points of an arm clear of fixed boxes. No Eigen product: see README "ObstacleCheck".
namespace shared_kinematics {

// The points of a link that stand for the mesh near them. A point keeps `clearance` plus its cover from each obstacle.
struct LinkPoints {
  int link = 0;
  Eigen::Matrix3Xd points;  // in link axes
  Eigen::VectorXd cover;    // m: how far the mesh near each point reaches from it
  double clearance = 0.0;   // m; negative lets the part press on an obstacle
};

// An axis-aligned box in the world frame.
struct Obstacle {
  Eigen::Vector3d lower = Eigen::Vector3d::Zero();
  Eigen::Vector3d upper = Eigen::Vector3d::Zero();
};

struct ObstacleCheckParams {
  double rounding = 1e-9;  // m: each lower limit of a sphere test is this much lower, for rounding
  double reach = 1.0;      // m: no point of the sphere of a link is farther than this from a joint axis that turns it
  int rounds = 3;          // clear_step adds the pairs that a step breaks this many times, then scales the step down
  int halvings = 4;        // clear_step halves a step that curves into a clearance this many times, then stops
  int passes = 8;          // the projection onto the pair bounds adds the bounds that the step breaks this many times
};

// The signed distance of point p to the box [lo, hi], negative inside, and the direction in which it grows.
inline double box_distance(const double* p, const double* lo, const double* hi, double* normal) {
  const double off0 = p[0] - std::min(std::max(p[0], lo[0]), hi[0]);
  const double off1 = p[1] - std::min(std::max(p[1], lo[1]), hi[1]);
  const double off2 = p[2] - std::min(std::max(p[2], lo[2]), hi[2]);
  const double d = std::sqrt(off0 * off0 + off1 * off1 + off2 * off2);
  if (d != 0.0) {
    if (normal) {
      normal[0] = off0 / d;
      normal[1] = off1 / d;
      normal[2] = off2 / d;
    }
    return d;
  }
  double best = p[0] - lo[0];
  int face = 0;
  for (int f = 1; f < 6; ++f) {
    const double v = f < 3 ? p[f] - lo[f] : hi[f - 3] - p[f - 3];
    if (v < best) {
      best = v;
      face = f;
    }
  }
  if (normal) {
    normal[0] = normal[1] = normal[2] = 0.0;
    normal[face % 3] = face < 3 ? -1.0 : 1.0;
  }
  return -best;
}

// Keeps each point of an arm clear of each obstacle in a joint step, at the joints sent and at the joints read.
// Not thread-safe: it keeps its work arrays between calls.
class ObstacleCheck {
 public:
  ObstacleCheck(Chain chain, std::vector<LinkPoints> links, std::vector<Obstacle> obstacles,
                const Eigen::Isometry3d& base_pose = Eigen::Isometry3d::Identity(), ObstacleCheckParams params = {})
      : chain_(std::move(chain)), links_(std::move(links)), obstacles_(std::move(obstacles)), base_(base_pose),
        params_(params) {
    require::rigid(base_.matrix(), "the base_pose");
    require::nonnegative(params_.rounding, "the rounding");
    require::positive(params_.reach, "the reach");
    require::at_least(params_.rounds, 0, "the rounds");
    require::at_least(params_.halvings, 0, "the halvings");
    require::at_least(params_.passes, 1, "the passes");
    n_ = chain_.joint_count();
    nl_ = chain_.link_count();
    nb_ = static_cast<int>(links_.size());
    nk_ = static_cast<int>(obstacles_.size());
    for (int k = 0; k < nk_; ++k) {
      const Obstacle& o = obstacles_[k];
      require::finite(o.lower, "the lower corner of obstacle " + std::to_string(k));
      require::finite(o.upper, "the upper corner of obstacle " + std::to_string(k));
      if (!(o.lower.array() < o.upper.array()).all())
        throw std::invalid_argument("obstacle " + std::to_string(k) + " has a lower corner not below its upper");
    }
    first_.assign(1, 0);
    Eigen::VectorXd reach_bound = Eigen::VectorXd::Zero(n_);
    for (int b = 0; b < nb_; ++b) {
      const LinkPoints& lp = links_[b];
      const std::string name = "link points " + std::to_string(b);
      require::index(lp.link, nl_, "the link of " + name);
      if (lp.points.cols() == 0) throw std::invalid_argument(name + " has no point");
      if (lp.cover.size() != lp.points.cols())
        throw std::invalid_argument(name + " has not one cover for each point");
      require::finite(lp.points, "a point of " + name);
      for (int i = 0; i < lp.cover.size(); ++i) require::nonnegative(lp.cover(i), "a cover of " + name);
      require::finite(lp.clearance, "the clearance of " + name);
      // The sphere: the middle of the bounds of the points, out to the farthest point plus its cover
      const Eigen::Vector3d c = (lp.points.rowwise().minCoeff() + lp.points.rowwise().maxCoeff()) / 2;
      double r = 0.0;
      for (int i = 0; i < lp.points.cols(); ++i) {
        const double x = lp.points(0, i) - c(0), y = lp.points(1, i) - c(1), z = lp.points(2, i) - c(2);
        r = std::max(r, std::sqrt(x * x + y * y + z * z) + lp.cover(i));
      }
      center_.push_back(c);
      radius_.push_back(r);
      chain_.reach_bounds(lp.link, c.norm() + r, chain_.moving_joints(lp.link), reach_bound);
      for (int i = 0; i < lp.points.cols(); ++i) {
        for (int a = 0; a < 3; ++a) points_.push_back(lp.points(a, i));
        cover_.push_back(lp.cover(i));
        body_of_.push_back(b);
      }
      first_.push_back(static_cast<int>(cover_.size()));
      moves_.emplace_back(n_, 0);
      for (int j : chain_.moving_joints(lp.link)) moves_[b][j] = 1;
    }
    if (n_ > 0 && reach_bound.maxCoeff() > params_.reach)
      throw std::invalid_argument("a point of a link sphere is up to " + std::to_string(reach_bound.maxCoeff()) +
                                  " m from a joint axis, farther than the reach");
    np_ = static_cast<int>(cover_.size());
    for (int i = 0; i < 3; ++i) {
      base_pos_[i] = base_.translation()(i);
      for (int j = 0; j < 3; ++j) base_rot_[3 * i + j] = base_.linear()(i, j);
    }
    for (const Link& link : chain_.links())
      for (int i = 0; i < 3; ++i) {
        link_pos_.push_back(link.origin.translation()(i));
        for (int j = 0; j < 3; ++j) link_rot_.push_back(link.origin.linear()(i, j));
      }
    xr_.resize(9 * nl_);
    xp_.resize(3 * nl_);
    anchor_.resize(3 * n_);
    axis_.resize(3 * n_);
    rot_.resize(kPoses * nb_ * 9);
    org_.resize(kPoses * nb_ * 3);
    rot_after_.resize(kPoses * nb_ * 9);
    org_after_.resize(kPoses * nb_ * 3);
    shift_.resize(kPoses * nb_ * 3 * n_);
    turn_.resize(kPoses * nb_ * 3 * n_);
    least_.resize(nb_ * nk_);
    arms_.resize(kPoses * nb_ * 3);
    nlow_.resize(kPoses * nb_ * nk_ * 3);
    nhigh_.resize(kPoses * nb_ * nk_ * 3);
    filled_.resize(nb_ * nk_);
    gap_.resize(static_cast<std::size_t>(nk_) * kPoses * np_);
    normal_.resize(gap_.size() * 3);
    lever_.resize(gap_.size() * 3);
  }

  int joint_count() const { return n_; }
  const Chain& chain() const { return chain_; }
  const std::vector<LinkPoints>& links() const { return links_; }
  const std::vector<Obstacle>& obstacles() const { return obstacles_; }
  const Eigen::Isometry3d& base_pose() const { return base_; }
  const ObstacleCheckParams& params() const { return params_; }

  // The joint step nearest to `step` that keeps each point clear at the joints `sent` and `measured`. `step` is in
  // [low, high], and so is the result unless it shrinks toward rest. With `within_farthest`, no joint turns farther
  // than the farthest of `step`.
  Eigen::VectorXd clear_step(const Eigen::VectorXd& sent, const Eigen::VectorXd& measured, const Eigen::VectorXd& step,
                             double rate, const Eigen::VectorXd& low, const Eigen::VectorXd& high,
                             bool within_farthest) {
    chain_.check_joints(sent);
    chain_.check_joints(measured);
    check_step(step, "the step");
    for (const auto* range : {&low, &high})
      if (range->size() != n_)
        throw std::invalid_argument("expected " + std::to_string(n_) + " joints in the step range, got " +
                                    std::to_string(range->size()));
    for (int j = 0; j < n_; ++j) require::joint_range(low(j), high(j), "the step range of joint " + std::to_string(j));
    require::nonnegative(rate, "the rate");
    return clear(sent, measured, step, rate, low, high, within_farthest);
  }

  // The least gap of any point to any obstacle at joints q; infinity with no obstacle.
  double least_gap(const Eigen::VectorXd& q) {
    chain_.check_joints(q);
    poses(q.data(), rot_.data(), org_.data(), nullptr);
    std::vector<std::pair<double, int>> order;
    order.reserve(nb_ * nk_);
    for (int b = 0; b < nb_; ++b) {
      double mid[3];
      transform(&rot_[9 * b], center_[b].data(), &org_[3 * b], mid);
      for (int k = 0; k < nk_; ++k)
        order.emplace_back(box_distance(mid, obstacles_[k].lower.data(), obstacles_[k].upper.data(), nullptr) -
                               (radius_[b] + links_[b].clearance),
                           b * nk_ + k);
    }
    std::sort(order.begin(), order.end());
    double best = std::numeric_limits<double>::infinity();
    for (const auto& [bound, key] : order) {
      if (bound - params_.rounding >= best) break;
      const int b = key / nk_, k = key % nk_;
      for (int n = first_[b]; n < first_[b + 1]; ++n) {
        double w[3];
        transform(&rot_[9 * b], &points_[3 * n], &org_[3 * b], w);
        best = std::min(best, box_distance(w, obstacles_[k].lower.data(), obstacles_[k].upper.data(), nullptr) -
                                  cover_[n] - links_[b].clearance);
      }
    }
    return best;
  }

  // The lower limit of the gap of each link to each obstacle (links x obstacles) over the two poses, and of the
  // approach of each in the joint step x. For tests of the sphere bounds.
  std::pair<Eigen::MatrixXd, Eigen::MatrixXd> sphere_limits(const Eigen::VectorXd& sent,
                                                            const Eigen::VectorXd& measured, const Eigen::VectorXd& x) {
    chain_.check_joints(sent);
    chain_.check_joints(measured);
    check_step(x, "the step");
    prepare(sent, measured);
    std::vector<double> approach(nb_ * nk_);
    least_approach(x.data(), approach.data());
    Eigen::MatrixXd least(nb_, nk_), moves(nb_, nk_);
    for (int b = 0; b < nb_; ++b)
      for (int k = 0; k < nk_; ++k) {
        least(b, k) = least_[b * nk_ + k];
        moves(b, k) = approach[b * nk_ + k];
      }
    return {least, moves};
  }

  // The gap of each point to each obstacle (points x obstacles) at each of the two poses, and how far the joint step x
  // moves each point along the direction in which its gap grows, to first order. For tests of the sphere bounds.
  std::pair<std::vector<Eigen::MatrixXd>, std::vector<Eigen::MatrixXd>> point_gaps(const Eigen::VectorXd& sent,
                                                                                const Eigen::VectorXd& measured,
                                                                                const Eigen::VectorXd& x) {
    chain_.check_joints(sent);
    chain_.check_joints(measured);
    check_step(x, "the step");
    prepare(sent, measured);
    pairs_.clear();
    for (int b = 0; b < nb_; ++b)
      for (int k = 0; k < nk_; ++k) add_block(b, k);
    std::vector<double> moved(pairs_.size());
    approach(x.data(), moved.data());
    std::vector<Eigen::MatrixXd> gaps(kPoses, Eigen::MatrixXd(np_, nk_)), moves(kPoses, Eigen::MatrixXd(np_, nk_));
    for (std::size_t i = 0; i < pairs_.size(); ++i) {
      const Pair& q = pairs_[i];
      gaps[q.pose](q.point, q.box) = gap_[slot(q)];
      moves[q.pose](q.point, q.box) = moved[i];
    }
    return {gaps, moves};
  }

 private:
  static constexpr int kPoses = 2;  // the joints sent and the joints read

  struct Pair {
    int pose, point, box;
  };

  void check_step(const Eigen::VectorXd& x, const std::string& what) const {
    if (x.size() != n_)
      throw std::invalid_argument("expected " + std::to_string(n_) + " joints in " + what + ", got " +
                                  std::to_string(x.size()));
    require::finite(x, what);
  }

  static void transform(const double* r, const double* v, const double* o, double* out) {
    for (int i = 0; i < 3; ++i) out[i] = r[3 * i] * v[0] + r[3 * i + 1] * v[1] + r[3 * i + 2] * v[2] + o[i];
  }

  static void multiply(const double* a, const double* b, double* out) {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        out[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
  }

  static double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

  // The world frame of each link of the points at joints q, into rot and org; with shift, also the Jacobians of the
  // shift of its origin and of its turn (links x 3 x joints), into shift and the same place of turn_.
  void poses(const double* q, double* rot, double* org, double* shift) {
    for (int i = 0; i < nl_; ++i) {
      const Link& link = chain_.links()[i];
      const double* parent_r = link.parent < 0 ? base_rot_ : &xr_[9 * link.parent];
      const double* parent_p = link.parent < 0 ? base_pos_ : &xp_[3 * link.parent];
      transform(parent_r, &link_pos_[3 * i], parent_p, &xp_[3 * i]);
      double r[9];
      multiply(parent_r, &link_rot_[9 * i], r);
      if (link.joint < 0) {
        std::copy(r, r + 9, &xr_[9 * i]);
        continue;
      }
      const int j = link.joint;
      const double* a = link.axis.data();
      std::copy(&xp_[3 * i], &xp_[3 * i] + 3, &anchor_[3 * j]);
      for (int row = 0; row < 3; ++row)
        axis_[3 * j + row] = r[3 * row] * a[0] + r[3 * row + 1] * a[1] + r[3 * row + 2] * a[2];
      const double c = std::cos(q[j]), s = std::sin(q[j]), t = 1 - c;
      const double x = a[0], y = a[1], z = a[2];
      const double turn[9] = {c + x * x * t,     x * y * t - z * s, x * z * t + y * s,
                              y * x * t + z * s, c + y * y * t,     y * z * t - x * s,
                              z * x * t - y * s, z * y * t + x * s, c + z * z * t};
      multiply(r, turn, &xr_[9 * i]);
    }
    for (int b = 0; b < nb_; ++b) {
      const int l = links_[b].link;
      std::copy(&xr_[9 * l], &xr_[9 * l] + 9, rot + 9 * b);
      std::copy(&xp_[3 * l], &xp_[3 * l] + 3, org + 3 * b);
    }
    if (!shift) return;
    for (int b = 0; b < nb_; ++b) {
      double* sb = shift + 3 * n_ * b;
      double* tb = turn_of(sb);
      for (int j = 0; j < n_; ++j) {
        if (!moves_[b][j]) {
          for (int i = 0; i < 3; ++i) sb[i * n_ + j] = tb[i * n_ + j] = 0.0;
          continue;
        }
        const double* a = &axis_[3 * j];
        const double d[3] = {org[3 * b] - anchor_[3 * j], org[3 * b + 1] - anchor_[3 * j + 1],
                             org[3 * b + 2] - anchor_[3 * j + 2]};
        sb[j] = a[1] * d[2] - a[2] * d[1];
        sb[n_ + j] = a[2] * d[0] - a[0] * d[2];
        sb[2 * n_ + j] = a[0] * d[1] - a[1] * d[0];
        for (int i = 0; i < 3; ++i) tb[i * n_ + j] = a[i];
      }
    }
  }

  // The turn Jacobian beside a shift Jacobian of shift_: the same offset into turn_.
  double* turn_of(double* shift) { return turn_.data() + (shift - shift_.data()); }

  // Jacobian (3 x joints) times x.
  void times(const double* jac, const double* x, double* out) const {
    for (int i = 0; i < 3; ++i) {
      double s = 0.0;
      for (int j = 0; j < n_; ++j) s += jac[i * n_ + j] * x[j];
      out[i] = s;
    }
  }

  // The frames, the Jacobians and the sphere tests of both poses.
  void prepare(const Eigen::VectorXd& sent, const Eigen::VectorXd& measured) {
    const Eigen::VectorXd* qs[kPoses] = {&sent, &measured};
    for (int p = 0; p < kPoses; ++p)
      poses(qs[p]->data(), &rot_[p * nb_ * 9], &org_[p * nb_ * 3], &shift_[p * nb_ * 3 * n_]);
    spheres();
    std::fill(filled_.begin(), filled_.end(), 0);
  }

  // The least gap of each sphere to each obstacle over the poses, the arm from each link origin to its sphere, and the
  // least and the most coordinates of the normal of each sphere and obstacle.
  void spheres() {
    std::fill(least_.begin(), least_.end(), std::numeric_limits<double>::infinity());
    for (int p = 0; p < kPoses; ++p)
      for (int b = 0; b < nb_; ++b) {
        const double* o = &org_[(p * nb_ + b) * 3];
        double mid[3];
        transform(&rot_[(p * nb_ + b) * 9], center_[b].data(), o, mid);
        double* arm = &arms_[(p * nb_ + b) * 3];
        for (int i = 0; i < 3; ++i) arm[i] = mid[i] - o[i];
        const double r = radius_[b];
        for (int k = 0; k < nk_; ++k) {
          const double* lo = obstacles_[k].lower.data();
          const double* hi = obstacles_[k].upper.data();
          least_[b * nk_ + k] = std::min(least_[b * nk_ + k], box_distance(mid, lo, hi, nullptr));
          // Each coordinate of the offset from the obstacle to a point of the sphere is in [low, high]
          double low[3], high[3];
          for (int i = 0; i < 3; ++i) {
            const double near = mid[i] - r, far = mid[i] + r;
            low[i] = near - std::min(std::max(near, lo[i]), hi[i]);
            high[i] = far - std::min(std::max(far, lo[i]), hi[i]);
          }
          double s = 0.0;
          for (int i = 0; i < 3; ++i) {
            const double v = low[i] > 0 ? low[i] : std::min(high[i], 0.0);
            s += v * v;
          }
          s = std::sqrt(s);
          double* nl = &nlow_[((p * nb_ + b) * nk_ + k) * 3];
          double* nh = &nhigh_[((p * nb_ + b) * nk_ + k) * 3];
          for (int i = 0; i < 3; ++i) {
            nl[i] = s > 0 ? std::min(std::max(std::min(low[i], 0.0) / s, -1.0), 0.0) : -1.0;
            nh[i] = s > 0 ? std::min(std::max(std::max(high[i], 0.0) / s, 0.0), 1.0) : 1.0;
          }
        }
      }
    for (int b = 0; b < nb_; ++b)
      for (int k = 0; k < nk_; ++k) least_[b * nk_ + k] -= radius_[b] + links_[b].clearance;
  }

  // A lower limit of how far the joint step x moves a point of each link along its normal to each obstacle (links x
  // obstacles), over the poses.
  void least_approach(const double* x, double* out) const {
    std::fill(out, out + nb_ * nk_, std::numeric_limits<double>::infinity());
    for (int p = 0; p < kPoses; ++p)
      for (int b = 0; b < nb_; ++b) {
        const int at = p * nb_ + b;
        double turn[3], middle[3];
        times(&turn_[at * 3 * n_], x, turn);
        times(&shift_[at * 3 * n_], x, middle);
        const double* a = &arms_[at * 3];
        middle[0] += turn[1] * a[2] - turn[2] * a[1];
        middle[1] += turn[2] * a[0] - turn[0] * a[2];
        middle[2] += turn[0] * a[1] - turn[1] * a[0];
        // Each coordinate of the move of a point is the move of the middle, plus or less the radius times the turn
        // about the other two axes
        const double t2 = turn[0] * turn[0] + turn[1] * turn[1] + turn[2] * turn[2];
        double lo[3], hi[3];
        for (int i = 0; i < 3; ++i) {
          const double spread = radius_[b] * std::sqrt(std::max(t2 - turn[i] * turn[i], 0.0));
          lo[i] = middle[i] - spread;
          hi[i] = middle[i] + spread;
        }
        const double farthest = std::sqrt(dot3(middle, middle)) + radius_[b] * std::sqrt(t2);
        for (int k = 0; k < nk_; ++k) {
          const double* nl = &nlow_[(at * nk_ + k) * 3];
          const double* nh = &nhigh_[(at * nk_ + k) * 3];
          double s = 0.0;
          for (int i = 0; i < 3; ++i)
            s += std::min(std::min(nl[i] * lo[i], nl[i] * hi[i]), std::min(nh[i] * lo[i], nh[i] * hi[i]));
          out[b * nk_ + k] = std::min(out[b * nk_ + k], std::max(s, -farthest));
        }
      }
  }

  std::size_t slot(const Pair& q) const {
    return (static_cast<std::size_t>(q.box) * kPoses + q.pose) * np_ + q.point;
  }

  // The gap, the normal and the lever (the arm from the link origin, crossed with the normal) of each point of link b
  // to obstacle k at each pose.
  void fill_block(int b, int k) {
    const double* lo = obstacles_[k].lower.data();
    const double* hi = obstacles_[k].upper.data();
    for (int p = 0; p < kPoses; ++p) {
      const double* r = &rot_[(p * nb_ + b) * 9];
      const double* o = &org_[(p * nb_ + b) * 3];
      for (int n = first_[b]; n < first_[b + 1]; ++n) {
        const std::size_t s = slot({p, n, k});
        double w[3];
        transform(r, &points_[3 * n], o, w);
        double* nrm = &normal_[3 * s];
        gap_[s] = box_distance(w, lo, hi, nrm) - cover_[n] - links_[b].clearance;
        const double a0 = w[0] - o[0], a1 = w[1] - o[1], a2 = w[2] - o[2];
        lever_[3 * s] = a1 * nrm[2] - a2 * nrm[1];
        lever_[3 * s + 1] = a2 * nrm[0] - a0 * nrm[2];
        lever_[3 * s + 2] = a0 * nrm[1] - a1 * nrm[0];
      }
    }
  }

  void add_block(int b, int k) {
    if (!filled_[b * nk_ + k]) {
      fill_block(b, k);
      filled_[b * nk_ + k] = 1;
    }
    for (int p = 0; p < kPoses; ++p)
      for (int n = first_[b]; n < first_[b + 1]; ++n) pairs_.push_back({p, n, k});
  }

  // The pairs of each link and obstacle whose limit is below `below`, in the order of (link, obstacle), then of the
  // pose and the point, into pairs_.
  void select(const double* limit, const double* below) {
    pairs_.clear();
    for (int b = 0; b < nb_; ++b)
      for (int k = 0; k < nk_; ++k)
        if (limit[b * nk_ + k] < below[b * nk_ + k]) add_block(b, k);
  }

  // How far the joint step x moves each point of pairs_ along its normal.
  void approach(const double* x, double* out) {
    moved_.resize(kPoses * nb_ * 6);
    for (int at = 0; at < kPoses * nb_; ++at) {
      times(&shift_[at * 3 * n_], x, &moved_[at * 6]);
      times(&turn_[at * 3 * n_], x, &moved_[at * 6 + 3]);
    }
    for (std::size_t i = 0; i < pairs_.size(); ++i) {
      const Pair& q = pairs_[i];
      const double* m = &moved_[(q.pose * nb_ + body_of_[q.point]) * 6];
      const std::size_t s = slot(q);
      out[i] = dot3(&normal_[3 * s], m) + dot3(&lever_[3 * s], m + 3);
    }
  }

  // The approach of pair q per joint.
  void row(const Pair& q, double* out) const {
    const int at = q.pose * nb_ + body_of_[q.point];
    const double* sh = &shift_[at * 3 * n_];
    const double* tu = &turn_[at * 3 * n_];
    const double* nrm = &normal_[3 * slot(q)];
    const double* lev = &lever_[3 * slot(q)];
    for (int j = 0; j < n_; ++j)
      out[j] = (nrm[0] * sh[j] + nrm[1] * sh[n_ + j] + nrm[2] * sh[2 * n_ + j]) +
               (lev[0] * tu[j] + lev[1] * tu[n_ + j] + lev[2] * tu[2 * n_ + j]);
  }

  // The joint step nearest to step with rows * x >= bounds. An active set adds the rows that the step breaks and
  // projects step onto them. A step that still breaks a row after `passes` is scaled toward zero, which keeps every
  // row of a bound of zero or less; with a broken row of a positive bound, the step is zero.
  Eigen::VectorXd bounded_step(const Eigen::VectorXd& step, const Eigen::MatrixXd& rows,
                               const Eigen::VectorXd& bounds) const {
    const int m = static_cast<int>(bounds.size());
    Eigen::VectorXd x = step;
    std::vector<char> active(m, 0);
    for (int pass = 0; pass < params_.passes; ++pass) {
      const Eigen::VectorXd mv = product(rows, x);
      bool broken = false;
      for (int i = 0; i < m; ++i)
        if (mv(i) < bounds(i) - 1e-12) active[i] = broken = true;
      if (!broken) return x;
      std::vector<int> idx;
      Eigen::VectorXd pull;
      while (true) {
        idx.clear();
        for (int i = 0; i < m; ++i)
          if (active[i]) idx.push_back(i);
        const int a = static_cast<int>(idx.size());
        Eigen::MatrixXd g(a, a);
        Eigen::VectorXd rhs(a);
        for (int u = 0; u < a; ++u) {
          double s = 0.0;
          for (int j = 0; j < n_; ++j) s += rows(idx[u], j) * step(j);
          rhs(u) = bounds(idx[u]) - s;
          for (int v = 0; v < a; ++v) {
            double d = 0.0;
            for (int j = 0; j < n_; ++j) d += rows(idx[u], j) * rows(idx[v], j);
            g(u, v) = d + (u == v ? 1e-12 : 0.0);
          }
        }
        pull = solve(g, rhs);
        bool negative = false;
        for (int u = 0; u < a; ++u)
          if (pull(u) < 0) active[idx[u]] = 0, negative = true;
        if (!negative) break;
      }
      for (int j = 0; j < n_; ++j) {
        double s = 0.0;
        for (std::size_t u = 0; u < idx.size(); ++u) s += rows(idx[u], j) * pull(u);
        x(j) = step(j) + s;
      }
    }
    const Eigen::VectorXd moves = product(rows, x);
    double scale = std::numeric_limits<double>::infinity();
    bool shrinks = false;
    for (int i = 0; i < m; ++i) {
      if (!(moves(i) < bounds(i))) continue;
      if (bounds(i) > 0.0) return Eigen::VectorXd::Zero(n_);
      shrinks = true;
      scale = std::min(scale, bounds(i) / moves(i));
    }
    return shrinks ? Eigen::VectorXd(x * scale) : x;
  }

  // g^-1 rhs by Gaussian elimination with partial pivoting, in scalar steps.
  static Eigen::VectorXd solve(Eigen::MatrixXd g, Eigen::VectorXd rhs) {
    const int a = static_cast<int>(rhs.size());
    for (int c = 0; c < a; ++c) {
      int pivot = c;
      for (int r = c + 1; r < a; ++r)
        if (std::abs(g(r, c)) > std::abs(g(pivot, c))) pivot = r;
      if (pivot != c) {
        g.row(c).swap(g.row(pivot));
        std::swap(rhs(c), rhs(pivot));
      }
      for (int r = c + 1; r < a; ++r) {
        const double f = g(r, c) / g(c, c);
        for (int k = c + 1; k < a; ++k) g(r, k) -= f * g(c, k);
        rhs(r) -= f * rhs(c);
      }
    }
    for (int r = a - 1; r >= 0; --r) {
      double s = rhs(r);
      for (int k = r + 1; k < a; ++k) s -= g(r, k) * rhs(k);
      rhs(r) = s / g(r, r);
    }
    return rhs;
  }

  Eigen::VectorXd product(const Eigen::MatrixXd& rows, const Eigen::VectorXd& x) const {
    Eigen::VectorXd out(rows.rows());
    for (int i = 0; i < rows.rows(); ++i) {
      double s = 0.0;
      for (int j = 0; j < n_; ++j) s += rows(i, j) * x(j);
      out(i) = s;
    }
    return out;
  }

  static double total(const Eigen::VectorXd& x) { return x.cwiseAbs().sum(); }

  // The pairs that `step` takes deeper into their clearance, into entered_: the pair and how far it curves past its
  // linear approach. A point curves off its linear move by half of its distance to the joint axes times the square of
  // the turn.
  void entered(const Eigen::VectorXd& sent, const Eigen::VectorXd& measured, const Eigen::VectorXd& step) {
    entered_.clear();
    const double t = total(step);
    const double curve = 0.5 * params_.reach * t * t;
    approach_s_.resize(nb_ * nk_);
    least_approach(step.data(), approach_s_.data());
    below_.resize(nb_ * nk_);
    for (int i = 0; i < nb_ * nk_; ++i) {
      approach_s_[i] += least_[i];
      below_[i] = curve;
    }
    select(approach_s_.data(), below_.data());
    linear_.resize(pairs_.size());
    approach(step.data(), linear_.data());
    near_.clear();
    for (std::size_t i = 0; i < pairs_.size(); ++i) {
      linear_[i] += gap_[slot(pairs_[i])];
      if (linear_[i] < curve) near_.push_back(static_cast<int>(i));
    }
    if (near_.empty()) return;
    const Eigen::VectorXd after[kPoses] = {sent + step, measured + step};
    for (int p = 0; p < kPoses; ++p)
      poses(after[p].data(), &rot_after_[p * nb_ * 9], &org_after_[p * nb_ * 3], nullptr);
    for (int i : near_) {
      const Pair& q = pairs_[i];
      const int b = body_of_[q.point];
      double w[3];
      transform(&rot_after_[(q.pose * nb_ + b) * 9], &points_[3 * q.point], &org_after_[(q.pose * nb_ + b) * 3], w);
      const double gap = box_distance(w, obstacles_[q.box].lower.data(), obstacles_[q.box].upper.data(), nullptr) -
                         cover_[q.point] - links_[b].clearance;
      if (gap < std::min(gap_[slot(q)], 0.0) - params_.rounding) entered_.push_back({q, linear_[i] - gap});
    }
  }

  // The largest part, up to 1, of the way from toward to step whose joint step moves each point toward an obstacle no
  // farther than rate times its gap; NaN where no part does.
  double kept_part(double rate, const Eigen::VectorXd& step, const Eigen::VectorXd& toward) {
    keeps_.resize(nb_ * nk_);
    approach_s_.resize(nb_ * nk_);
    approach_t_.resize(nb_ * nk_);
    for (int i = 0; i < nb_ * nk_; ++i) keeps_[i] = params_.rounding - rate * std::max(least_[i], 0.0);
    least_approach(step.data(), approach_s_.data());
    least_approach(toward.data(), approach_t_.data());
    for (int i = 0; i < nb_ * nk_; ++i) approach_s_[i] = std::min(approach_s_[i], approach_t_[i]);
    select(approach_s_.data(), keeps_.data());
    base_moves_.resize(pairs_.size());
    linear_.resize(pairs_.size());
    approach(toward.data(), base_moves_.data());
    approach(step.data(), linear_.data());
    double most = 1.0, lowest = 0.0;
    for (std::size_t i = 0; i < pairs_.size(); ++i) {
      const double bound = -rate * std::max(gap_[slot(pairs_[i])], 0.0);
      const double change = linear_[i] - base_moves_[i];
      if (change < 0)
        most = std::min(most, (bound - base_moves_[i]) / change);
      else if (change > 0)
        lowest = std::max(lowest, (bound - base_moves_[i]) / change);
      else if (!(base_moves_[i] >= bound))
        return std::numeric_limits<double>::quiet_NaN();
    }
    return lowest <= most ? most : std::numeric_limits<double>::quiet_NaN();
  }

  // Whether the sphere limits show that step keeps clear: no point moves far enough to come nearer to an obstacle than
  // rate times its gap, or to curve into its clearance. No point of a sphere is farther than `reach` from a joint axis.
  bool spheres_keep_clear(double rate, const Eigen::VectorXd& step) const {
    const double t = total(step);
    const double travel = params_.reach * t;
    const double curve = 0.5 * params_.reach * t * t;
    for (double least : least_)
      if (!(rate * std::max(least, 0.0) - travel >= 2 * params_.rounding && least - travel >= curve + params_.rounding))
        return false;
    return true;
  }

  // Sets the row and the bound of pair q, by the order of (point, obstacle, pose).
  void choose(const Pair& q, double bound) {
    const std::int64_t code = (static_cast<std::int64_t>(q.point) * nk_ + q.box) * kPoses + q.pose;
    std::vector<double> r(n_);
    row(q, r.data());
    for (std::size_t i = 0; i < codes_.size(); ++i)
      if (codes_[i] == code) {
        chosen_rows_[i] = std::move(r);
        chosen_bounds_[i] = bound;
        return;
      }
    codes_.push_back(code);
    chosen_rows_.push_back(std::move(r));
    chosen_bounds_.push_back(bound);
  }

  // The first index in [start, end) of the largest sign times values[i].
  static std::size_t largest(const std::vector<double>& values, double sign, std::size_t start, std::size_t end) {
    double best = -std::numeric_limits<double>::infinity();
    std::size_t at = start;
    for (std::size_t i = start; i < end; ++i)
      if (sign * values[i] > best) best = sign * values[i], at = i;
    return at;
  }

  // Of each link and obstacle that the step brings too near, chooses the nearest point and the point it breaks most.
  void choose_broken(const std::vector<double>& bounds, const std::vector<double>& slack) {
    picks_.clear();
    const std::size_t n = pairs_.size();
    for (std::size_t start = 0; start < n;) {
      const int b = body_of_[pairs_[start].point], k = pairs_[start].box;
      std::size_t end = start;
      bool broken = false;
      for (; end < n && body_of_[pairs_[end].point] == b && pairs_[end].box == k; ++end)
        if (slack[end] < -1e-12) broken = true;
      if (broken) {
        picks_.push_back(largest(bounds, 1.0, start, end));
        picks_.push_back(largest(slack, -1.0, start, end));
      }
      start = end;
    }
    for (std::size_t at : picks_) choose(pairs_[at], bounds[at]);
  }

  Eigen::VectorXd clear(const Eigen::VectorXd& sent, const Eigen::VectorXd& measured, Eigen::VectorXd step, double rate,
                        const Eigen::VectorXd& low, const Eigen::VectorXd& high, bool within_farthest) {
    // With no joint, no link point or no obstacle, nothing can come near an obstacle: the step stays. Each work array
    // below holds at least one entry only past this.
    if (n_ == 0 || nb_ == 0 || nk_ == 0) return step;
    prepare(sent, measured);
    if (spheres_keep_clear(rate, step)) return step;
    // A step whose least approach of a link to an obstacle is no less than this keeps each pair of the two
    keeps_round_.resize(nb_ * nk_);
    for (int i = 0; i < nb_ * nk_; ++i) keeps_round_[i] = params_.rounding - rate * std::max(least_[i], 0.0);
    const double farthest = step.cwiseAbs().maxCoeff();
    codes_.clear();
    chosen_rows_.clear();
    chosen_bounds_.clear();
    std::vector<double> limit(nb_ * nk_), bounds, slack;
    for (int round = 0; round < params_.rounds; ++round) {
      least_approach(step.data(), limit.data());
      select(limit.data(), keeps_round_.data());
      const std::size_t n = pairs_.size();
      bounds.resize(n);
      slack.resize(n);
      approach(step.data(), slack.data());
      bool all_kept = true;
      for (std::size_t i = 0; i < n; ++i) {
        bounds[i] = -rate * std::max(gap_[slot(pairs_[i])], 0.0);
        slack[i] -= bounds[i];
        if (!(slack[i] >= -1e-12)) all_kept = false;
      }
      if (all_kept) {
        entered(sent, measured, step);
        if (entered_.empty()) return step;
        // The linear bound of a pair that curves into its clearance grows by how far the point curves
        for (const auto& [q, extra] : entered_) choose(q, -rate * std::max(gap_[slot(q)], 0.0) + extra);
      } else {
        choose_broken(bounds, slack);
      }
      std::vector<std::size_t> order(codes_.size());
      std::iota(order.begin(), order.end(), 0);
      std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return codes_[a] < codes_[b]; });
      Eigen::MatrixXd rows(order.size(), n_);
      Eigen::VectorXd row_bounds(order.size());
      for (std::size_t i = 0; i < order.size(); ++i) {
        for (int j = 0; j < n_; ++j) rows(i, j) = chosen_rows_[order[i]][j];
        row_bounds(i) = chosen_bounds_[order[i]];
      }
      step = bounded_step(step, rows, row_bounds).cwiseMax(low).cwiseMin(high);
      // A shorter step keeps each bound of zero or less, and curves less
      if (within_farthest) step *= std::min(1.0, farthest / std::max(step.cwiseAbs().maxCoeff(), 1e-12));
    }
    // The step shrinks toward the slowest step in [low, high], and toward rest where that step moves a point toward an
    // obstacle farther than its gap
    const Eigen::VectorXd rest = Eigen::VectorXd::Zero(n_);
    const Eigen::VectorXd slowest = rest.cwiseMax(low).cwiseMin(high);
    bool toward_slowest = (slowest.array() != 0.0).any();
    Eigen::VectorXd toward = toward_slowest ? slowest : rest;
    double part = kept_part(rate, step, slowest);
    if (std::isnan(part) && std::isnan(kept_part(1.0, slowest, slowest))) {
      toward_slowest = false;
      toward = rest;
      part = kept_part(rate, step, rest);
    }
    step = toward + (step - toward) * (std::isnan(part) ? 0.0 : part);
    // A step that curves into a clearance halves toward the same steps, and toward rest where those curve in too
    const bool use[2] = {(toward.array() != step.array()).any(), toward_slowest && (rest.array() != step.array()).any()};
    for (int t = 0; t < 2; ++t) {
      if (!use[t]) continue;
      const Eigen::VectorXd& to = t == 0 ? toward : rest;
      for (int h = 0; h < params_.halvings; ++h) {
        entered(sent, measured, step);
        if (entered_.empty()) return step;
        step = to + (step - to) / 2.0;
      }
    }
    return rest;
  }

  Chain chain_;
  std::vector<LinkPoints> links_;
  std::vector<Obstacle> obstacles_;
  Eigen::Isometry3d base_;
  ObstacleCheckParams params_;
  int n_ = 0, nl_ = 0, nb_ = 0, nk_ = 0, np_ = 0;
  std::vector<Eigen::Vector3d> center_;
  std::vector<double> radius_;
  std::vector<double> points_, cover_;
  std::vector<int> body_of_, first_;
  std::vector<std::vector<char>> moves_;  // whether each joint turns each link of the points
  double base_rot_[9], base_pos_[3];
  std::vector<double> link_rot_, link_pos_;  // the origin of each link of the chain, row-major
  // The work arrays of one call
  std::vector<double> xr_, xp_, anchor_, axis_, rot_, org_, rot_after_, org_after_, shift_, turn_;
  std::vector<double> least_, arms_, nlow_, nhigh_, gap_, normal_, lever_, moved_;
  std::vector<char> filled_;
  std::vector<Pair> pairs_;
  std::vector<std::pair<Pair, double>> entered_;
  std::vector<double> approach_s_, approach_t_, below_, linear_, base_moves_, keeps_, keeps_round_;
  std::vector<int> near_;
  std::vector<std::size_t> picks_;
  std::vector<std::int64_t> codes_;
  std::vector<std::vector<double>> chosen_rows_;
  std::vector<double> chosen_bounds_;
};

}  // namespace shared_kinematics
