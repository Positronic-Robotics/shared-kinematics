#pragma once

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include "chain.hpp"

namespace shared_kinematics {

// The most joints of an arm that a NearestStep takes. Storage of this size keeps the solve off the heap.
inline constexpr int kMostStepJoints = 8;

// The joint step x nearest to a wished step d, by the cost (x - d)^T M (x - d), with g . x >= need on each row that it
// holds: a dual active set (Goldfarb and Idnani, 1983). The caller finds the rows that x breaks and holds them one at a
// time, so it never lists the rows that x keeps. No call takes heap memory.
class NearestStep {
 public:
  using Vector = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMostStepJoints, 1>;
  using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMostStepJoints, kMostStepJoints>;

  // Whether a step keeps the rows that were to hold.
  enum class Hold { kKept, kNoStep };

  // Starts at x = `wish`, with no row held. `metric` is symmetric and positive definite.
  void start(const Matrix& metric, const JointsRef& wish) {
    if (wish.size() > kMostStepJoints)
      throw std::invalid_argument("a nearest step takes at most " + std::to_string(kMostStepJoints) + " joints");
    if (metric.rows() != wish.size() || metric.cols() != wish.size())
      throw std::invalid_argument("the metric of a nearest step does not have the joints of the step");
    metric_.compute(metric);
    if (metric_.info() != Eigen::Success)
      throw std::invalid_argument("the metric of a nearest step is not positive definite");
    y_ = metric_.matrixU() * wish;
    held_ = 0;
    rows_.resize(wish.size(), wish.size());
    push_.resize(wish.size());
  }

  // Moves x to the nearest step that also keeps g . x >= need. A held row can leave when the new one does its work, and
  // a row that x keeps changes nothing. With kNoStep, x is not a solution: no step keeps the row with the held ones, or
  // the row is within about 1e-6 rad of opposite to them, where rounding hides such a step.
  Hold hold(const JointsRef& g, double need) {
    const Vector row = metric_.matrixL().solve(g);
    const double size = row.squaredNorm();
    double push = 0.0;
    // Each pass but the last drops a held row, and a dropped row does not come back in this call.
    for (int left = held_; left >= 0; --left) {
      const double missing = need - row.dot(y_);
      if (missing <= 0.0) return Hold::kKept;
      const auto rows = rows_.leftCols(held_);
      Vector shares(held_);
      Vector free = row;
      if (held_ > 0) {
        const Matrix gram = rows.transpose() * rows;
        shares = gram.ldlt().solve(rows.transpose() * row);
        free -= rows * shares;
      }
      const double gain = free.squaredNorm();
      const bool dependent = held_ == y_.size() || !(gain > kDependent * size);
      const double full = dependent ? std::numeric_limits<double>::infinity() : missing / gain;
      const auto [gives_way, part] = first_to_give_way(shares);
      if (dependent && gives_way < 0) return Hold::kNoStep;
      const double t = std::min(part, full);
      push_.head(held_) -= t * shares;
      push += t;
      if (!dependent) y_ += t * free;
      if (full <= part) {
        rows_.col(held_) = row;
        push_(held_) = push;
        ++held_;
        return Hold::kKept;
      }
      drop(gives_way);
    }
    return Hold::kNoStep;
  }

  // The step x.
  Vector step() const { return metric_.matrixU().solve(y_); }

 private:
  // A row whose part free of the held rows is less than this part of it, squared, counts as one of their sums.
  static constexpr double kDependent = 1e-14;

  struct GivesWay {
    int row = -1;  // none
    double push = std::numeric_limits<double>::infinity();
  };

  // The held row whose multiplier reaches 0 first as the push on a new row grows, and that push. Each multiplier falls
  // by its share of the push.
  GivesWay first_to_give_way(const Vector& shares) const {
    GivesWay first;
    for (int i = 0; i < held_; ++i)
      if (shares(i) > 0.0 && push_(i) / shares(i) < first.push) first = {i, push_(i) / shares(i)};
    return first;
  }

  void drop(int i) {
    for (int k = i + 1; k < held_; ++k) {
      rows_.col(k - 1) = rows_.col(k).eval();
      push_(k - 1) = push_(k);
    }
    --held_;
  }

  Eigen::LLT<Matrix> metric_;  // M = L L^T
  Vector y_;                   // L^T x
  Matrix rows_;                // L^-1 g of each held row, one column each
  Vector push_;                // the multiplier of each held row, 0 or more
  int held_ = 0;
};

}  // namespace shared_kinematics
