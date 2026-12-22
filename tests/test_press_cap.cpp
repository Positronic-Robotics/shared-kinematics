// Checks cap_press in include/shared_kinematics/press_cap.hpp on springs and contacts of arms with 6 and 7 joints.
// Needs only Eigen.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include "heap_count.hpp"
#include "shared_kinematics/press_cap.hpp"

namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using shared_kinematics::cap_press;
using shared_kinematics::PressStep;

constexpr double kCap = 10.0;  // N

struct Failure {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) throw Failure{what};
}

// One tick: the contacts, the spring, the arm and its reference before and after the whole step.
struct Tick {
  MatrixXd gradients, stiffness;
  VectorXd q, ref, next;
  PressStep capped(double cap = kCap) const { return cap_press(gradients, stiffness, q, ref, next, cap); }
  VectorXd step() const { return next - ref; }
  VectorXd up(int contact) const { return stiffness.ldlt().solve(gradients.row(contact).transpose()); }
  double compliance(int contact) const { return gradients.row(contact).dot(up(contact)); }
  double press(int contact, const VectorXd& at) const {
    return gradients.row(contact).dot(q - at) / compliance(contact);
  }
};

class Random {
 public:
  explicit Random(unsigned seed) : rng_(seed) {}
  double any(double low, double high) { return std::uniform_real_distribution<double>(low, high)(rng_); }
  VectorXd vector(int n, double size) { return VectorXd::NullaryExpr(n, [&] { return any(-size, size); }); }
  // A spring as an arm has it: a stiffness per joint, and a stiff part along a few directions.
  MatrixXd stiffness(int n) {
    const MatrixXd stiff = MatrixXd::NullaryExpr(3, n, [&] { return any(-0.7, 0.7); });
    const VectorXd joints = VectorXd::NullaryExpr(n, [&] { return any(10.0, 50.0); });
    return MatrixXd(joints.asDiagonal()) + 400.0 * stiff.transpose() * stiff;
  }
  // `contacts` pads of an arm of `n` joints. `spread` apart: near 0, the pads have near the same gradient.
  Tick tick(int n, int contacts, double spread) {
    Tick out;
    const VectorXd side = vector(n, 0.7);
    out.gradients.resize(contacts, n);
    for (int i = 0; i < contacts; ++i) out.gradients.row(i) = (side + vector(n, spread)).transpose();
    out.stiffness = stiffness(n);
    out.q = vector(n, 1.0);
    out.ref = out.q - vector(n, 0.1);
    out.next = out.ref + vector(n, 1.5e-3);
    return out;
  }

 private:
  std::mt19937 rng_;
};

// A tick of 7 joints with one contact, whose reference presses it with `press`, N.
Tick one_contact(double press, unsigned seed = 1) {
  Tick t = Random(seed).tick(7, 1, 0.0);
  t.ref = t.q - press * t.up(0);
  t.next = t.ref;
  return t;
}

void a_step_along_the_side_at_the_cap_is_whole() {
  Tick t = one_contact(kCap);
  const VectorXd g = t.gradients.row(0);
  VectorXd along = Random(2).vector(7, 1e-3);
  along -= g.dot(along) / g.squaredNorm() * g;
  t.next = t.ref + along;
  check((t.capped().q - t.next).cwiseAbs().maxCoeff() < 1e-15, "a step along the side is cut");
  // With a part into the side, the arm on a rigid side goes to the same place as with no cap.
  t.next = t.ref + along - 1e-3 * g;
  const PressStep capped = t.capped();
  check(capped.contact == 0, "no contact cuts the step into the side");
  check(std::abs(t.press(0, capped.q) - kCap) < 1e-9, "the press leaves the cap");
  const auto rests = [&](const VectorXd& ref) {
    return VectorXd(ref + g.dot(t.q - ref) / t.compliance(0) * t.up(0));
  };
  check((rests(capped.q) - rests(t.next)).cwiseAbs().maxCoeff() < 1e-12, "the cap moves the arm along the side");
  check((rests(capped.q) - rests(t.ref)).norm() > 0.5 * along.norm(), "the arm does not go along the side");
  check((capped.on_line - t.ref).norm() < 1e-15, "the step cut on its line goes on at the cap");
}

void a_step_under_the_cap_or_off_the_side_comes_back_bit_for_bit() {
  for (const double press : {-5.0, 0.0, 5.0, 10.0, 25.0}) {
    Tick t = one_contact(press);
    t.next = t.ref + 1e-3 * VectorXd(t.gradients.row(0)) + VectorXd::Constant(7, 1e-5);
    const PressStep lifted = t.capped();
    check(lifted.q == t.next && lifted.on_line == t.next && !lifted.contact, "a step off the side changes");
    check(std::abs(lifted.press(0) - press) < 1e-9, "the press is " + std::to_string(lifted.press(0)) + " N");
  }
  Tick t = one_contact(5.0);
  t.next = t.ref - 1e-4 * t.up(0);
  check(t.capped().q == t.next, "a step under the cap changes");
  t.gradients.resize(0, 7);
  t.next = t.ref - VectorXd::Constant(7, 1.0);
  check(t.capped().q == t.next, "a step with no contact changes");
}

void a_step_over_the_cap_ends_at_the_cap() {
  Tick t = one_contact(kCap - 1.0);
  t.next = t.ref - 3.0 * t.up(0);
  check(std::abs(t.press(0, t.capped().q) - kCap) < 1e-9, "the step does not end at the cap");
}

void a_contact_past_the_cap_goes_no_deeper_and_is_not_lifted() {
  Tick t = one_contact(2.5 * kCap);
  t.next = t.ref - t.up(0);
  check(std::abs(t.press(0, t.capped().q) - 2.5 * kCap) < 1e-9, "a contact past the cap moves");
}

// Over many springs and contacts: no contact goes deeper than the cap or the whole step takes it, and the step is the
// one nearest to the whole step in the energy of the spring, so its energy is not above that of the whole step.
void of_all_steps_that_keep_the_cap_the_step_is_the_nearest() {
  Random random(3);
  int cut = 0, held_by_two = 0;
  for (int trial = 0; trial < 4000; ++trial) {
    const int n = trial % 2 ? 6 : 7, contacts = 1 + trial % 4;
    const Tick t = random.tick(n, contacts, trial % 3 ? 0.4 : 1e-3);
    const PressStep out = t.capped(1.0);
    const VectorXd x = out.q - t.ref, pull = t.stiffness * (x - t.step());
    int holds = 0;
    VectorXd deepest(contacts);
    for (int i = 0; i < contacts; ++i) {
      const double room = std::max(0.0, (1.0 - out.press(i)) * t.compliance(i));
      deepest(i) = std::min(room, std::max(0.0, -t.gradients.row(i).dot(t.step())));
      const double past = -t.gradients.row(i).dot(x) - deepest(i);
      check(past < 1e-11, "a contact goes " + std::to_string(1e9 * past) + " nm past its cap");
      if (past > -1e-11) ++holds;
    }
    check(x.dot(t.stiffness * x) <= t.step().dot(t.stiffness * t.step()) * (1 + 1e-9), "the step gains energy");
    for (int k = 0; k < 10; ++k) {
      // Another step, scaled until it keeps each cap.
      VectorXd other = x + random.vector(n, 1e-3);
      for (int i = 0; i < contacts; ++i) {
        const double deep = -t.gradients.row(i).dot(other);
        if (deep > deepest(i)) other *= deepest(i) / deep;
      }
      check(pull.dot(other - x) > -1e-9, "another step that keeps the cap is nearer");
    }
    cut += out.contact.has_value();
    held_by_two += out.contact.has_value() && holds > 1;
  }
  check(cut > 500 && held_by_two > 50, std::to_string(cut) + " cut, " + std::to_string(held_by_two));
}

void a_contact_that_the_spring_cannot_press_does_not_cut() {
  Tick t = one_contact(kCap);
  t.stiffness.setZero();
  t.stiffness(0, 0) = 100.0;
  t.gradients.setZero();
  t.gradients(0, 1) = 1.0;
  t.next = t.ref - VectorXd::Constant(7, 1e-3);
  const PressStep out = t.capped();
  check(out.q == t.next && out.press(0) == 0.0, "a contact with no stiffness cuts the step");
}

void after_the_first_call_it_takes_no_heap_memory() {
  Random random(4);
  shared_kinematics::PressScratch scratch;
  PressStep out;
  int cut = 0;
  for (int trial = 0; trial < 200; ++trial) {
    const Tick t = random.tick(7, 4, 0.4);
    const long before = heap_allocations;
    shared_kinematics::cap_press_into(t.gradients, t.stiffness, t.q, t.ref, t.next, 1.0, scratch, out);
    const long made = heap_allocations - before;
    check(trial == 0 || made == 0, "a call makes " + std::to_string(made) + " heap allocations");
    cut += out.contact.has_value();
  }
  check(cut > 50, "too few cases cut the step");
}

void bad_input_is_refused() {
  const auto refused = [](const Tick& t, double cap = kCap) {
    try {
      t.capped(cap);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  const Tick good = one_contact(1.0);
  Tick short_q = good, narrow = good, nan = good, nan_next = good;
  short_q.q.conservativeResize(6);
  narrow.gradients.conservativeResize(1, 6);
  nan.stiffness(0, 0) = std::numeric_limits<double>::quiet_NaN();
  nan_next.next(3) = std::numeric_limits<double>::quiet_NaN();
  check(!refused(good), "a good tick is refused");
  check(refused(short_q) && refused(narrow) && refused(nan) && refused(nan_next), "a bad tick passes");
  check(refused(good, 0.0) && refused(good, std::nan("")), "a bad cap passes");
}

}  // namespace

int main() {
  const std::vector<std::pair<std::string, std::function<void()>>> tests = {
      {"a_step_along_the_side_at_the_cap_is_whole", a_step_along_the_side_at_the_cap_is_whole},
      {"a_step_under_the_cap_or_off_the_side_comes_back_bit_for_bit",
       a_step_under_the_cap_or_off_the_side_comes_back_bit_for_bit},
      {"a_step_over_the_cap_ends_at_the_cap", a_step_over_the_cap_ends_at_the_cap},
      {"a_contact_past_the_cap_goes_no_deeper_and_is_not_lifted",
       a_contact_past_the_cap_goes_no_deeper_and_is_not_lifted},
      {"of_all_steps_that_keep_the_cap_the_step_is_the_nearest",
       of_all_steps_that_keep_the_cap_the_step_is_the_nearest},
      {"a_contact_that_the_spring_cannot_press_does_not_cut", a_contact_that_the_spring_cannot_press_does_not_cut},
      {"after_the_first_call_it_takes_no_heap_memory", after_the_first_call_it_takes_no_heap_memory},
      {"bad_input_is_refused", bad_input_is_refused},
  };
  int failed = 0;
  for (const auto& [name, test] : tests) {
    try {
      test();
      std::cout << "PASS " << name << "\n";
    } catch (const Failure& f) {
      std::cout << "FAIL " << name << ": " << f.what << "\n";
      ++failed;
    }
  }
  std::cout << tests.size() - failed << " passed, " << failed << " failed\n";
  return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
