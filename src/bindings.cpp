#include <algorithm>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <pybind11/eigen.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "shared_kinematics/shared_kinematics.hpp"

namespace py = pybind11;
namespace sk = shared_kinematics;

namespace {

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

template <int Cols>
Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Cols, Eigen::RowMajor>> map_rows(const Array& arr,
                                                                                       std::string_view name) {
  if (arr.ndim() != 2 || arr.shape(1) != Cols) {
    throw std::invalid_argument(std::string(name) + " must have shape (N, " + std::to_string(Cols) + ")");
  }
  return {arr.data(), arr.shape(0), Cols};
}

}  // namespace

namespace pybind11::detail {

// Another body from Python: a list of WorldCapsule, or an array with one row [ax, ay, az, bx, by, bz, r] per capsule.
template <>
struct type_caster<sk::OtherBody> : list_caster<sk::OtherBody, sk::WorldCapsule> {
  bool load(handle src, bool convert) {
    if (!isinstance<array>(src) || reinterpret_borrow<array>(src).ndim() != 2)
      return list_caster<sk::OtherBody, sk::WorldCapsule>::load(src, convert);
    const Array arr = Array::ensure(src);
    if (!arr) return false;
    const auto rows = map_rows<7>(arr, "the capsules of another body");
    value.clear();
    value.reserve(static_cast<std::size_t>(rows.rows()));
    for (Eigen::Index i = 0; i < rows.rows(); ++i)
      value.push_back({rows.row(i).segment<3>(0), rows.row(i).segment<3>(3), rows(i, 6)});
    return true;
  }
};

}  // namespace pybind11::detail

namespace {

Eigen::Isometry3d isometry(const Eigen::Matrix4d& m) {
  sk::require::rigid(m, "a pose");
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  t.matrix() = m;
  return t;
}

Eigen::Matrix4d matrix(const Eigen::Isometry3d& t) { return t.matrix(); }

// The fields of `Owner::caps` as flat, read-only Python attributes.
template <class Owner>
void def_caps(py::class_<Owner>& owner) {
  owner.def_property_readonly("max_speed", [](const Owner& o) -> const Eigen::VectorXd& { return o.caps.max_speed; })
      .def_property_readonly("max_accel", [](const Owner& o) -> const Eigen::VectorXd& { return o.caps.max_accel; })
      .def_property_readonly("max_dt", [](const Owner& o) { return o.caps.max_dt; })
      .def_property_readonly("brake",
                             [](const Owner& o) -> const std::optional<sk::RangeBrake>& { return o.caps.brake; });
}

// Tracker::step releases the GIL, so the lock keeps two threads from stepping one tracker at once.
struct LockedTracker {
  sk::Tracker tracker;
  std::mutex lock;
};

// ObstacleCheck keeps its work arrays between calls, and its calls release the GIL, so the lock serializes them.
struct LockedObstacleCheck {
  sk::ObstacleCheck check;
  std::mutex lock;
};

// A SideStep that names its slowest side or body as a ScaleResult does.
struct NamedSideStep {
  Eigen::VectorXd q;
  std::optional<std::string> slowest;
  bool slid;
  double part;
};

// One row [ax, ay, az, bx, by, bz, r] per capsule.
py::array_t<double> capsule_rows(const sk::OtherBody& capsules) {
  py::array_t<double> out({static_cast<py::ssize_t>(capsules.size()), py::ssize_t{7}});
  double* row = out.mutable_data();
  for (const sk::WorldCapsule& c : capsules) {
    row = std::copy_n(c.a.data(), 3, row);
    row = std::copy_n(c.b.data(), 3, row);
    *row++ = c.radius;
  }
  return out;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() =
      "The C++ core of shared_kinematics: the arm model, clip, speed_scale, distances, the rate limiter and the "
      "reach solver, the tracker, the obstacle check and the wait for rest.";

  py::class_<sk::Link>(m, "Link")
      .def(py::init([](std::string name, int parent, const Eigen::Matrix4d& origin, int joint,
                       const Eigen::Vector3d& axis, double lower, double upper) {
             return sk::Link{std::move(name), parent, isometry(origin), joint, axis, lower, upper};
           }),
           py::arg("name"), py::arg("parent"), py::arg("origin") = Eigen::Matrix4d::Identity().eval(),
           py::arg("joint") = -1, py::arg("axis") = Eigen::Vector3d::UnitZ().eval(),
           py::arg("lower") = -std::numeric_limits<double>::infinity(),
           py::arg("upper") = std::numeric_limits<double>::infinity())
      .def_readonly("name", &sk::Link::name)
      .def_readonly("parent", &sk::Link::parent)
      .def_property_readonly("origin", [](const sk::Link& l) { return Eigen::Matrix4d(l.origin.matrix()); })
      .def_readonly("joint", &sk::Link::joint)
      .def_readonly("axis", &sk::Link::axis)
      .def_readonly("lower", &sk::Link::lower)
      .def_readonly("upper", &sk::Link::upper);

  py::class_<sk::Chain>(m, "Chain")
      .def(py::init<std::vector<sk::Link>>(), py::arg("links"))
      .def_property_readonly("joint_count", &sk::Chain::joint_count)
      .def_property_readonly("links", &sk::Chain::links)
      .def("find", &sk::Chain::find, py::arg("name"))
      .def("moving_joints", &sk::Chain::moving_joints, py::arg("link"))
      .def(
          "frames",
          [](const sk::Chain& c, const Eigen::VectorXd& q) {
            c.check_joints(q);
            std::vector<Eigen::Matrix4d> out;
            for (const auto& f : c.frames(q)) out.push_back(f.matrix());
            return out;
          },
          py::arg("q"), "Base-frame 4x4 transforms of all links at q, in link order.");

  py::class_<sk::Capsule>(m, "Capsule")
      .def(py::init([](std::string name, int link, const Eigen::Vector3d& a, const Eigen::Vector3d& b, double radius) {
             return sk::Capsule{std::move(name), link, a, b, radius};
           }),
           py::arg("name"), py::arg("link"), py::arg("a"), py::arg("b"), py::arg("radius"))
      .def_readonly("name", &sk::Capsule::name)
      .def_readonly("link", &sk::Capsule::link)
      .def_readonly("a", &sk::Capsule::a)
      .def_readonly("b", &sk::Capsule::b)
      .def_readonly("radius", &sk::Capsule::radius);

  py::enum_<sk::Role>(m, "Role").value("PAD", sk::Role::kPad).value("RIGID", sk::Role::kRigid);

  py::class_<sk::HullOffset>(m, "HullOffset")
      .def(py::init([](double opening, const Eigen::Vector3d& offset) { return sk::HullOffset{opening, offset}; }),
           py::arg("opening"), py::arg("offset"))
      .def_readonly("opening", &sk::HullOffset::opening)
      .def_readonly("offset", &sk::HullOffset::offset);

  py::class_<sk::Body>(m, "Body")
      .def(py::init([](sk::Capsule capsule, sk::Role role, bool in_planes, const sk::PointRows& hull,
                       std::vector<sk::HullOffset> hull_offsets) {
             return sk::Body{std::move(capsule), role, in_planes, hull, std::move(hull_offsets)};
           }),
           py::arg("capsule"), py::arg("role") = sk::Role::kRigid, py::arg("in_planes") = true,
           py::arg("hull") = sk::PointRows(), py::arg("hull_offsets") = std::vector<sk::HullOffset>{})
      .def_readonly("capsule", &sk::Body::capsule)
      .def_readonly("role", &sk::Body::role)
      .def_readonly("in_planes", &sk::Body::in_planes)
      .def_readonly("hull", &sk::Body::hull)
      .def_readonly("hull_offsets", &sk::Body::hull_offsets);

  py::enum_<sk::ParallelTest>(m, "ParallelTest")
      .value("ANGLE", sk::ParallelTest::kAngle)
      .value("FRANKA_32", sk::ParallelTest::kFranka32);

  py::class_<sk::SelfPair>(m, "SelfPair")
      .def(py::init<std::string, std::vector<int>, std::vector<int>, sk::ParallelTest, bool, std::optional<double>>(),
           py::arg("name"), py::arg("a"), py::arg("b"), py::arg("parallel") = sk::ParallelTest::kAngle,
           py::arg("gripper") = false, py::arg("clearance") = py::none())
      .def_readonly("name", &sk::SelfPair::name)
      .def_readonly("a", &sk::SelfPair::a)
      .def_readonly("b", &sk::SelfPair::b)
      .def_readonly("parallel", &sk::SelfPair::parallel)
      .def_readonly("gripper", &sk::SelfPair::gripper)
      .def_readonly("clearance", &sk::SelfPair::clearance);

  py::class_<sk::SelfCollision>(m, "SelfCollision")
      .def(py::init<std::vector<sk::Capsule>, std::vector<sk::SelfPair>, double>(), py::arg("capsules"),
           py::arg("pairs"), py::arg("clearance"))
      .def_readonly("capsules", &sk::SelfCollision::capsules)
      .def_readonly("pairs", &sk::SelfCollision::pairs)
      .def_readonly("clearance", &sk::SelfCollision::clearance);

  py::class_<sk::ArmModel>(m, "ArmModel")
      .def(py::init([](sk::Chain chain, std::vector<sk::Body> bodies, sk::SelfCollision self,
                       const Eigen::Matrix4d& base_pose) {
             sk::ArmModel model{std::move(chain), std::move(bodies), std::move(self), isometry(base_pose)};
             model.validate();
             return model;
           }),
           py::arg("chain"), py::arg("bodies"), py::arg("self_collision"),
           py::arg("base_pose") = Eigen::Matrix4d::Identity().eval())
      .def_readonly("chain", &sk::ArmModel::chain)
      .def_readonly("bodies", &sk::ArmModel::bodies)
      .def_readonly("self_collision", &sk::ArmModel::self)
      .def_property_readonly("base_pose", [](const sk::ArmModel& a) { return Eigen::Matrix4d(a.base_pose.matrix()); });

  py::enum_<sk::SideKind>(m, "SideKind").value("SURFACE", sk::SideKind::kSurface).value("VIRTUAL", sk::SideKind::kVirtual);

  py::class_<sk::Plane>(m, "Plane")
      .def(py::init<std::string, sk::SideKind, Eigen::Vector3d, double, double, double>(), py::arg("name"),
           py::arg("kind"), py::arg("n"), py::arg("d"), py::arg("pad_allowance"), py::arg("rigid_allowance"))
      .def_readonly("name", &sk::Plane::name)
      .def_readonly("kind", &sk::Plane::kind)
      .def_readonly("n", &sk::Plane::n)
      .def_readonly("d", &sk::Plane::d)
      .def_readonly("pad_allowance", &sk::Plane::pad_allowance)
      .def_readonly("rigid_allowance", &sk::Plane::rigid_allowance);

  py::enum_<sk::SideRule>(m, "SideRule")
      .value("WHOLE_STEP", sk::SideRule::kWholeStep)
      .value("TOWARD_PART", sk::SideRule::kTowardPart);

  py::class_<sk::GuardParams>(m, "GuardParams")
      .def(py::init([](double path_tolerance, int least_samples, int bisections, double approach_gain,
                       double touch_speed, double other_clearance, double swept_spacing, int max_swept_samples,
                       double gripper_clearance, double joint_limit_margin, sk::SideRule side_rule, bool self_slides) {
             return sk::GuardParams{path_tolerance,  least_samples, bisections,        approach_gain,     touch_speed,
                                    other_clearance, swept_spacing, max_swept_samples, gripper_clearance,
                                    joint_limit_margin, side_rule, self_slides};
           }),
           py::kw_only(), py::arg("path_tolerance") = 0.001, py::arg("least_samples") = 16,
           py::arg("bisections") = 8, py::arg("approach_gain") = 2.0, py::arg("touch_speed") = 0.05,
           py::arg("other_clearance") = 0.05, py::arg("swept_spacing") = 0.01, py::arg("max_swept_samples") = 64,
           py::arg("gripper_clearance") = sk::GuardParams{}.gripper_clearance,
           py::arg("joint_limit_margin") = 0.0, py::arg("side_rule") = sk::GuardParams{}.side_rule,
           py::arg("self_slides") = sk::GuardParams{}.self_slides)
      .def_readonly("path_tolerance", &sk::GuardParams::path_tolerance)
      .def_readonly("least_samples", &sk::GuardParams::least_samples)
      .def_readonly("bisections", &sk::GuardParams::bisections)
      .def_readonly("approach_gain", &sk::GuardParams::approach_gain)
      .def_readonly("touch_speed", &sk::GuardParams::touch_speed)
      .def_readonly("other_clearance", &sk::GuardParams::other_clearance)
      .def_readonly("swept_spacing", &sk::GuardParams::swept_spacing)
      .def_readonly("max_swept_samples", &sk::GuardParams::max_swept_samples)
      .def_readonly("gripper_clearance", &sk::GuardParams::gripper_clearance)
      .def_readonly("joint_limit_margin", &sk::GuardParams::joint_limit_margin)
      .def_readonly("side_rule", &sk::GuardParams::side_rule)
      .def_readonly("self_slides", &sk::GuardParams::self_slides);

  py::class_<sk::WorldCapsule>(m, "WorldCapsule")
      .def(py::init<Eigen::Vector3d, Eigen::Vector3d, double>(), py::arg("a"), py::arg("b"), py::arg("radius"))
      .def_readonly("a", &sk::WorldCapsule::a)
      .def_readonly("b", &sk::WorldCapsule::b)
      .def_readonly("radius", &sk::WorldCapsule::radius);

  py::class_<sk::Opening>(m, "Opening")
      .def(py::init<>())
      .def(py::init<double>(), py::arg("at"))
      .def(py::init<double, double>(), py::arg("start"), py::arg("end"))
      .def_readonly("start", &sk::Opening::start)
      .def_readonly("end", &sk::Opening::end);
  py::implicitly_convertible<double, sk::Opening>();

  py::class_<sk::GripperReport>(m, "GripperReport",
                                "What a gripper reported last, and the Opening that a guard call takes from it")
      .def(py::init<>())
      .def(py::init<double, double, double>(), py::arg("measured"), py::arg("commanded"), py::arg("at"),
           "The fingers read the opening measured at the time at, in s, and move to commanded, 0 (closed) to 1 (open)")
      .def_readonly_static("FRESH_S", &sk::GripperReport::FRESH_S)
      .def("measured", &sk::GripperReport::measured, py::arg("now"),
           "Where the fingers are at the time now, in s, for the deepest pass at the joints read. Every opening with no "
           "report, or with one that is FRESH_S old")
      .def("to_commanded", &sk::GripperReport::to_commanded, py::arg("now"),
           "Each opening that the fingers pass from the time now, in s, on their way to the commanded one, for the check "
           "of a move. Every opening with no report, or with one that is FRESH_S old");

  py::class_<sk::ClipResult>(m, "ClipResult")
      .def_readonly("q", &sk::ClipResult::q)
      .def_readonly("fraction", &sk::ClipResult::fraction)
      .def_readonly("bound_sides", &sk::ClipResult::bound_sides)
      .def_readonly("self_bound", &sk::ClipResult::self_bound)
      .def_readonly("others_bound", &sk::ClipResult::others_bound)
      .def_readonly("slid", &sk::ClipResult::slid)
      .def_readonly("joint_limit", &sk::ClipResult::joint_limit)
      .def_property_readonly("bound", [](const sk::ClipResult& r) {
        return r.self_bound || !r.bound_sides.empty() || !r.others_bound.empty() || !r.joint_limit.empty();
      });

  py::class_<sk::ScaleResult>(m, "ScaleResult")
      .def_readonly("s", &sk::ScaleResult::s)
      .def_readonly("slowest", &sk::ScaleResult::slowest);

  py::class_<NamedSideStep>(m, "SideStep")
      .def_readonly("q", &NamedSideStep::q)
      .def_readonly("slowest", &NamedSideStep::slowest)
      .def_readonly("slid", &NamedSideStep::slid)
      .def_readonly("part", &NamedSideStep::part);

  py::class_<sk::PlaneDistance>(m, "PlaneDistance")
      .def_readonly("side", &sk::PlaneDistance::side)
      .def_readonly("body", &sk::PlaneDistance::body)
      .def_readonly("distance", &sk::PlaneDistance::distance)
      .def_readonly("floor", &sk::PlaneDistance::floor)
      .def_readonly("gradient", &sk::PlaneDistance::gradient);

  py::class_<sk::PairDistance>(m, "PairDistance")
      .def_readonly("pair", &sk::PairDistance::pair)
      .def_readonly("clearance", &sk::PairDistance::clearance)
      .def_readonly("gradient", &sk::PairDistance::gradient);

  py::class_<sk::OtherDistance>(m, "OtherDistance")
      .def_readonly("other", &sk::OtherDistance::other)
      .def_readonly("body", &sk::OtherDistance::body)
      .def_readonly("clearance", &sk::OtherDistance::clearance)
      .def_readonly("gradient", &sk::OtherDistance::gradient);

  py::class_<sk::Distances>(m, "Distances")
      .def_readonly("planes", &sk::Distances::planes)
      .def_readonly("pairs", &sk::Distances::pairs)
      .def_readonly("others", &sk::Distances::others);

  using Others = std::vector<sk::OtherBody>;
  py::class_<sk::Guard>(m, "Guard")
      .def(py::init<sk::ArmModel, std::vector<sk::Plane>, sk::GuardParams>(), py::arg("model"),
           py::arg("planes") = std::vector<sk::Plane>{}, py::arg("params") = sk::GuardParams{})
      .def_property_readonly("model", &sk::Guard::model)
      .def_property_readonly("planes", &sk::Guard::planes)
      .def_property_readonly("params", &sk::Guard::params)
      .def_property_readonly("self_rate_bounds", &sk::Guard::self_rate_bounds)
      .def_property_readonly("plane_rate_bounds", &sk::Guard::plane_rate_bounds)
      .def("self_pair_limit", &sk::Guard::self_pair_limit, py::arg("pair"))
      .def("clip", &sk::Guard::clip, py::arg("q_from"), py::arg("q_to"), py::arg("others") = Others{},
           py::arg("opening") = sk::Opening{}, py::call_guard<py::gil_scoped_release>())
      .def("speed_scale",
           py::overload_cast<const Eigen::VectorXd&, const Eigen::VectorXd&, double, const Others&,
                             const sk::Opening&>(&sk::Guard::speed_scale, py::const_),
           py::arg("q"), py::arg("dq_step"), py::arg("dt"), py::arg("others") = Others{},
           py::arg("opening") = sk::Opening{}, py::call_guard<py::gil_scoped_release>())
      .def("slide_step",
           [](const sk::Guard& guard, const Eigen::VectorXd& sent, const Eigen::VectorXd& read,
              const Eigen::VectorXd& next, double dt, const Others& others, const sk::Opening& opening,
              const sk::StepBounds* bounds) {
             sk::SideStep step = guard.slide_step(sent, read, next, dt, others, opening, bounds);
             std::optional<std::string> slowest;
             if (step.slowest) slowest = guard.name_of(*step.slowest);
             return NamedSideStep{std::move(step.q), std::move(slowest), step.slid, step.part};
           },
           py::arg("sent"), py::arg("read"), py::arg("next"), py::arg("dt"),
           py::arg("others") = Others{}, py::arg("opening") = sk::Opening{},
           py::arg("bounds").none(true) = nullptr, py::call_guard<py::gil_scoped_release>())
      .def("distances",
           py::overload_cast<const Eigen::VectorXd&, const Others&, const sk::Opening&>(&sk::Guard::distances,
                                                                                        py::const_),
           py::arg("q"), py::arg("others") = Others{}, py::arg("opening") = sk::Opening{})
      .def("capsules_at", &sk::Guard::capsules_at, py::arg("q"))
      .def("capsule_rows_at",
           [](const sk::Guard& guard, const Eigen::VectorXd& q) { return capsule_rows(guard.capsules_at(q)); },
           py::arg("q"), "capsules_at as an array: one row [ax, ay, az, bx, by, bz, r] per body")
      .def("swept_capsules", &sk::Guard::swept_capsules, py::arg("q_from"), py::arg("q_to"));

  py::class_<sk::RangeBrake>(m, "RangeBrake")
      .def(py::init([](Eigen::VectorXd accel, Eigen::VectorXd offset) {
             return sk::RangeBrake{std::move(accel), std::move(offset)};
           }),
           py::kw_only(), py::arg("accel"), py::arg("offset"))
      .def_readonly("accel", &sk::RangeBrake::accel)
      .def_readonly("offset", &sk::RangeBrake::offset);

  py::class_<sk::RateLimits> rate_limits(m, "RateLimits");
  rate_limits
      .def(py::init([](Eigen::VectorXd max_speed, Eigen::VectorXd max_accel, Eigen::VectorXd lower,
                       Eigen::VectorXd upper, double max_dt, std::optional<sk::RangeBrake> brake) {
             return sk::RateLimits{sk::RateCaps{std::move(max_speed), std::move(max_accel), max_dt, std::move(brake)},
                                   std::move(lower), std::move(upper)};
           }),
           py::kw_only(), py::arg("max_speed"), py::arg("max_accel"), py::arg("lower"), py::arg("upper"),
           py::arg("max_dt"), py::arg("brake") = py::none())
      .def_readonly("lower", &sk::RateLimits::lower)
      .def_readonly("upper", &sk::RateLimits::upper);
  def_caps(rate_limits);

  py::class_<sk::JointSpeedLimits>(m, "JointSpeedLimits")
      .def(py::init([](Eigen::VectorXd max_speed, sk::RangeBrake brake, double tolerance, Eigen::VectorXd lower,
                       Eigen::VectorXd upper) {
             return sk::JointSpeedLimits{std::move(max_speed), std::move(brake), tolerance, std::move(lower),
                                         std::move(upper)};
           }),
           py::kw_only(), py::arg("max_speed"), py::arg("brake"), py::arg("tolerance") = 0.0, py::arg("lower"),
           py::arg("upper"))
      .def_readonly("max_speed", &sk::JointSpeedLimits::max_speed)
      .def_readonly("brake", &sk::JointSpeedLimits::brake)
      .def_readonly("tolerance", &sk::JointSpeedLimits::tolerance)
      .def_readonly("lower", &sk::JointSpeedLimits::lower)
      .def_readonly("upper", &sk::JointSpeedLimits::upper);

  m.def(
      "speed_limits_at",
      [](const sk::JointSpeedLimits& limits, const Eigen::VectorXd& q) {
        Eigen::VectorXd down(q.size()), up(q.size());
        sk::speed_limits_at(limits, q, down, up);
        return std::pair{std::move(down), std::move(up)};
      },
      py::arg("limits"), py::arg("q"));
  m.def("within_share", &sk::within_share, py::arg("base"), py::arg("limits"), py::arg("share"));

  py::class_<sk::RestRule>(m, "RestRule")
      .def(py::init([](double max_speed, int readings, double period, double timeout) {
             sk::RestRule rule{max_speed, readings, period, timeout};
             rule.check();
             return rule;
           }),
           py::kw_only(), py::arg("max_speed"), py::arg("readings"), py::arg("period"), py::arg("timeout"))
      .def_readonly("max_speed", &sk::RestRule::max_speed)
      .def_readonly("readings", &sk::RestRule::readings)
      .def_readonly("period", &sk::RestRule::period)
      .def_readonly("timeout", &sk::RestRule::timeout);

  py::class_<sk::RestWait>(m, "RestWait")
      .def_readonly("at_rest", &sk::RestWait::at_rest)
      .def_readonly("readings", &sk::RestWait::readings)
      .def_readonly("slow", &sk::RestWait::slow)
      .def_readonly("longest_run", &sk::RestWait::longest_run)
      .def_readonly("last", &sk::RestWait::last)
      .def_readonly("lowest", &sk::RestWait::lowest)
      .def_readonly("highest", &sk::RestWait::highest);

  m.def(
      "wait_for_rest",
      [](const sk::RestRule& rule, const std::function<Eigen::VectorXd()>& read, const std::function<double()>& now,
         const std::function<void(double)>& sleep) { return sk::wait_for_rest(rule, read, now, sleep); },
      py::arg("rule"), py::kw_only(), py::arg("read"), py::arg("now"), py::arg("sleep"));

  py::class_<sk::RateStep>(m, "RateStep")
      .def_readonly("q", &sk::RateStep::q)
      .def_readonly("dq", &sk::RateStep::dq)
      .def_readonly("accel_bound", &sk::RateStep::accel_bound)
      .def_readonly("joint_limit", &sk::RateStep::joint_limit)
      .def_readonly("dt", &sk::RateStep::dt);

  py::class_<sk::StepBounds>(m, "StepBounds")
      .def_readonly("least", &sk::StepBounds::least)
      .def_readonly("most", &sk::StepBounds::most);

  py::class_<sk::RateLimiter>(m, "RateLimiter")
      .def(py::init<sk::RateLimits>(), py::arg("limits"))
      .def_property_readonly("limits", &sk::RateLimiter::limits)
      .def_property_readonly("joint_count", &sk::RateLimiter::joint_count)
      .def("step", &sk::RateLimiter::step, py::arg("q"), py::arg("dq"), py::arg("goal"), py::arg("dt"))
      .def("step_bounds", &sk::RateLimiter::step_bounds, py::arg("q"), py::arg("dq"), py::arg("dt"))
      .def("step_scale", &sk::RateLimiter::step_scale, py::arg("q"), py::arg("dq_step"), py::arg("dt"))
      .def("goal_within_range", &sk::RateLimiter::goal_within_range, py::arg("q"), py::arg("goal"))
      .def_static("stop_speed", py::vectorize(&sk::RateLimiter::stop_speed), py::arg("distance"), py::arg("dt"),
                  py::arg("accel"), py::arg("offset") = 0.0);

  py::class_<sk::PressStep>(m, "PressStep")
      .def_readonly("q", &sk::PressStep::q)
      .def_readonly("on_line", &sk::PressStep::on_line)
      .def_readonly("press", &sk::PressStep::press)
      .def_readonly("contact", &sk::PressStep::contact);

  m.def("cap_press", &sk::cap_press, py::kw_only(), py::arg("gradients"), py::arg("stiffness"), py::arg("q"),
        py::arg("ref"), py::arg("next"), py::arg("cap"));

  // sent and speeds are copies: the stream changes them on each step.
  py::class_<sk::JointStream>(m, "JointStream")
      .def(py::init<sk::RateLimits, double>(), py::arg("limits"), py::arg("rest_after"))
      .def_property_readonly("limits", [](const sk::JointStream& s) { return s.limiter().limits(); })
      .def_property_readonly("rest_after", &sk::JointStream::rest_after)
      .def_property_readonly("started", &sk::JointStream::started)
      .def_property_readonly("sent", [](const sk::JointStream& s) { return Eigen::VectorXd(s.sent()); })
      .def_property_readonly("speeds", [](const sk::JointStream& s) { return Eigen::VectorXd(s.speeds()); })
      .def("reset", py::overload_cast<const Eigen::VectorXd&, double>(&sk::JointStream::reset), py::arg("q"),
           py::arg("now"))
      .def("reset",
           py::overload_cast<const Eigen::VectorXd&, double, const Eigen::VectorXd&>(&sk::JointStream::reset),
           py::arg("q"), py::arg("now"), py::arg("speeds"))
      .def("step", &sk::JointStream::step, py::arg("goal"), py::arg("now"))
      .def("step_bounds", &sk::JointStream::step_bounds, py::arg("now"))
      .def("commit", &sk::JointStream::commit, py::arg("q_sent"))
      .def("set_limits", &sk::JointStream::set_limits, py::arg("limits"))
      .def("travel_time", &sk::JointStream::travel_time, py::arg("goal"), py::arg("dt"), py::arg("most") = 600.0);

  py::class_<sk::LinkPoints>(m, "LinkPoints")
      .def(py::init([](int link, const sk::PointRows& points, const Eigen::VectorXd& cover, double clearance) {
             return sk::LinkPoints{link, points.transpose(), cover, clearance};
           }),
           py::arg("link"), py::arg("points"), py::arg("cover"), py::arg("clearance"))
      .def_readonly("link", &sk::LinkPoints::link)
      .def_property_readonly("points", [](const sk::LinkPoints& l) { return sk::PointRows(l.points.transpose()); })
      .def_readonly("cover", &sk::LinkPoints::cover)
      .def_readonly("clearance", &sk::LinkPoints::clearance);

  py::class_<sk::Obstacle>(m, "Obstacle")
      .def(py::init<Eigen::Vector3d, Eigen::Vector3d>(), py::arg("lower"), py::arg("upper"))
      .def_readonly("lower", &sk::Obstacle::lower)
      .def_readonly("upper", &sk::Obstacle::upper);

  py::class_<sk::ObstacleCheckParams>(m, "ObstacleCheckParams")
      .def(py::init([](double rounding, double reach, int rounds, int halvings, int passes) {
             return sk::ObstacleCheckParams{rounding, reach, rounds, halvings, passes};
           }),
           py::arg("rounding") = 1e-9, py::arg("reach") = 1.0, py::arg("rounds") = 3, py::arg("halvings") = 4,
           py::arg("passes") = 8)
      .def_readonly("rounding", &sk::ObstacleCheckParams::rounding)
      .def_readonly("reach", &sk::ObstacleCheckParams::reach)
      .def_readonly("rounds", &sk::ObstacleCheckParams::rounds)
      .def_readonly("halvings", &sk::ObstacleCheckParams::halvings)
      .def_readonly("passes", &sk::ObstacleCheckParams::passes);

  py::class_<LockedObstacleCheck>(m, "ObstacleCheck")
      .def(py::init([](sk::Chain chain, std::vector<sk::LinkPoints> links, std::vector<sk::Obstacle> obstacles,
                       const Eigen::Matrix4d& base_pose, sk::ObstacleCheckParams params) {
             return new LockedObstacleCheck{
                 sk::ObstacleCheck(std::move(chain), std::move(links), std::move(obstacles), isometry(base_pose),
                                   params),
                 {}};
           }),
           py::arg("chain"), py::arg("links"), py::arg("obstacles"),
           py::arg("base_pose") = Eigen::Matrix4d::Identity().eval(),
           py::arg("params") = sk::ObstacleCheckParams{})
      .def_property_readonly("joint_count", [](const LockedObstacleCheck& c) { return c.check.joint_count(); })
      .def_property_readonly("links", [](const LockedObstacleCheck& c) { return c.check.links(); })
      .def_property_readonly("obstacles", [](const LockedObstacleCheck& c) { return c.check.obstacles(); })
      .def_property_readonly("base_pose",
                             [](const LockedObstacleCheck& c) { return Eigen::Matrix4d(c.check.base_pose().matrix()); })
      .def_property_readonly("params", [](const LockedObstacleCheck& c) { return c.check.params(); })
      .def(
          "clear_step",
          [](LockedObstacleCheck& c, const Eigen::VectorXd& sent, const Eigen::VectorXd& measured,
             const Eigen::VectorXd& step, double rate, const Eigen::VectorXd& low, const Eigen::VectorXd& high,
             bool within_farthest) {
            const std::lock_guard<std::mutex> hold(c.lock);
            return c.check.clear_step(sent, measured, step, rate, low, high, within_farthest);
          },
          py::arg("sent"), py::arg("measured"), py::arg("step"), py::arg("rate"), py::arg("low"), py::arg("high"),
          py::arg("within_farthest"), py::call_guard<py::gil_scoped_release>())
      .def(
          "least_gap",
          [](LockedObstacleCheck& c, const Eigen::VectorXd& q) {
            const std::lock_guard<std::mutex> hold(c.lock);
            return c.check.least_gap(q);
          },
          py::arg("q"), py::call_guard<py::gil_scoped_release>());

  py::enum_<sk::GuardUse>(m, "GuardUse").value("ENFORCE", sk::GuardUse::kEnforce).value("REPORT", sk::GuardUse::kReport);

  py::class_<sk::StreamTick>(m, "StreamTick")
      .def_readonly("step", &sk::StreamTick::step)
      .def_readonly("goal", &sk::StreamTick::goal)
      .def_readonly("goal_clip", &sk::StreamTick::goal_clip)
      .def_readonly("step_clip", &sk::StreamTick::step_clip)
      .def_readonly("step_scale", &sk::StreamTick::step_scale)
      .def_readonly("goal_cut", &sk::StreamTick::goal_cut)
      .def_readonly("obstacle_cut", &sk::StreamTick::obstacle_cut)
      .def_readonly("step_cut", &sk::StreamTick::step_cut);

  // A copy of the check, so a stream shares no work arrays with the ObstacleCheck or with another stream. The lock
  // keeps a clear_step on another thread from changing the arrays during the copy, which runs once for each stream.
  py::class_<sk::StreamObstacles>(m, "StreamObstacles")
      .def(py::init([](LockedObstacleCheck& c, double approach_rate) {
             const std::lock_guard<std::mutex> hold(c.lock);
             return sk::StreamObstacles{c.check, approach_rate};
           }),
           py::arg("check"), py::arg("approach_rate"))
      .def_readonly("approach_rate", &sk::StreamObstacles::approach_rate);

  // tick releases the GIL, so each call takes the lock: two threads do not change one stream at once. sent and speeds
  // are copies.
  struct Locked {
    sk::GuardedStream stream;
    std::mutex lock;
  };
  py::class_<Locked>(m, "GuardedStream")
      // `guard` has no default: a stream runs with no guard only where the caller passes None.
      .def(py::init([](sk::JointStream stream, std::optional<sk::Guard> guard,
                       std::optional<sk::StreamObstacles> obstacles) {
             return new Locked{sk::GuardedStream(std::move(stream), std::move(guard), std::move(obstacles)), {}};
           }),
           py::arg("stream"), py::arg("guard"), py::arg("obstacles") = py::none())
      .def_property_readonly("guard",
                             [](const Locked& g) -> const sk::Guard* {
                               const std::optional<sk::Guard>& guard = g.stream.guard();
                               return guard ? &*guard : nullptr;
                             })
      .def_property_readonly("started", [](Locked& g) {
        const std::lock_guard<std::mutex> hold(g.lock);
        return g.stream.stream().started();
      })
      .def_property_readonly("sent", [](Locked& g) {
        const std::lock_guard<std::mutex> hold(g.lock);
        return Eigen::VectorXd(g.stream.stream().sent());
      })
      .def_property_readonly("speeds", [](Locked& g) {
        const std::lock_guard<std::mutex> hold(g.lock);
        return Eigen::VectorXd(g.stream.stream().speeds());
      })
      .def(
          "reset",
          [](Locked& g, const Eigen::VectorXd& q, double now) {
            const std::lock_guard<std::mutex> hold(g.lock);
            g.stream.stream().reset(q, now);
          },
          py::arg("q"), py::arg("now"))
      .def(
          "reset",
          [](Locked& g, const Eigen::VectorXd& q, double now, const Eigen::VectorXd& speeds) {
            const std::lock_guard<std::mutex> hold(g.lock);
            g.stream.stream().reset(q, now, speeds);
          },
          py::arg("q"), py::arg("now"), py::arg("speeds"))
      .def(
          "step_bounds",
          [](Locked& g, double now) {
            const std::lock_guard<std::mutex> hold(g.lock);
            return g.stream.stream().step_bounds(now);
          },
          py::arg("now"))
      .def(
          "commit",
          [](Locked& g, const Eigen::VectorXd& q_sent) {
            const std::lock_guard<std::mutex> hold(g.lock);
            g.stream.stream().commit(q_sent);
          },
          py::arg("q_sent"))
      .def(
          "set_limits",
          [](Locked& g, sk::RateLimits limits) {
            const std::lock_guard<std::mutex> hold(g.lock);
            g.stream.stream().set_limits(std::move(limits));
          },
          py::arg("limits"))
      .def(
          "travel_time",
          [](Locked& g, const Eigen::VectorXd& goal, double dt, double most) {
            const std::lock_guard<std::mutex> hold(g.lock);
            return g.stream.stream().travel_time(goal, dt, most);
          },
          py::arg("goal"), py::arg("dt"), py::arg("most") = 600.0)
      .def(
          "tick",
          [](Locked& g, const Eigen::VectorXd& goal, const Eigen::VectorXd& q_read, double now, const Others& others,
             sk::GuardUse use) {
            const std::lock_guard<std::mutex> hold(g.lock);
            return g.stream.tick(goal, q_read, now, others, use);
          },
          py::arg("goal"), py::arg("q_read"), py::arg("now"), py::arg("others") = Others{},
          py::arg("use") = sk::GuardUse::kEnforce, py::call_guard<py::gil_scoped_release>());

  const sk::ReachParams reach{};
  py::class_<sk::ReachParams>(m, "ReachParams")
      .def(py::init([](double window, int max_iterations, double rotation_weight, double damping_singular_value,
                       Eigen::VectorXd posture, double posture_pull, double posture_weight, double self_push_band,
                       double plane_push_band, double push_weight) {
             return sk::ReachParams{window,       max_iterations, rotation_weight, damping_singular_value,
                                    std::move(posture), posture_pull, posture_weight, self_push_band,
                                    plane_push_band,    push_weight};
           }),
           py::kw_only(), py::arg("window") = reach.window, py::arg("max_iterations") = reach.max_iterations,
           py::arg("rotation_weight") = reach.rotation_weight,
           py::arg("damping_singular_value") = reach.damping_singular_value, py::arg("posture") = reach.posture,
           py::arg("posture_pull") = reach.posture_pull, py::arg("posture_weight") = reach.posture_weight,
           py::arg("self_push_band") = reach.self_push_band, py::arg("plane_push_band") = reach.plane_push_band,
           py::arg("push_weight") = reach.push_weight)
      .def_readonly("window", &sk::ReachParams::window)
      .def_readonly("max_iterations", &sk::ReachParams::max_iterations)
      .def_readonly("rotation_weight", &sk::ReachParams::rotation_weight)
      .def_readonly("damping_singular_value", &sk::ReachParams::damping_singular_value)
      .def_readonly("posture", &sk::ReachParams::posture)
      .def_readonly("posture_pull", &sk::ReachParams::posture_pull)
      .def_readonly("posture_weight", &sk::ReachParams::posture_weight)
      .def_readonly("self_push_band", &sk::ReachParams::self_push_band)
      .def_readonly("plane_push_band", &sk::ReachParams::plane_push_band)
      .def_readonly("push_weight", &sk::ReachParams::push_weight);

  py::class_<sk::ReachResult>(m, "ReachResult")
      .def_readonly("q", &sk::ReachResult::q)
      .def_readonly("start", &sk::ReachResult::start)
      .def_readonly("miss_m", &sk::ReachResult::miss_m)
      .def_readonly("miss_rad", &sk::ReachResult::miss_rad)
      .def_readonly("bound_sides", &sk::ReachResult::bound_sides)
      .def_readonly("self_bound", &sk::ReachResult::self_bound);

  py::class_<sk::HoldCount>(m, "HoldCount")
      .def(py::init<const std::vector<std::string>&>(), py::arg("sides"))
      .def("start_command", &sk::HoldCount::start_command)
      .def("hold_at", &sk::HoldCount::hold_at, py::arg("side"))
      .def("hold", &sk::HoldCount::hold<sk::ClipResult>, py::arg("result"))
      .def("hold", &sk::HoldCount::hold<sk::ReachResult>, py::arg("result"))
      .def_property_readonly("sides", &sk::HoldCount::sides)
      .def_property_readonly("self_pairs", &sk::HoldCount::self_pairs);

  py::class_<sk::ReachSolver>(m, "ReachSolver")
      .def(py::init([](sk::Guard guard, int tool_link, const Eigen::Matrix4d& tool, sk::ReachParams params) {
             return sk::ReachSolver(std::move(guard), tool_link, isometry(tool), std::move(params));
           }),
           py::arg("guard"), py::arg("tool_link"), py::arg("tool") = Eigen::Matrix4d::Identity().eval(),
           py::arg("params") = sk::ReachParams{})
      .def_property_readonly("guard", &sk::ReachSolver::guard)
      .def_property_readonly("tool_link", &sk::ReachSolver::tool_link)
      .def_property_readonly("tool", [](const sk::ReachSolver& s) { return matrix(s.tool()); })
      .def_property_readonly("params", &sk::ReachSolver::params)
      .def("tool_pose", [](const sk::ReachSolver& s, const Eigen::VectorXd& q) { return matrix(s.tool_pose(q)); },
           py::arg("q"))
      .def(
          "solve",
          [](const sk::ReachSolver& s, const Eigen::Matrix4d& target, const Eigen::VectorXd& q_ref,
             const sk::Opening& opening) { return s.solve(isometry(target), q_ref, opening); },
          py::arg("target"), py::arg("q_ref"), py::arg("opening") = sk::Opening{},
          py::call_guard<py::gil_scoped_release>());

  py::class_<sk::PoseTarget>(m, "PoseTarget")
      .def(py::init([](const Eigen::Matrix4d& pose) { return sk::PoseTarget{isometry(pose)}; }), py::arg("pose"))
      .def_property_readonly("pose", [](const sk::PoseTarget& t) { return matrix(t.pose); });

  py::class_<sk::JointTarget>(m, "JointTarget")
      .def(py::init<Eigen::VectorXd>(), py::arg("q"))
      .def_readonly("q", &sk::JointTarget::q);

  py::enum_<sk::OnMiss>(m, "OnMiss").value("FOLLOW", sk::OnMiss::kFollow).value("HOLD", sk::OnMiss::kHold);

  const sk::TrackParams track{};
  py::class_<sk::TrackParams> track_params(m, "TrackParams");
  track_params
      .def(py::init([](Eigen::VectorXd max_speed, Eigen::VectorXd max_accel, double max_dt, double standoff,
                       double slide_band, double reach_tolerance, sk::ReachParams reach, sk::OnMiss on_miss,
                       std::optional<sk::RangeBrake> brake) {
             sk::RateCaps caps{std::move(max_speed), std::move(max_accel), max_dt, std::move(brake)};
             return sk::TrackParams{std::move(caps), standoff, slide_band, reach_tolerance, std::move(reach), on_miss};
           }),
           py::kw_only(), py::arg("max_speed"), py::arg("max_accel"), py::arg("max_dt"),
           py::arg("standoff") = track.standoff, py::arg("slide_band") = track.slide_band,
           py::arg("reach_tolerance") = track.reach_tolerance, py::arg("reach") = track.reach,
           py::arg("on_miss") = track.on_miss, py::arg("brake") = py::none())
      .def_readonly("standoff", &sk::TrackParams::standoff)
      .def_readonly("slide_band", &sk::TrackParams::slide_band)
      .def_readonly("reach_tolerance", &sk::TrackParams::reach_tolerance)
      .def_readonly("reach", &sk::TrackParams::reach)
      .def_readonly("on_miss", &sk::TrackParams::on_miss);
  def_caps(track_params);

  py::enum_<sk::Hold>(m, "Hold")
      .value("REACH", sk::Hold::kReach)
      .value("JOINT_LIMIT", sk::Hold::kJointLimit)
      .value("SIDE", sk::Hold::kSide)
      .value("SELF", sk::Hold::kSelf)
      .value("OTHER", sk::Hold::kOther)
      .value("SPEED", sk::Hold::kSpeed)
      .value("ACCEL", sk::Hold::kAccel)
      .value("STALL", sk::Hold::kStall);

  py::class_<sk::TrackStep>(m, "TrackStep")
      .def_readonly("q", &sk::TrackStep::q)
      .def_readonly("dq", &sk::TrackStep::dq)
      .def_readonly("goal", &sk::TrackStep::goal)
      .def_readonly("miss_m", &sk::TrackStep::miss_m)
      .def_readonly("miss_rad", &sk::TrackStep::miss_rad)
      .def_readonly("held", &sk::TrackStep::held)
      .def_readonly("sides", &sk::TrackStep::sides)
      .def_readonly("others", &sk::TrackStep::others);

  const auto step = [](auto target) {
    return [](LockedTracker& t, const decltype(target)& goal, const Eigen::VectorXd& q_read, double dt,
              const Others& others) {
      const std::lock_guard<std::mutex> hold(t.lock);
      return t.tracker.step(goal, q_read, dt, others);
    };
  };
  py::class_<LockedTracker>(m, "Tracker")
      .def(py::init([](sk::Guard guard, int tool_link, const Eigen::Matrix4d& tool, sk::TrackParams params) {
             return new LockedTracker{sk::Tracker(std::move(guard), tool_link, isometry(tool), std::move(params)), {}};
           }),
           py::arg("guard"), py::arg("tool_link"), py::arg("tool") = Eigen::Matrix4d::Identity().eval(),
           py::arg("params"))
      .def_property_readonly("guard", [](const LockedTracker& t) -> const sk::Guard& { return t.tracker.guard(); })
      .def_property_readonly("solver", [](const LockedTracker& t) -> const sk::ReachSolver& { return t.tracker.solver(); })
      .def_property_readonly("params", [](const LockedTracker& t) -> const sk::TrackParams& { return t.tracker.params(); })
      .def_property_readonly("sent",
                             [](LockedTracker& t) {
                               const std::lock_guard<std::mutex> hold(t.lock);
                               return t.tracker.sent();
                             })
      .def(
          "reset",
          [](LockedTracker& t, const Eigen::VectorXd& q_read) {
            const std::lock_guard<std::mutex> hold(t.lock);
            t.tracker.reset(q_read);
          },
          py::arg("q_read"))
      .def("step", step(sk::PoseTarget{}), py::arg("target"), py::arg("q_read"), py::arg("dt"),
           py::arg("others") = Others{}, py::call_guard<py::gil_scoped_release>())
      .def("step", step(sk::JointTarget{}), py::arg("target"), py::arg("q_read"), py::arg("dt"),
           py::arg("others") = Others{}, py::call_guard<py::gil_scoped_release>());

  // These geometry functions release the GIL while reading zero-copy Eigen::Map views of caller-owned NumPy arrays;
  // callers must not mutate those arrays concurrently from another thread.
  m.def(
      "capsules_touching",
      [](const Array& first, const Array& second) {
        const auto a = map_rows<7>(first, "first");
        const auto b = map_rows<7>(second, "second");
        std::vector<std::uint8_t> hits;
        {
          const py::gil_scoped_release release;
          hits = sk::capsules_touching(a, b);
        }
        py::array_t<bool> out(static_cast<py::ssize_t>(hits.size()));
        bool* dst = out.mutable_data();
        for (std::size_t i = 0; i < hits.size(); ++i) dst[i] = hits[i] != 0;
        return out;
      },
      py::arg("first"), py::arg("second"));

  m.def(
      "capsules_overlap",
      [](const Array& first, const Array& second) {
        const auto a = map_rows<7>(first, "first");
        const auto b = map_rows<7>(second, "second");
        const py::gil_scoped_release release;
        return sk::capsules_overlap(a, b);
      },
      py::arg("first"), py::arg("second"));

  m.def(
      "capsules_lie_inside",
      [](const Array& inner, const Array& outer) {
        const auto a = map_rows<7>(inner, "inner");
        const auto b = map_rows<7>(outer, "outer");
        const py::gil_scoped_release release;
        return sk::capsules_lie_inside(a, b);
      },
      py::arg("inner"), py::arg("outer"));

  m.def(
      "hull_distance",
      [](const Array& first, const Array& second) {
        const auto a = map_rows<3>(first, "first");
        const auto b = map_rows<3>(second, "second");
        const py::gil_scoped_release release;
        return sk::hull_distance(a, b);
      },
      py::arg("first"), py::arg("second"));
}
