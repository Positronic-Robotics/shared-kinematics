cmake_minimum_required(VERSION 3.18)

project(shared_kinematics LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SHARED_KINEMATICS_PYTHON "Build the Python module" ON)
option(SHARED_KINEMATICS_TESTS "Build the C++ tests and the timing run" OFF)

# Eigen: an installed package, else the headers at EIGEN3_INCLUDE_DIR, else Eigen 3.4.0 from its release archive.
find_package(Eigen3 3.3 CONFIG QUIET)
if (NOT TARGET Eigen3::Eigen)
  if (NOT EIGEN3_INCLUDE_DIR AND DEFINED ENV{EIGEN3_INCLUDE_DIR})
    set(EIGEN3_INCLUDE_DIR "$ENV{EIGEN3_INCLUDE_DIR}")
  endif()
  if (NOT EIGEN3_INCLUDE_DIR)
    include(FetchContent)
    if (POLICY CMP0135)
      cmake_policy(SET CMP0135 NEW)
    endif()
    # SOURCE_SUBDIR names no CMakeLists.txt: the archive gives the headers and builds nothing.
    FetchContent_Declare(eigen
      URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
      URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
      SOURCE_SUBDIR headers-only)
    FetchContent_MakeAvailable(eigen)
    set(EIGEN3_INCLUDE_DIR "${eigen_SOURCE_DIR}")
  endif()
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${EIGEN3_INCLUDE_DIR}")
endif()

add_library(shared_kinematics INTERFACE)
add_library(shared_kinematics::shared_kinematics ALIAS shared_kinematics)
target_include_directories(shared_kinematics INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(shared_kinematics INTERFACE Eigen3::Eigen)
target_compile_features(shared_kinematics INTERFACE cxx_std_17)

if (SHARED_KINEMATICS_PYTHON)
  set(PYBIND11_FINDPYTHON NEW)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core src/bindings.cpp)
  # No fused multiply-add: an aarch64 wheel rounds as an x86-64 wheel does.
  target_compile_options(_core PRIVATE $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-ffp-contract=off>)
  target_link_libraries(_core PRIVATE shared_kinematics)
  install(TARGETS _core LIBRARY DESTINATION shared_kinematics)
  # The headers ship in the wheel, so a C++ driver can build against the same core.
  install(DIRECTORY include/ DESTINATION shared_kinematics/include)
endif()

if (SHARED_KINEMATICS_TESTS)
  enable_testing()
  foreach (name test_guard test_hull_offsets bench_guard test_fuzz_cases test_fuzz_scale test_rate_limiter test_rate_limiter_heap
                make_rate_cases test_joint_stream test_guarded_stream test_reach bench_reach test_tracker bench_tracker
                test_obstacle_check test_speed_limits test_geometry test_press_cap test_rest test_hold_count test_press_limit
                test_nearest_step test_slide_step test_gripper_report)
    add_executable(${name} tests/${name}.cpp)
    target_include_directories(${name} PRIVATE tests)
    target_link_libraries(${name} PRIVATE shared_kinematics)
    target_compile_options(${name} PRIVATE -Wall -Wextra -Werror)
  endforeach()
  foreach (name test_fuzz_cases test_fuzz_scale)
    target_compile_definitions(${name} PRIVATE SK_FUZZ_URDF="${CMAKE_CURRENT_SOURCE_DIR}/data/fr3.urdf")
    add_test(NAME ${name} COMMAND ${name})
  endforeach()
  target_compile_definitions(test_rate_limiter PRIVATE SK_RATE_CASES="${CMAKE_CURRENT_SOURCE_DIR}/tests/rate_cases.txt")
  add_test(NAME test_guard COMMAND test_guard)
  add_test(NAME test_hull_offsets COMMAND test_hull_offsets)
  add_test(NAME test_rate_limiter COMMAND test_rate_limiter)
  add_test(NAME test_rate_limiter_heap COMMAND test_rate_limiter_heap)
  add_test(NAME test_joint_stream COMMAND test_joint_stream)
  add_test(NAME test_guarded_stream COMMAND test_guarded_stream)
  add_test(NAME test_reach COMMAND test_reach)
  add_test(NAME test_tracker COMMAND test_tracker)
  add_test(NAME test_obstacle_check COMMAND test_obstacle_check)
  add_test(NAME test_speed_limits COMMAND test_speed_limits)
  add_test(NAME test_geometry COMMAND test_geometry)
  add_test(NAME test_press_cap COMMAND test_press_cap)
  add_test(NAME test_press_limit COMMAND test_press_limit)
  add_test(NAME test_nearest_step COMMAND test_nearest_step)
  add_test(NAME test_slide_step COMMAND test_slide_step)
  add_test(NAME test_rest COMMAND test_rest)
  add_test(NAME test_hold_count COMMAND test_hold_count)
  add_test(NAME test_gripper_report COMMAND test_gripper_report)
endif()
