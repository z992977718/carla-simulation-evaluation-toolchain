#include "metrics.hpp"

#include <cmath>
#include <iostream>
#include <string>

namespace {

int failures = 0;

void expect_close(const std::string& name, double actual, double expected) {
  if (std::abs(actual - expected) >= 1e-12) {
    std::cerr << name << " failed: expected " << expected << ", actual "
              << actual << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  using sim_metrics::Sample;
  const std::vector<Sample> samples = {
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      {1.0, 3.0, 4.0, 0.0, 0.0, 18.0, -2.0, 1.0}};
  const auto metrics = sim_metrics::calculate_metrics(samples);
  expect_close("trajectory_length_m", metrics.trajectory_length_m, 5.0);
  expect_close(
      "maximum_deceleration_mps2",
      metrics.maximum_deceleration_mps2,
      2.0);
  expect_close(
      "maximum_longitudinal_jerk_mps3",
      metrics.maximum_longitudinal_jerk_mps3,
      2.0);
  expect_close(
      "maximum_lateral_jerk_mps3",
      metrics.maximum_lateral_jerk_mps3,
      1.0);
  expect_close(
      "time_to_collision",
      sim_metrics::time_to_collision(20.0, 10.0, 5.0),
      4.0);
  expect_close(
      "time_headway",
      sim_metrics::time_headway(20.0, 10.0),
      2.0);
  expect_close(
      "minimum_distance",
      sim_metrics::minimum_distance({5.0, 2.0, 3.0}),
      2.0);
  if (failures != 0) {
    std::cerr << failures << " metrics test(s) failed\n";
    return 1;
  }
  std::cout << "metrics tests passed\n";
  return 0;
}
