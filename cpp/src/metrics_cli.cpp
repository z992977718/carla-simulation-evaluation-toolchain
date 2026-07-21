#include "metrics.hpp"

#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: metrics_cli trajectory.csv\n";
    return 2;
  }
  try {
    const auto metrics =
        sim_metrics::calculate_metrics(sim_metrics::load_trajectory_csv(argv[1]));
    std::cout << std::setprecision(17)
              << "row_count=" << metrics.row_count << '\n'
              << "duration_s=" << metrics.duration_s << '\n'
              << "trajectory_length_m=" << metrics.trajectory_length_m << '\n'
              << "maximum_speed_kmh=" << metrics.maximum_speed_kmh << '\n'
              << "minimum_speed_kmh=" << metrics.minimum_speed_kmh << '\n'
              << "maximum_deceleration_mps2="
              << metrics.maximum_deceleration_mps2 << '\n'
              << "maximum_longitudinal_jerk_mps3="
              << metrics.maximum_longitudinal_jerk_mps3 << '\n'
              << "maximum_lateral_jerk_mps3="
              << metrics.maximum_lateral_jerk_mps3 << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
