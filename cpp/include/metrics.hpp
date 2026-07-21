#pragma once

#include <string>
#include <vector>

namespace sim_metrics {

struct Sample {
  double simulation_time_s{};
  double x_m{};
  double y_m{};
  double z_m{};
  double yaw_deg{};
  double speed_kmh{};
  double acceleration_x_mps2{};
  double acceleration_y_mps2{};
};

struct Metrics {
  std::size_t row_count{};
  double duration_s{};
  double trajectory_length_m{};
  double maximum_speed_kmh{};
  double minimum_speed_kmh{};
  double maximum_deceleration_mps2{};
  double maximum_longitudinal_jerk_mps3{};
  double maximum_lateral_jerk_mps3{};
};

std::vector<Sample> load_trajectory_csv(const std::string& path);
Metrics calculate_metrics(const std::vector<Sample>& samples);
double trajectory_length(const std::vector<Sample>& samples);
double minimum_distance(const std::vector<double>& distances);
double time_to_collision(double distance_m, double ego_speed_mps,
                         double lead_speed_mps);
double time_headway(double distance_m, double ego_speed_mps);

}  // namespace sim_metrics
