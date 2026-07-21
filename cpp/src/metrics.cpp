#include "metrics.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace sim_metrics {
namespace {
constexpr double kPi = 3.14159265358979323846;

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream stream(line);
  std::string field;
  while (std::getline(stream, field, ',')) fields.push_back(field);
  return fields;
}
}  // namespace

std::vector<Sample> load_trajectory_csv(const std::string& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open trajectory CSV: " + path);
  std::string line;
  if (!std::getline(input, line)) throw std::runtime_error("empty CSV");
  const auto headers = split_csv(line);
  std::unordered_map<std::string, std::size_t> index;
  for (std::size_t i = 0; i < headers.size(); ++i) index[headers[i]] = i;
  const std::vector<std::string> required = {
      "simulation_time_s", "x_m", "y_m", "z_m", "yaw_deg", "speed_kmh",
      "acceleration_x_mps2", "acceleration_y_mps2"};
  for (const auto& name : required)
    if (index.find(name) == index.end())
      throw std::runtime_error("missing CSV field: " + name);

  std::vector<Sample> samples;
  while (std::getline(input, line)) {
    if (line.empty()) continue;
    const auto values = split_csv(line);
    auto value = [&](const std::string& name) {
      return std::stod(values.at(index.at(name)));
    };
    samples.push_back({value("simulation_time_s"), value("x_m"), value("y_m"),
                       value("z_m"), value("yaw_deg"), value("speed_kmh"),
                       value("acceleration_x_mps2"),
                       value("acceleration_y_mps2")});
  }
  if (samples.empty()) throw std::runtime_error("trajectory has no rows");
  return samples;
}

double trajectory_length(const std::vector<Sample>& samples) {
  double total = 0.0;
  for (std::size_t i = 1; i < samples.size(); ++i) {
    const double dx = samples[i].x_m - samples[i - 1].x_m;
    const double dy = samples[i].y_m - samples[i - 1].y_m;
    const double dz = samples[i].z_m - samples[i - 1].z_m;
    total += std::sqrt(dx * dx + dy * dy + dz * dz);
  }
  return total;
}

Metrics calculate_metrics(const std::vector<Sample>& samples) {
  if (samples.empty()) throw std::invalid_argument("samples cannot be empty");
  std::vector<double> longitudinal;
  std::vector<double> lateral;
  double max_speed = -std::numeric_limits<double>::infinity();
  double min_speed = std::numeric_limits<double>::infinity();
  for (const auto& sample : samples) {
    const double yaw = sample.yaw_deg * kPi / 180.0;
    longitudinal.push_back(sample.acceleration_x_mps2 * std::cos(yaw) +
                           sample.acceleration_y_mps2 * std::sin(yaw));
    lateral.push_back(-sample.acceleration_x_mps2 * std::sin(yaw) +
                      sample.acceleration_y_mps2 * std::cos(yaw));
    max_speed = std::max(max_speed, sample.speed_kmh);
    min_speed = std::min(min_speed, sample.speed_kmh);
  }
  double max_long_jerk = 0.0;
  double max_lat_jerk = 0.0;
  for (std::size_t i = 1; i < samples.size(); ++i) {
    const double dt = samples[i].simulation_time_s - samples[i - 1].simulation_time_s;
    if (dt <= 0.0) throw std::invalid_argument("time must be increasing");
    max_long_jerk =
        std::max(max_long_jerk, std::abs((longitudinal[i] - longitudinal[i - 1]) / dt));
    max_lat_jerk =
        std::max(max_lat_jerk, std::abs((lateral[i] - lateral[i - 1]) / dt));
  }
  return {samples.size(),
          samples.back().simulation_time_s - samples.front().simulation_time_s,
          trajectory_length(samples),
          max_speed,
          min_speed,
          std::max(0.0, -*std::min_element(longitudinal.begin(), longitudinal.end())),
          max_long_jerk,
          max_lat_jerk};
}

double minimum_distance(const std::vector<double>& distances) {
  if (distances.empty()) throw std::invalid_argument("distances cannot be empty");
  return *std::min_element(distances.begin(), distances.end());
}

double time_to_collision(double distance_m, double ego_speed_mps,
                         double lead_speed_mps) {
  const double closing = ego_speed_mps - lead_speed_mps;
  return distance_m >= 0.0 && closing > 0.0
             ? distance_m / closing
             : std::numeric_limits<double>::infinity();
}

double time_headway(double distance_m, double ego_speed_mps) {
  return distance_m >= 0.0 && ego_speed_mps > 0.0
             ? distance_m / ego_speed_mps
             : std::numeric_limits<double>::infinity();
}
}  // namespace sim_metrics
