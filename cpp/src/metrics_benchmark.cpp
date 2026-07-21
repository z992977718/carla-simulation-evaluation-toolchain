#include "metrics.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: metrics_benchmark trajectory.csv iterations\n";
    return 2;
  }
  try {
    const int iterations = std::stoi(argv[2]);
    if (iterations <= 0) {
      throw std::invalid_argument("iterations must be greater than zero");
    }
    const auto samples = sim_metrics::load_trajectory_csv(argv[1]);
    const auto started = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
      volatile auto metrics = sim_metrics::calculate_metrics(samples);
      (void)metrics;
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started);
    std::cout << "{\"rows\":" << samples.size() << ",\"iterations\":"
              << iterations << ",\"elapsed_ms\":" << elapsed.count()
              << ",\"compiler\":\""
#ifdef _MSC_VER
              << "MSVC " << _MSC_VER
#else
              << __VERSION__
#endif
              << "\"}\n";
  } catch (const std::exception& error) {
    std::cerr << "benchmark failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
