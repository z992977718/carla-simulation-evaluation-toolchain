cmake_minimum_required(VERSION 3.12)
project(sim_metrics VERSION 0.1.0 LANGUAGES CXX)

option(ENABLE_SANITIZERS "Enable AddressSanitizer and UBSan" OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

function(enable_project_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive-)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endfunction()

add_library(sim_metrics src/metrics.cpp)
target_include_directories(sim_metrics PUBLIC include)

add_executable(metrics_cli src/metrics_cli.cpp)
target_link_libraries(metrics_cli PRIVATE sim_metrics)
add_executable(metrics_benchmark src/metrics_benchmark.cpp)
target_link_libraries(metrics_benchmark PRIVATE sim_metrics)
add_executable(test_metrics tests/test_metrics.cpp)
target_link_libraries(test_metrics PRIVATE sim_metrics)

enable_project_warnings(sim_metrics)
enable_project_warnings(metrics_cli)
enable_project_warnings(metrics_benchmark)
enable_project_warnings(test_metrics)

if(ENABLE_SANITIZERS AND NOT MSVC)
  target_compile_options(
    sim_metrics PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer
  )
  foreach(target metrics_cli metrics_benchmark test_metrics)
    target_compile_options(
      ${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer
    )
    target_link_libraries(${target} PRIVATE -fsanitize=address,undefined)
  endforeach()
endif()

enable_testing()
add_test(NAME metrics_unit_tests COMMAND test_metrics)
