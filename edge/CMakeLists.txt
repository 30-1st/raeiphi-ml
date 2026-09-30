# ============================================================================
# RAEIPHI Edge Inference Module — CMake Build
# Author: Kymarli Fisher
# ============================================================================
cmake_minimum_required(VERSION 3.16)
project(raeiphi_inference VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- Compiler optimizations for edge deployment ---
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra -Wpedantic")

# --- Source files ---
set(SOURCES
    src/tensor.cpp
    src/layers.cpp
    src/model.cpp
)

# --- Inference library ---
add_library(raeiphi_inference_lib STATIC ${SOURCES})
target_include_directories(raeiphi_inference_lib PUBLIC include)

# --- Main executable ---
add_executable(raeiphi_inference src/main.cpp)
target_link_libraries(raeiphi_inference PRIVATE raeiphi_inference_lib)

# --- Test executable ---
add_executable(raeiphi_tests tests/test_inference.cpp)
target_link_libraries(raeiphi_tests PRIVATE raeiphi_inference_lib)

# --- CTest ---
enable_testing()
add_test(NAME unit_tests COMMAND raeiphi_tests)

# --- Install ---
install(TARGETS raeiphi_inference RUNTIME DESTINATION bin)
install(TARGETS raeiphi_inference_lib ARCHIVE DESTINATION lib)
install(FILES include/occupancy_model.hpp DESTINATION include/raeiphi)
