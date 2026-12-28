/**
 * @brief The device that a program runs on. CMake compiles some programs a second time, with RUN_ON_GPU.
 */
#pragma once

#include <lofi/tensor.hpp>

#ifdef RUN_ON_GPU
#include <lofi/cuda.hpp>
inline constexpr Device device = Device::CUDA;
#else
inline constexpr Device device = Device::CPU;
#endif
