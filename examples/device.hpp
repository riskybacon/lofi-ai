/**
 * @brief The device that a program runs on, and the element type of its matrix products
 *
 * CMake compiles some programs again with RUN_ON_GPU, and with BF16_PRODUCTS.
 */
#pragma once

#include <lofi/tensor.hpp>

#ifdef RUN_ON_GPU
#include <lofi/cuda.hpp>
inline constexpr Device device = Device::CUDA;
#else
inline constexpr Device device = Device::CPU;
#endif

#ifdef BF16_PRODUCTS
#include <stdfloat>
using InProducts = std::bfloat16_t;
#else
using InProducts = float;
#endif
