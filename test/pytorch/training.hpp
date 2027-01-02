/**
 * @brief What the programs need that train a model like PyTorch does: numbers from stdin, and the results on stdout
 */
#pragma once

#include <algorithm>
#include <format>
#include <iostream>
#include <stdexcept>

#include <examples/device.hpp>

template <typename T>
T read() {
    T value;
    if (!(std::cin >> value)) {
        throw std::runtime_error("The input ends too early");
    }
    return value;
}

template <typename T>
Tensor<T, device> read_tensor(const extent_type &extents) {
    const Tensor<T> out(extents);
    std::ranges::generate(out, read<T>);
    return out.template to<device>();
}

/**
 * @brief Give the parameters of a model the start values that PyTorch uses
 */
inline void read_parameters(const std::vector<Tensor<double, device>> &parameters) {
    no_grad ng_;
    for (auto parameter : parameters) {
        parameter.fill_value(0);
        parameter += read_tensor<double>(parameter.extents());
    }
}

inline void print_parameters(const std::vector<Tensor<double, device>> &parameters) {
    for (const auto &parameter : parameters) {
        for (const double x : parameter.to<Device::CPU>()) {
            std::cout << std::format("{}\n", x);
        }
    }
}

/**
 * @brief Whether the program has to stop, because it is for the GPU and there is none
 */
inline bool is_gpu_missing() {
#ifdef RUN_ON_GPU
    int num_gpus = 0;
    return cudaGetDeviceCount(&num_gpus) != cudaSuccess || num_gpus == 0;
#else
    return false;
#endif
}
