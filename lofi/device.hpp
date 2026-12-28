/**
 * @brief Where the elements of a tensor are, and how to get memory there
 */
#pragma once

#include <cstddef>
#include <cstring>
#include <memory>

enum class Device { CPU, CUDA };

/**
 * @brief Allocates memory on a device, and sets it to zero
 *
 * lofi/cuda.hpp has the one for Device::CUDA, so programs that only use the CPU don't need CUDA.
 */
template <Device D>
struct Memory;

struct Recording;

/**
 * @brief Only set while a CudaGraph is recorded, see lofi/cuda_graph.hpp
 */
inline std::shared_ptr<Recording> current_recording;

template <>
struct Memory<Device::CPU> {
    /**
     * @brief Memory with undefined values, that frees itself
     */
    template <typename T>
    static std::shared_ptr<T[]> allocate(const size_t size) {
        return std::make_shared_for_overwrite<T[]>(size);
    }

    static void set_zero(void *values, const size_t num_bytes) { std::memset(values, 0, num_bytes); }
};
