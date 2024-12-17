#pragma once

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>

template <typename T, Device D> class Allocator {
    static_assert(false, "Allocator is not defined for the specified Device.");
};

template <typename T> class Allocator<T, Device::CPU> {
  public:
    static std::shared_ptr<T[]> allocate(size_t size) {
        return std::shared_ptr<T[]>(new T[size], std::default_delete<T[]>());
    }
};

template <typename T> class Allocator<T, Device::CUDA> {
  public:
    static std::shared_ptr<T[]> allocate(size_t size) {
        T *ptr;
        const size_t size_bytes = sizeof(T) * size;
        CUDA_CALL(cudaMalloc(&ptr, size_bytes));
        return std::shared_ptr<T[]>(ptr, [](T *p) { CUDA_CALL(cudaFree(p)); });
    }
};
