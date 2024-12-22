#pragma once

#if !defined(__CUDA_ARCH__)
#include <memory>
#endif

#include <lofi/device.hpp>

template <typename T, Device Device>
struct TensorStorage {};


template<Device Device>
struct LayoutStorage {};

#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
// Code compiled for the GPU (device)
struct LayoutStorage<> {
    using pointer = Layout *;
    // no allocate method, allocation not allowed on the device
};

struct TensorStorage<> {
    using pointer = T *;
    // no allocate method, allocation not allowed on the device
};

#elif defined(__CUDACC__)

template<typename T>
std::shared_ptr<T> cuda_malloc_shared_ptr(size_t n) {
    const size_t size_bytes = sizeof(T) * n;
    T *ptr;
    CUDA_CALL(cudaMalloc(&ptr, size_bytes));
    return std::shared_ptr<T>(ptr, [](T *p) { CUDA_CALL(cudaFree(p)); });
}

// Code compiled with nvcc for the host (CPU)
struct LayoutStorage<Device::CUDA> {
    using pointer = std::shared_ptr<Layout>;

    CALLABLE_HOST static pointer allocate(size_t n) {
        constexpr size_t size_bytes = sizeof(Layout);
        Layout *ptr;
        CUDA_CALL(cudaMalloc(&ptr, size_bytes));
        return std::shared_ptr<Layout>(ptr, [](Layout *p) { CUDA_CALL(cudaFree(p)); });
    }
};

struct TensorStorage<Device::CUDA> {
    using pointer = std::shared_ptr<T[]>;

    CALLABLE_HOST static pointer allocate(size_t n) {
        constexpr size_t size_bytes = sizeof(T) * n;
        T *ptr;
        CUDA_CALL(cudaMalloc(&ptr, size_bytes));
        return pointer(ptr, [](T *p) { CUDA_CALL(cudaFree(p)); });
    }
};


struct LayoutStorage<Device::CPU> {
    using pointer = std::shared_ptr<Layout>;

    CALLABLE_HOST static pointer allocate(size_t n) {
      return pointer(new Layout(), std::default_delete<Layout>());
    }
};

struct TensorStorage<Device::CPU> {
    using pointer = std::shared_ptr<T[]>;

    CALLABLE_HOST static pointer allocate(size_t n) {
        return std::shared_ptr<T[]>(new T[size], std::default_delete<T[]>());
    }
};

#else
// Code compiled with g++ (CPU)
struct LayoutStorage<Device::CPU> {
    using pointer = std::shared_ptr<Layout>;

    CALLABLE_HOST static pointer allocate(size_t n) {
      return pointer(new Layout(), std::default_delete<Layout>());
    }
};
#endif