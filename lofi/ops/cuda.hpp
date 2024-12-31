#pragma once

#ifdef __CUDACC__

#include <lofi/device.hpp>
#include <lofi/impl/_tensor.hpp>

template <typename T>
__global__ void add_kernel(T *z, const T *x, const T *y, const size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] + y[i];
    }
}

template <typename T> __global__ void add_kernel(T *z, const T *x, T y, const size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] + y;
    }
}

constexpr Device CUDA = Device::CUDA;

template <typename T> void add(_Tensor<T, CUDA> &z, const _Tensor<T, CUDA> &x, const _Tensor<T, CUDA> &y) {
    std::cout << "GPU add" << std::endl;
    const size_t size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};

    add_kernel<<<blocks, threads>>>(z.ptr(), x.ptr(), y.ptr(), z.size());
}

template <typename T> void add(_Tensor<T, CUDA> &z, const _Tensor<T, CUDA> &x, const T &y) {
    std::cout << "GPU add" << std::endl;
    const size_t size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};
    add_kernel<<<blocks, threads>>>(z.ptr(), x.ptr(), y, z.size());
}

#endif