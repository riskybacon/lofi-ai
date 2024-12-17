#pragma once

template<typename T>
using TensorCuda = Tensor<T, Device::CUDA>;

template <typename T>
__global__ void add_kernel(T *z, const T *x, const T *y, const size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] + y[i];
    }
}

template <typename T> void add(TensorCuda<T> &z, const TensorCuda<T> &x, const TensorCuda<T> &y) {
    std::cout << "GPU add" << std::endl;
    const size_t size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};
    add_kernel<<<blocks, threads>>>(z.ptr(), x.ptr(), y.ptr(), z.size());
}
