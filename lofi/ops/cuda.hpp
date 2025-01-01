#pragma once

#ifdef __CUDACC__

#include <lofi/device.hpp>
#include <lofi/impl/_tensor.hpp>

constexpr Device CUDA = Device::CUDA;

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

template <typename T, Device DST, Device SRC>
CALLABLE_HOST void copy(_Tensor<T, DST> &dst, const _Tensor<T, SRC> &src, cudaMemcpyKind kind) {
    if (dst.size() != src.size()) {
        throw std::invalid_argument("size mismatch");
    }

    CUDA_CALL(cudaMemcpy(dst.data(), src.data(), src.size() * sizeof(T), kind));
}

template <typename T> CALLABLE_HOST void copy(_Tensor<T, Device::CPU> &dst, const _Tensor<T, Device::CUDA> &src) {
    copy(dst, src, cudaMemcpyDeviceToHost);
}

template <typename T> CALLABLE_HOST void copy(_Tensor<T, Device::CUDA> &dst, const _Tensor<T, Device::CPU> &src) {
    copy(dst, src, cudaMemcpyHostToDevice);
}

template <typename T>
CALLABLE_HOST void add(_Tensor<T, CUDA> &z, const _Tensor<T, CUDA> &x, const _Tensor<T, CUDA> &y) {
    const unsigned int size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};

    add_kernel<<<blocks, threads>>>(z.data(), x.data(), y.data(), z.size());
}

template <typename T> CALLABLE_HOST void add(_Tensor<T, CUDA> &z, const _Tensor<T, CUDA> &x, const T &y) {
    const unsigned int size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};
    add_kernel<<<blocks, threads>>>(z.data(), x.data(), y, z.size());
}

template <typename T> __global__ void fill_tensor_with_layout_offsets_kernel(T *data, Layout *layout, size_t tile0, size_t tile1, size_t tile2) {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    const size_t num_threads_d3 = 1;
    const size_t num_threads_d2 = (layout->extents(2) / tile2) * num_threads_d3;  // 4
    const size_t num_threads_d1 = (layout->extents(1) / tile1) * num_threads_d2; // 4 * 2 = 8
    const size_t num_threads_d0 = (layout->extents(0) / tile0) * num_threads_d1; // 8 * 20 = 160

    const size_t d2 = (tid / num_threads_d3) * tile2 % layout->extents(2);
    const size_t d1 = (tid / num_threads_d2) * tile1 % layout->extents(1);
    const size_t d0 = (tid / num_threads_d1) * tile0;

    if (d0 > layout->extents(0)) {
        return;
    }

    const auto tile_layout = layout->slice({{d0,d0+tile0}, {d1,d1+tile1}, {d2,d2+tile2}});

    for (auto offset : tile_layout) {
        data[offset] = tid;
    }
}

template <typename T> CALLABLE_HOST void fill_tensor_with_layout_offsets(_Tensor<T, CUDA> &x) {
    const unsigned int size = x.size();
    // const dim3 blocks = {2, 1, 1};
    // const dim3 threads = {(size + blocks.x - 1) / blocks.x, 1, 1};

    const dim3 elem_dim = {1, 2, 2};
    const size_t elem_per_thread = elem_dim.x * elem_dim.y * elem_dim.z;
    const dim3 threads = {32, 1, 1};  // threads per block
    const unsigned int elems_per_block = threads.x * threads.y * threads.z * elem_per_thread;
    const dim3 blocks = {(size + elems_per_block - 1) / elems_per_block, 1, 1};

    auto x_layout = copy_to_cuda(x.layout());

    fill_tensor_with_layout_offsets_kernel<<<blocks, threads>>>(x.data(), x_layout.get(), elem_dim.x, elem_dim.y, elem_dim.z);

    std::cout << "size=" << size << std::endl;
    std::cout << "extents=" << x.extents() << std::endl;
    std::cout << "blocks.x=" << blocks.x << std::endl;
    std::cout << "threads.x=" << threads.x << std::endl;
    std::cout << "elems_per_block=" << elems_per_block << std::endl;
    std::cout << "elems_per_thread=" << elem_per_thread << std::endl;
}

#endif