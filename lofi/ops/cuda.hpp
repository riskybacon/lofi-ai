#pragma once

#ifdef __CUDACC__

#include <lofi/device.hpp>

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

template <typename T>
__global__ void subtract_kernel(T *z, const T *x, const T *y, const size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] - y[i];
    }
}

template <typename T> __global__ void subtract_kernel(T *z, const T *x, T y, const size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] - y;
    }
}

template <typename T>
__global__ void multiply_kernel(T *z, const T *x, const T *y, const size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] * y[i];
    }
}

template <typename T> __global__ void multiply_kernel(T *z, const T *x, T y, const size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] * y;
    }
}

template <typename T>
__global__ void divide_kernel(T *z, const T *x, const T *y, const size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] / y[i];
    }
}

template <typename T> __global__ void divide_kernel(T *z, const T *x, T y, const size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] / y;
    }
}

template <typename T, Device DST, Device SRC>
CALLABLE_HOST void copy(Vector<T, DST> &dst, const Vector<T, SRC> &src, cudaMemcpyKind kind) {
    if (dst.size() != src.size()) {
        throw std::invalid_argument("size mismatch");
    }

    CUDA_CALL(cudaMemcpy(dst.data(), src.data(), src.size() * sizeof(T), kind));
}

template <typename T> CALLABLE_HOST void copy(Vector<T, Device::CPU> &dst, const Vector<T, Device::CUDA> &src) {
    copy(dst, src, cudaMemcpyDeviceToHost);
}

template <typename T> CALLABLE_HOST void copy(Vector<T, Device::CUDA> &dst, const Vector<T, Device::CPU> &src) {
    copy(dst, src, cudaMemcpyHostToDevice);
}

template <typename T>
CALLABLE_HOST void add(Vector<T, CUDA> &z, const Vector<T, CUDA> &x, const Vector<T, CUDA> &y) {
    const unsigned int size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};

    add_kernel<<<blocks, threads>>>(z.data(), x.data(), y.data(), z.size());
}

template <typename T> CALLABLE_HOST void add(Vector<T, CUDA> &z, const Vector<T, CUDA> &x, const T &y) {
    const unsigned int size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};
    add_kernel<<<blocks, threads>>>(z.data(), x.data(), y, z.size());
}

template <typename T>
CALLABLE_HOST void subtract(Vector<T, CUDA> &z, const Vector<T, CUDA> &x, const Vector<T, CUDA> &y) {
    const unsigned int size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};

    subtract_kernel<<<blocks, threads>>>(z.data(), x.data(), y.data(), z.size());
}

template <typename T> CALLABLE_HOST void subtract(Vector<T, CUDA> &z, const Vector<T, CUDA> &x, const T &y) {
    const unsigned int size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};
    subtract_kernel<<<blocks, threads>>>(z.data(), x.data(), y, z.size());
}

template <typename T>
CALLABLE_HOST void multiply(Vector<T, CUDA> &z, const Vector<T, CUDA> &x, const Vector<T, CUDA> &y) {
    const unsigned int size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};

    multiply_kernel<<<blocks, threads>>>(z.data(), x.data(), y.data(), z.size());
}

template <typename T> CALLABLE_HOST void multiply(Vector<T, CUDA> &z, const Vector<T, CUDA> &x, const T &y) {
    const unsigned int size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};
    multiply_kernel<<<blocks, threads>>>(z.data(), x.data(), y, z.size());
}

template <typename T>
CALLABLE_HOST void divide(Vector<T, CUDA> &z, const Vector<T, CUDA> &x, const Vector<T, CUDA> &y) {
    const unsigned int size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};

    divide_kernel<<<blocks, threads>>>(z.data(), x.data(), y.data(), z.size());
}

template <typename T> CALLABLE_HOST void divide(Vector<T, CUDA> &z, const Vector<T, CUDA> &x, const T &y) {
    const unsigned int size = z.size();
    const dim3 threads = {32, 1, 1};
    const dim3 blocks = {(size + threads.x - 1) / threads.x, 1, 1};
    divide_kernel<<<blocks, threads>>>(z.data(), x.data(), y, z.size());
}

template <typename T>
__global__ void fillVector_with_layout_offsets_kernel(T *data, Layout *layout, TileDescriptor *tile) {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const auto [tile_layout, in_bounds] = layout->slice(tid, *tile);

    if (!in_bounds) {
        return;
    }

    for (auto offset : tile_layout) {
        atomicAdd(&data[offset], 1);
    }
}

template <typename T> CALLABLE_HOST void fillVector_with_layout_offsets(Vector<T, CUDA> &x) {
    const unsigned int size = x.size();
    const Layout &layout = x.layout();
    size_t tile_dim[3] = {1, 4, 1};
    span<const size_t> tile_dim_span{tile_dim};
    TileDescriptor tile(layout.extents(), tile_dim_span);

    const dim3 threads = {32, 1, 1}; // threads per block
    const unsigned int tile_size = tile.size();
    const dim3 blocks = {(tile_size + threads.x - 1) / threads.x, 1, 1};

    auto x_layout = copy_to_cuda(x.layout());
    auto x_tile = copy_to_cuda(tile);

    fillVector_with_layout_offsets_kernel<<<blocks, threads>>>(x.data(), x_layout.get(), x_tile.get());
    cudaDeviceSynchronize();
    std::cout << "tile.extents=[" << tile.extents[0] << ", " << tile.extents[1] << ", " << tile.extents[2] << "]"
              << std::endl;
    std::cout << "tile.dims=[" << tile.dims[0] << ", " << tile.dims[1] << ", " << tile.dims[2] << "]" << std::endl;
    std::cout << "tile.size()=" << tile.size() << std::endl;
    std::cout << "size=" << size << std::endl;
    std::cout << "extents=" << x.extents() << std::endl;
    std::cout << "blocks.x=" << blocks.x << std::endl;
    std::cout << "threads.x=" << threads.x << std::endl;
    // std::cout << "elems_per_thread=" << elem_per_thread << std::endl;
    // std::cout << "elems_per_block=" << elems_per_block << std::endl;
}

template <typename T> __global__ void touch_elements_once_kernel(T *data, Layout *layout, TileDescriptor *tile_descr) {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const auto [tile_layout, in_bounds] = layout->slice(tid, *tile_descr);

    if (!in_bounds) {
        return;
    }

    for (auto offset : tile_layout) {
        atomicAdd(&data[offset], 1);
    }
}

/**
 * @brief Touch each element in the tensor once. Broadcasted tensors may have some elements repeated.
 */
template <typename T>
CALLABLE_HOST void touch_elements_once(Vector<T, CUDA> &x, const array<size_t, MAX_RANK> &tile_dims) {
    const Layout &layout = x.layout();
    TileDescriptor tile_descr(layout.extents(), tile_dims);

    const dim3 threads = {32, 1, 1}; // threads per block
    const unsigned int tile_size = tile_descr.size();
    const dim3 blocks = {(tile_size + threads.x - 1) / threads.x, 1, 1};

    auto d_layout = copy_to_cuda(x.layout());
    auto d_tile_descr = copy_to_cuda(tile_descr);

    touch_elements_once_kernel<<<blocks, threads>>>(x.data(), d_layout.get(), d_tile_descr.get());
}

template <typename T> __global__ void fill_value_kernel(T *arr, size_t n, T val) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        arr[idx] = val;
    }
}

template <typename T> CALLABLE_HOST void fill_value(Vector<T, Device::CUDA> &tensor, const T &v) {
    const unsigned int n = tensor.size();
    const unsigned int threads = 128;
    const unsigned int blocks = (n + threads - 1) / threads;

    fill_value_kernel<<<blocks, threads>>>(tensor.data(), tensor.size(), v);
}

#endif