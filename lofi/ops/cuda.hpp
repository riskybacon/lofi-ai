#pragma once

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

template <typename T>
__global__ void sum_impl_cuda(T *y, Layout *g_y_layout, const T* x, const Layout *g_x_layout, const size_t axis, const size_t size, const size_t chunk_size) {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    extern __shared__ Layout layout[];

    if (tid > size) {
        return;
    }

    if (threadIdx.x == 0) {
        layout[0] = *g_y_layout;
        layout[1] = *g_x_layout;
    }

    __syncthreads();

    Layout *y_layout = &layout[0];
    Layout *x_layout = &layout[1];

    sum_impl_kernel(y, y_layout, x, x_layout, axis, size, chunk_size, tid);
}

template <typename T> void sum_impl(Vector<T, Device::CUDA> &y, const Vector<T, Device::CUDA> &x, const size_t axis) {
    T *y_data = y.data();
    const T *x_data = x.data();
    const Layout *y_layout = y.layout_ptr();
    const Layout *x_layout = x.layout_ptr();

    const unsigned int total_threads = y_layout->size(); // 1 element per thread
    const unsigned int threads = 128; // number of threads per block
    const unsigned int blocks = (total_threads + threads - 1) / threads;

    const auto d_y_layout = copy_to_cuda(y_layout);
    const auto d_x_layout = copy_to_cuda(x_layout);
    const unsigned int shared_mem = sizeof(Layout) * 2;
    sum_impl_cuda<<<blocks, threads, shared_mem>>>(y.data(), d_y_layout.get(), x.data(), d_x_layout.get(), axis, total_threads, 1);
}

/**
 * @brief select embeddings from a batch of contexts. Each context is a list of tokens.
 * 
 * Dimensions:
 *   embeddings = (num_tokens, embedding_size)
 *   batch = (batch_size, context_size)
 *   out = (batch_size, context_size, embedding_size)
 *
 * @param out The output tensor, must have extents (batch_size, context_size, embedding_size)
 * @param embeddings The embeddings tensor, must have extents (num_tokens, embedding_size)
 * @param batch The batch tensor, must have extents (batch_size, context_size)
 */
template<typename T>
void select_embeddings(Vector<T, Device::CUDA> &out, const Vector<T, Device::CUDA> &embeddings, const Vector<size_t, Device::CUDA> &batch) {
    // TODO: Move to CUDA

    // Uses the CPU implementation. The data is copied from the device, to the host,
    // the cpu implementation is called, and the result is copied back to the device.
    T* out_host_data = new T[out.size()];
    T* embeddings_host_data = new T[embeddings.size()];
    size_t* batch_host_data = new size_t[batch.size()];

    Vector<T, Device::CPU> out_host(out.layout(), out.size(), out_host_data);
    Vector<T, Device::CPU> embeddings_host(embeddings.layout(), embeddings.size(), embeddings_host_data);
    Vector<size_t, Device::CPU> batch_host(batch.layout(), batch.size(), batch_host_data);

    copy(embeddings_host, embeddings);
    copy(batch_host, batch);

    select_embeddings(out_host, embeddings_host, batch_host);

    copy(out, out_host);

    delete out_host_data;
    delete embeddings_host_data;
    delete batch_host_data;
}