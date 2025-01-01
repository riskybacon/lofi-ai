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

template <typename T>
__global__ void fill_tensor_with_layout_offsets_kernel_candidate_but_doesnt_work(T *data, Layout *layout, size_t tile0,
                                                                                 size_t tile1, size_t tile2) {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    const size_t num_threads_d2 = 1;
    const size_t num_threads_d1 = ((layout->extents(2) + tile2 - 1) / tile2) * num_threads_d2; // 3
    const size_t num_threads_d0 = ((layout->extents(1) + tile1 - 1) / tile1) * num_threads_d1; // 6

    const size_t s2 = (tid / num_threads_d2) * tile2 % layout->extents(2); // (3 / 1) * 3 % 8 = 3
    const size_t s1 = (tid / num_threads_d1) * tile1 % layout->extents(1);
    const size_t s0 = (tid / num_threads_d0) * tile0;

    if (s0 >= layout->extents(0)) {
        return;
    }

    const size_t e2 = min(s2 + tile2, layout->extents(2));
    const size_t e1 = min(s1 + tile1, layout->extents(1));
    const size_t e0 = min(s0 + tile0, layout->extents(0));

    if (e0 == s0) {
        return;
    }

    const auto tile_layout = layout->slice({{s0, e0}, {s1, e1}, {s2, e2}});

    for (auto offset : tile_layout) {
        data[offset] = offset;
    }
}

template <typename T>
__global__ void fill_tensor_with_layout_offsets_kernel_old(T *data, Layout *layout, size_t ts0, size_t ts1, size_t ts2,
                                                           size_t te0, size_t te1, size_t te2) {
    // const size_t tile_size_data[3] = {t0, t1, t2};
    // span<const size_t> tile_size{tile_size_data};

    // size_t tile_data[3];
    // span<size_t> tile{tile_data};

    // size_t tile_extents_data[3];
    // span<size_t> tile_extents{tile_extents_data};
    // tile_extents[0] = (layout->extents(0) + tile_size[0] - 1) / tile_size[0];
    // tile_extents[1] = (layout->extents(1) + tile_size[1] - 1) / tile_size[1];
    // tile_extents[2] = (layout->extents(2) + tile_size[2] - 1) / tile_size[2];

    size_t tile_size[3] = {ts0, ts1, ts2};
    size_t tile_extents[3] = {te0, te1, te2};
    size_t tile[3];

    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    // z coordinate (innermost, varies fastest)
    tile[2] = tid % tile_extents[2];

    // y coordinate (middle)
    tile[1] = (tid / tile_extents[2]) % tile_extents[1];

    // x coordinate (outermost, varies slowest)
    tile[0] = tid / (tile_extents[1] * tile_extents[2]);

    printf("tid=%llu, n0=%llu, n1=%llu, n2=%llu\n", tid, tile[0], tile[1], tile[2]);

    if (tile[0] >= tile_extents[0] || tile[1] >= tile_extents[1] || tile[2] >= tile_extents[2]) {
        return;
    }

    const size_t s0 = tile[0] * tile_size[0];
    const size_t s1 = tile[1] * tile_size[1];
    const size_t s2 = tile[2] * tile_size[2];

    const size_t e0 = min(s0 + tile_size[0], layout->extents(0));
    const size_t e1 = min(s1 + tile_size[1], layout->extents(1));
    const size_t e2 = min(s2 + tile_size[2], layout->extents(2));

    const auto tile_layout = layout->slice({{s0, e0}, {s1, e1}, {s2, e2}});

    for (auto offset : tile_layout) {
        atomicAdd(&data[offset], 1);
        data[offset] = tid;
    }
}

template <typename T> CALLABLE_HOST void fill_tensor_with_layout_offsets_old(_Tensor<T, CUDA> &x) {
    const unsigned int size = x.size();
    // const dim3 blocks = {2, 1, 1};
    // const dim3 threads = {(size + blocks.x - 1) / blocks.x, 1, 1};

    const Layout &layout = x.layout();
    const size_t tile_size[3] = {2, 2, 2};
    size_t tile_extents[3];
    tile_extents[0] = (layout.extents(0) + tile_size[0] - 1) / tile_size[0];
    tile_extents[1] = (layout.extents(1) + tile_size[1] - 1) / tile_size[1];
    tile_extents[2] = (layout.extents(2) + tile_size[2] - 1) / tile_size[2];

    const unsigned int num_tiles = tile_extents[0] * tile_extents[1] * tile_extents[2];
    // const size_t elem_per_thread = tile_size[0] * tile_size[1] * tile_size[2];
    const dim3 threads = {32, 1, 1}; // threads per block
    // const unsigned int elems_per_block = threads.x * threads.y * threads.z * elem_per_thread;
    const dim3 blocks = {(num_tiles + threads.x - 1) / threads.x, 1, 1};

    auto x_layout = copy_to_cuda(x.layout());

    fill_tensor_with_layout_offsets_kernel<<<blocks, threads>>>(x.data(), x_layout.get(), tile_size[0], tile_size[1],
                                                                tile_size[2], tile_extents[0], tile_extents[1],
                                                                tile_extents[2]);
    cudaDeviceSynchronize();
    std::cout << "tile_extents=[" << tile_extents[0] << ", " << tile_extents[1] << ", " << tile_extents[2] << "]"
              << std::endl;
    std::cout << "tile_size=[" << tile_size[0] << ", " << tile_size[1] << ", " << tile_size[2] << "]" << std::endl;
    std::cout << "num_tiles=" << num_tiles << std::endl;
    std::cout << "size=" << size << std::endl;
    std::cout << "extents=" << x.extents() << std::endl;
    std::cout << "blocks.x=" << blocks.x << std::endl;
    std::cout << "threads.x=" << threads.x << std::endl;
    // std::cout << "elems_per_thread=" << elem_per_thread << std::endl;
    // std::cout << "elems_per_block=" << elems_per_block << std::endl;
}

template <typename T> __global__ void fill_tensor_with_layout_offsets_kernel(T *data, Layout *layout, Tile *tile) {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    const auto [tile_coords, in_bounds] = tile->unravel(tid);

    printf("tid=%llu, n0=%llu, n1=%llu, n2=%llu\n", tid, tile_coords[0], tile_coords[1], tile_coords[2]);

    if (!in_bounds) {
        return;
    }

    array<tuple<size_t, size_t>, Layout::MAX_RANK> slice_params;

    for (size_t i = 0; i < tile->rank; ++i) {
        const size_t start = min(tile_coords[i] * tile->dims[i], layout->extents(i));
        const size_t end = min(start + tile->dims[i], layout->extents(i));
        slice_params[i] = {start, end};
    }

    const auto tile_layout = layout->slice(slice_params, tile->rank);

    for (auto offset : tile_layout) {
        atomicAdd(&data[offset], 1);
        // data[offset] = tid;
    }
}

template <typename T> CALLABLE_HOST void fill_tensor_with_layout_offsets(_Tensor<T, CUDA> &x) {
    const unsigned int size = x.size();
    // const dim3 blocks = {2, 1, 1};
    // const dim3 threads = {(size + blocks.x - 1) / blocks.x, 1, 1};

    const Layout &layout = x.layout();
    size_t tile_dim[3] = {2, 2, 3};
    span<const size_t> tile_dim_span{tile_dim};
    Tile tile(layout.extents(), tile_dim_span);

    // const size_t tile_size[3] = {2, 2, 2};
    // size_t tile_extents[3];
    // tile_extents[0] = (layout.extents(0) + tile_size[0] - 1) / tile_size[0];
    // tile_extents[1] = (layout.extents(1) + tile_size[1] - 1) / tile_size[1];
    // tile_extents[2] = (layout.extents(2) + tile_size[2] - 1) / tile_size[2];

    // const unsigned int num_tiles = tile_extents[0] * tile_extents[1] * tile_extents[2];
    // const size_t elem_per_thread = tile_size[0] * tile_size[1] * tile_size[2];
    const dim3 threads = {32, 1, 1};  // threads per block
    // const unsigned int elems_per_block = threads.x * threads.y * threads.z * elem_per_thread;
    const unsigned int tile_size = tile.size();
    const dim3 blocks = {(tile_size + threads.x - 1) / threads.x, 1, 1};

    auto x_layout = copy_to_cuda(x.layout());
    auto x_tile = copy_to_cuda(tile);

    // fill_tensor_with_layout_offsets_kernel<<<blocks, threads>>>(x.data(), x_layout.get(), tile_size[0], tile_size[1],
    // tile_size[2], tile_extents[0], tile_extents[1], tile_extents[2]);
    fill_tensor_with_layout_offsets_kernel<<<blocks, threads>>>(x.data(), x_layout.get(), x_tile.get());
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

#endif