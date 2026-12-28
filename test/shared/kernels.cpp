/**
 * @brief Kernels that use lofi/shared, to check that it compiles for the GPU. Nothing calls them.
 *
 * This file has only device code.
 */
#include <lofi/shared/functions.hpp>
#include <lofi/shared/tiles/layout.hpp>
#include <lofi/shared/tiles/tiles.hpp>

using lofi::Layout;
using lofi::Tiles;

extern "C" {

__global__ void views(float *data, const Layout layout, const size_t start, const size_t stop) {
    const auto view = layout.slice({{start, stop}})
                          .and_then([](const Layout &l) { return l.transpose(0, 1); })
                          .and_then([](const Layout &l) { return l.select(0, 0); })
                          .and_then([](const Layout &l) { return l.view({l.size(), 1}); })
                          .and_then([](const Layout &l) { return l.squeeze({1}); })
                          .and_then([](const Layout &l) { return l.broadcast({2, l.size()}); });
    if (!view) {
        return;
    }
    for (const size_t index : *view) {
        data[index] += 1;
    }
    if (const auto index = view->at(1, threadIdx.x)) {
        data[*index] = 0;
    }
}

__global__ void create(Layout *out, const size_t rows, const size_t columns) {
    if (const auto layout = Layout::create({rows, columns})) {
        out[threadIdx.x] = *layout;
    }
}

/**
 * @brief Each thread adds up the elements of its own tile
 */
__global__ void tile_for_each_thread(float *sums, const float *data, const Tiles<8, 4> tiles) {
    const auto tile = tiles[blockIdx.x, threadIdx.x];
    float sum = 0;
    tile.for_each([&](const size_t row, const size_t column) { sum += data[tile[row, column]]; });
    sums[size_t{blockIdx.x} * blockDim.x + threadIdx.x] = sum;
}

/**
 * @brief A formula with several steps for each element, without storing anything between the steps
 */
__global__ void gelu_gradient(float *x_grad, const float *y_grad, const float *x, const Tiles<16, 16> x_grad_tiles,
                              const Tiles<16, 16> y_grad_tiles, const Tiles<16, 16> x_tiles) {
    const unsigned row = threadIdx.y;
    const unsigned column = threadIdx.x;
    const auto x_grad_tile = x_grad_tiles[blockIdx.y, blockIdx.x];
    const auto y_grad_tile = y_grad_tiles[blockIdx.y, blockIdx.x];
    const auto x_tile = x_tiles[blockIdx.y, blockIdx.x];
    if (x_grad_tile.contains(row, column)) {
        x_grad[x_grad_tile[row, column]] +=
            lofi::GeluGradient{}(y_grad[y_grad_tile[row, column]], x[x_tile[row, column]]);
    }
}

/**
 * @brief In a CUDA graph, choose the tiles of the next kernel, or skip it
 *
 * @param tiles_offset Where the next kernel has the tiles in its parameters
 */
__global__ void decide(const cudaGraphDeviceNode_t next, const size_t tiles_offset, const Layout layout,
                       const size_t *num_rows) {
    const auto tiles =
        layout.slice({{0, *num_rows}}).and_then([](const Layout &rows) { return Tiles<16, 16>::create(rows); });
    cudaGraphKernelNodeSetEnabled(next, tiles.has_value());
    if (tiles) {
        const dim3 blocks(static_cast<unsigned>(tiles->count(1)), static_cast<unsigned>(tiles->count(0)));
        cudaGraphKernelNodeSetParam(next, tiles_offset, *tiles);
        cudaGraphKernelNodeSetGridDim(next, blocks);
    }
}
}
