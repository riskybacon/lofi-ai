/**
 * @brief The same kernels with tiles and by hand. compare_overhead.py compares how many instructions they need.
 *
 * This file has only device code.
 */
#include <lofi/shared/tiles/tiles.hpp>

using lofi::Tiles;

constexpr unsigned SIZE = 16;

/**
 * @brief What a kernel by hand needs to know about an array
 */
struct Array {
    size_t rows;
    size_t columns;
    ssize_t offset;
    ssize_t row_stride;
    ssize_t column_stride;
};

extern "C" {

// out = x + y, with a tile for each block

__global__ void add_with_tiles(float *out_data, const float *x_data, const float *y_data, const Tiles<SIZE, SIZE> out,
                               const Tiles<SIZE, SIZE> x, const Tiles<SIZE, SIZE> y) {
    const unsigned row = threadIdx.y;
    const unsigned column = threadIdx.x;
    const auto out_tile = out[blockIdx.y, blockIdx.x];
    const auto x_tile = x[blockIdx.y, blockIdx.x];
    const auto y_tile = y[blockIdx.y, blockIdx.x];
    if (out_tile.contains(row, column)) {
        out_data[out_tile[row, column]] = x_data[x_tile[row, column]] + y_data[y_tile[row, column]];
    }
}

__global__ void add_by_hand(float *out_data, const float *x_data, const float *y_data, const Array out, const Array x,
                            const Array y) {
    const size_t row = size_t{blockIdx.y} * SIZE + threadIdx.y;
    const size_t column = size_t{blockIdx.x} * SIZE + threadIdx.x;
    if (row < out.rows && column < out.columns) {
        out_data[out.offset + row * out.row_stride + column * out.column_stride] =
            x_data[x.offset + row * x.row_stride + column * x.column_stride] +
            y_data[y.offset + row * y.row_stride + column * y.column_stride];
    }
}

// c = a @ b. Each block computes a tile of c. It copies the tiles of a and b that it needs to its shared memory.

__global__ void matmul_with_tiles(float *c_data, const float *a_data, const float *b_data, const Tiles<SIZE, SIZE> c,
                                  const Tiles<SIZE, SIZE> a, const Tiles<SIZE, SIZE> b) {
    __shared__ float a_shared[SIZE][SIZE];
    __shared__ float b_shared[SIZE][SIZE];
    const unsigned row = threadIdx.y;
    const unsigned column = threadIdx.x;

    float sum = 0;
    for (size_t inner = 0; inner < a.count(1); ++inner) {
        const auto a_tile = a[blockIdx.y, inner];
        const auto b_tile = b[inner, blockIdx.x];
        a_shared[row][column] = a_tile.contains(row, column) ? a_data[a_tile[row, column]] : 0;
        b_shared[row][column] = b_tile.contains(row, column) ? b_data[b_tile[row, column]] : 0;
        __syncthreads();
        for (unsigned k = 0; k < SIZE; ++k) {
            sum += a_shared[row][k] * b_shared[k][column];
        }
        __syncthreads();
    }

    const auto c_tile = c[blockIdx.y, blockIdx.x];
    if (c_tile.contains(row, column)) {
        c_data[c_tile[row, column]] = sum;
    }
}

__global__ void matmul_by_hand(float *c_data, const float *a_data, const float *b_data, const Array c, const Array a,
                               const Array b) {
    __shared__ float a_shared[SIZE][SIZE];
    __shared__ float b_shared[SIZE][SIZE];
    const size_t row = size_t{blockIdx.y} * SIZE + threadIdx.y;
    const size_t column = size_t{blockIdx.x} * SIZE + threadIdx.x;

    float sum = 0;
    for (size_t inner = 0; inner < a.columns; inner += SIZE) {
        const size_t a_column = inner + threadIdx.x;
        const size_t b_row = inner + threadIdx.y;
        a_shared[threadIdx.y][threadIdx.x] = row < a.rows && a_column < a.columns
                                                 ? a_data[a.offset + row * a.row_stride + a_column * a.column_stride]
                                                 : 0;
        b_shared[threadIdx.y][threadIdx.x] = b_row < b.rows && column < b.columns
                                                 ? b_data[b.offset + b_row * b.row_stride + column * b.column_stride]
                                                 : 0;
        __syncthreads();
        for (unsigned k = 0; k < SIZE; ++k) {
            sum += a_shared[threadIdx.y][k] * b_shared[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < c.rows && column < c.columns) {
        c_data[c.offset + row * c.row_stride + column * c.column_stride] = sum;
    }
}

// Each block goes through a row of tiles, and each thread adds up its element of all of them

__global__ void sum_along_with_tiles(float *sums, const float *data, const Tiles<SIZE, SIZE> tiles) {
    float sum = 0;
    for (const auto tile : tiles.along<1>(blockIdx.x)) {
        if (tile.contains(threadIdx.y, threadIdx.x)) {
            sum += data[tile[threadIdx.y, threadIdx.x]];
        }
    }
    sums[(blockIdx.x * SIZE + threadIdx.y) * SIZE + threadIdx.x] = sum;
}

__global__ void sum_along_by_hand(float *sums, const float *data, const Array x) {
    const size_t row = size_t{blockIdx.x} * SIZE + threadIdx.y;
    float sum = 0;
    data += x.offset + row * x.row_stride + threadIdx.x * x.column_stride;
    for (size_t left = x.columns; left > 0; left -= left < SIZE ? left : SIZE) {
        if (row < x.rows && threadIdx.x < left) {
            sum += *data;
        }
        data += SIZE * x.column_stride;
    }
    sums[(blockIdx.x * SIZE + threadIdx.y) * SIZE + threadIdx.x] = sum;
}
}
