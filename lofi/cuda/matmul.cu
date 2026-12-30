/**
 * @file
 * @brief The kernels for products of matrices with tensor cores. The other kernels are in kernels.cu.
 */
#include <cstddef>

#include <lofi/cuda/tile_math.hpp>
#include <lofi/shared/functions.hpp>
#include <lofi/shared/tensor_view.hpp>

using lofi::MatrixView;

/**
 * @brief How a matmul with tensor cores works, see matmul()
 */
struct MatmulConfig {
    MatmulTiles tiles;
    bool aligned;              //< See MatrixView::has_aligned_rows()
    bool transposed_a = false; //< Whether the transposed matrix is in memory
    bool transposed_b = false;
};

/**
 * @brief out = a @ b, computed by the tensor cores with 16-bit floats, and added up with 32 bits
 *
 * Tensor cores multiply matrices with 16 x 16 elements. The threads of a warp do this together. The work is divided
 * into tiles, and each smaller tile is in faster memory. With SMALL_MATMUL_TILES:
 *
 * - The tile of a block has 64 x 64 results. Its inputs are copied to shared memory, some columns of a and rows of b
 *   at once, see InputTiles.
 * - The tile of a warp has 32 x 32 results, which it adds up in registers, see Sums.
 * - The tensor cores compute 16 x 16 results at once.
 *
 * If a or b is transposed in memory, it is copied to shared memory like that. The instruction that loads it from there
 * can transpose it.
 *
 * @param a With the layout in memory: a.T if Config.transposed_a. The same for b.
 * @param group_rows See position_in_squares()
 */
template <MatmulConfig Config, typename T, typename In>
__device__ void matmul(const MatrixView<T> &out, const MatrixView<const In> &a, const MatrixView<const In> &b,
                       const unsigned group_rows) {
    constexpr MatmulTiles Sizes = Config.tiles;
    using ATiles = InputTiles<In, Sizes.rows, !Config.transposed_a, Sizes.threads, Config.aligned>;
    using BTiles = InputTiles<In, Sizes.columns, Config.transposed_b, Sizes.threads, Config.aligned>;
    const Tiles<Sizes.rows, Sizes.columns> out_tiles(out.matrix);

    // Which tile of which matrix this block computes
    const unsigned rows = out_tiles.count(0);
    const unsigned columns = out_tiles.count(1);
    unsigned matrix = blockIdx.x / (rows * columns);
    const auto [row, column] = position_in_squares(blockIdx.x % (rows * columns), rows, columns, group_rows);
    const auto next = [&matrix](const size_t extent) {
        const unsigned position = matrix % static_cast<unsigned>(extent);
        matrix /= static_cast<unsigned>(extent);
        return position;
    };
    const unsigned k = next(out.batch.extents(2));
    const unsigned j = next(out.batch.extents(1));
    const unsigned i = matrix;

    struct Memory {
        typename ATiles::Buffer a;
        typename BTiles::Buffer b;
        typename Sums<Sizes>::Memory sums;
    };
    __shared__ Memory memory;
    ATiles a_tiles(memory.a, a.first(i, j, k), a.matrix, row);
    BTiles b_tiles(memory.b, b.first(i, j, k), b.matrix, column);
    Sums<Sizes> sums;
    for_each_tile([&] { sums.add_products(a_tiles, b_tiles); }, a_tiles, b_tiles);
    sums.store(memory.sums, out.first(i, j, k), out_tiles[row, column]);
}

/**
 * @brief out = silu(x @ gate) * (x @ y), like two matmul() that share the tiles of x, and then SiluMultiply
 *
 * The two sums that belong together are in the same thread, and the products are never in GPU memory.
 *
 * @param x With aligned rows
 * @param gate, y Transposed in memory, also with aligned rows
 */
template <MatmulTiles Sizes, typename To>
__device__ void gated_matmul(const MatrixView<To> &out, const MatrixView<const bf16> &x,
                             const MatrixView<const bf16> &gate, const MatrixView<const bf16> &y,
                             const unsigned group_rows) {
    using XTiles = InputTiles<bf16, Sizes.rows, true, Sizes.threads, true>;
    using WeightTiles = InputTiles<bf16, Sizes.columns, true, Sizes.threads, true>;
    const Tiles<Sizes.rows, Sizes.columns> out_tiles(out.matrix);
    const auto [row, column] = position_in_squares(blockIdx.x, out_tiles.count(0), out_tiles.count(1), group_rows);

    struct Memory {
        typename XTiles::Buffer x;
        typename WeightTiles::Buffer gate;
        typename WeightTiles::Buffer y;
        typename Sums<Sizes, 2>::Memory sums;
    };
    __shared__ Memory memory;
    XTiles x_tiles(memory.x, x.first(0, 0, 0), x.matrix, row);
    WeightTiles gate_tiles(memory.gate, gate.first(0, 0, 0), gate.matrix, column);
    WeightTiles y_tiles(memory.y, y.first(0, 0, 0), y.matrix, column);
    Sums<Sizes, 2> sums;
    for_each_tile([&] { sums.add_products(x_tiles, gate_tiles, y_tiles); }, x_tiles, gate_tiles, y_tiles);
    sums.store(memory.sums, out.first(0, 0, 0), out_tiles[row, column],
               [](const float gate, const float y, unsigned, unsigned) { return lofi::SiluMultiply{}(gate, y); });
}

/**
 * @brief out = func(x @ weight + bias), where neither the product nor the sum are ever in GPU memory
 *
 * @param x, weight With aligned rows
 * @param bias One number for each column of the result, without gaps
 */
template <MatmulTiles Sizes, typename To>
__device__ void matmul_add(const MatrixView<To> &out, const MatrixView<const bf16> &x,
                           const MatrixView<const bf16> &weight, const float *bias, const unsigned group_rows,
                           const auto &func) {
    using XTiles = InputTiles<bf16, Sizes.rows, true, Sizes.threads, true>;
    using WeightTiles = InputTiles<bf16, Sizes.columns, false, Sizes.threads, true>;
    const Tiles<Sizes.rows, Sizes.columns> out_tiles(out.matrix);
    const auto [row, column] = position_in_squares(blockIdx.x, out_tiles.count(0), out_tiles.count(1), group_rows);

    struct Memory {
        typename XTiles::Buffer x;
        typename WeightTiles::Buffer weight;
        typename Sums<Sizes>::Memory sums;
        float bias[Sizes.columns];
    };
    __shared__ Memory memory;
    // It is on its way during the product. Each thread has at most one number, because registers are scarce.
    static_assert(Sizes.columns <= Sizes.threads);
    const size_t bias_column = size_t{column} * Sizes.columns + threadIdx.x;
    const bool has_bias = threadIdx.x < Sizes.columns && bias_column < out.matrix.extents(1);
    const float own_bias = has_bias ? bias[bias_column] : 0;

    XTiles x_tiles(memory.x, x.first(0, 0, 0), x.matrix, row);
    WeightTiles weight_tiles(memory.weight, weight.first(0, 0, 0), weight.matrix, column);
    Sums<Sizes> sums;
    for_each_tile([&] { sums.add_products(x_tiles, weight_tiles); }, x_tiles, weight_tiles);
    if (has_bias) {
        memory.bias[threadIdx.x] = own_bias;
    }
    __syncthreads();
    sums.store(memory.sums, out.first(0, 0, 0), out_tiles[row, column],
               [&](const float sum, unsigned, const unsigned column) { return func(sum + memory.bias[column]); });
}

// Products with tensor cores, for inputs with the element type IN. The others are the numbers of a MatmulConfig.
#define MATMUL_KERNEL(NAME, T, IN, ...)                                                                                \
    __global__ void NAME##_##T(MatrixView<T> out, MatrixView<const IN> a, MatrixView<const IN> b,                      \
                               unsigned group_rows) {                                                                  \
        matmul<MatmulConfig{__VA_ARGS__}>(out, a, b, group_rows);                                                      \
    }

#define MATMUL_KERNELS(T)                                                                                              \
    MATMUL_KERNEL(matmul_bf16, T, T, lofi::SMALL_MATMUL_TILES, false)                                                  \
    MATMUL_KERNEL(aligned_matmul_bf16, T, T, lofi::SMALL_MATMUL_TILES, true)                                           \
    MATMUL_KERNEL(large_matmul_bf16, T, T, lofi::LARGE_MATMUL_TILES, true)                                             \
    MATMUL_KERNEL(matmul_of_bf16, T, bf16, lofi::SMALL_MATMUL_TILES, false)                                            \
    MATMUL_KERNEL(aligned_matmul_of_bf16, T, bf16, lofi::SMALL_MATMUL_TILES, true)                                     \
    MATMUL_KERNEL(large_matmul_of_bf16, T, bf16, lofi::LARGE_MATMUL_TILES, true)                                       \
    MATMUL_KERNEL(aligned_matmul_of_transposed_a, T, bf16, lofi::SMALL_MATMUL_TILES, true, true, false)                \
    MATMUL_KERNEL(large_matmul_of_transposed_a, T, bf16, lofi::LARGE_MATMUL_TILES, true, true, false)                  \
    MATMUL_KERNEL(aligned_matmul_of_transposed_b, T, bf16, lofi::SMALL_MATMUL_TILES, true, false, true)                \
    MATMUL_KERNEL(large_matmul_of_transposed_b, T, bf16, lofi::LARGE_MATMUL_TILES, true, false, true)

extern "C" {
MATMUL_KERNELS(float)
MATMUL_KERNELS(double)
// Only with BF16 results, because nothing else needs this so far
__global__ void gated_matmul_to_bf16_float(MatrixView<bf16> out, MatrixView<const bf16> x, MatrixView<const bf16> gate,
                                           MatrixView<const bf16> y, unsigned group_rows) {
    gated_matmul<lofi::SMALL_GATED_TILES>(out, x, gate, y, group_rows);
}
__global__ void large_gated_matmul_to_bf16_float(MatrixView<bf16> out, MatrixView<const bf16> x,
                                                 MatrixView<const bf16> gate, MatrixView<const bf16> y,
                                                 unsigned group_rows) {
    gated_matmul<lofi::LARGE_GATED_TILES>(out, x, gate, y, group_rows);
}
__global__ void matmul_add_gelu_to_bf16_float(MatrixView<bf16> out, MatrixView<const bf16> x,
                                              MatrixView<const bf16> weight, const float *bias, unsigned group_rows) {
    matmul_add<lofi::SMALL_MATMUL_TILES>(out, x, weight, bias, group_rows, lofi::Gelu{});
}
__global__ void large_matmul_add_gelu_to_bf16_float(MatrixView<bf16> out, MatrixView<const bf16> x,
                                                    MatrixView<const bf16> weight, const float *bias,
                                                    unsigned group_rows) {
    matmul_add<lofi::LARGE_MATMUL_TILES>(out, x, weight, bias, group_rows, lofi::Gelu{});
}
}
