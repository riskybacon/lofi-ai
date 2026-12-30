/**
 * @file
 * @brief Kernels for products of matrices that only run on an H100, with warpgroup_math.hpp. They do the same as those
 *        with similar names in matmul.cu.
 */
#include <cstddef>

#include <lofi/cuda/warpgroup_math.hpp>
#include <lofi/shared/functions.hpp>
#include <lofi/shared/tensor_view.hpp>

using lofi::HopperTiles;
using lofi::MatrixView;
using lofi::TensorMap;

// Its size comes from the CPU, see HopperTiles::shared_bytes()
alignas(1024) extern __shared__ char shared_memory[];

/**
 * @brief out = func(x @ weight + bias), where neither the product nor the sum are ever in GPU memory
 *
 * @param x, weight For boxes with 128 bytes in each row. For x, they have as many rows as a tile, and for weight 64.
 * @param num_terms The number of columns of x
 * @param bias One number for each column of the result, without gaps
 */
template <HopperTiles Config, typename To>
__device__ void matmul_add(const MatrixView<To> &out, const TensorMap &x, const TensorMap &weight,
                           const size_t num_terms, const float *bias, const unsigned group_rows, const auto &func) {
    constexpr MatmulTiles Sizes = Config.tiles;
    using XTiles = hopper::InputTiles<Sizes.rows, true, Config.stages>;
    using WeightTiles = hopper::InputTiles<Sizes.columns, false, Config.stages>;
    const Tiles<Sizes.rows, Sizes.columns> out_tiles(out.matrix);
    const auto [row, column] = position_in_squares(blockIdx.x, out_tiles.count(0), out_tiles.count(1), group_rows);

    struct Memory {
        typename XTiles::Buffer x;
        typename WeightTiles::Buffer weight;
        typename hopper::Sums<Sizes>::Memory sums;
        hopper::LoadBarrier barriers[Config.stages];
        float bias[Sizes.columns];
    };
    static_assert(sizeof(Memory) <= Config.shared_bytes());
    Memory &memory = *reinterpret_cast<Memory *>(shared_memory);
    // It is on its way during the product. Each thread has at most one number, because registers are scarce.
    static_assert(Sizes.columns <= Sizes.threads);
    const size_t bias_column = size_t{column} * Sizes.columns + threadIdx.x;
    const bool has_bias = threadIdx.x < Sizes.columns && bias_column < out.matrix.extents(1);
    const float own_bias = has_bias ? bias[bias_column] : 0;

    XTiles x_tiles(memory.x, x, num_terms, row);
    WeightTiles weight_tiles(memory.weight, weight, num_terms, column);
    hopper::Sums<Sizes> sums;
    hopper::for_each_tile(memory.barriers, [&] { sums.add_products(x_tiles, weight_tiles); }, x_tiles, weight_tiles);
    if (has_bias) {
        memory.bias[threadIdx.x] = own_bias;
    }
    __syncthreads();
    sums.store(memory.sums, out.first(0, 0, 0), out_tiles[row, column],
               [&](const float sum, unsigned, const unsigned column) { return func(sum + memory.bias[column]); });
}

/**
 * @brief out = silu(x @ gate) * (x @ y)
 *
 * @param x, gate, y For boxes with 128 bytes in each row, and as many rows as a tile. The weights are transposed in
 * memory.
 * @param num_terms The number of columns of x
 */
template <HopperTiles Config, typename To>
__device__ void gated_matmul(const MatrixView<To> &out, const TensorMap &x, const TensorMap &gate, const TensorMap &y,
                             const size_t num_terms, const unsigned group_rows) {
    constexpr MatmulTiles Sizes = Config.tiles;
    using XTiles = hopper::InputTiles<Sizes.rows, true, Config.stages>;
    using WeightTiles = hopper::InputTiles<Sizes.columns, true, Config.stages>;
    const Tiles<Sizes.rows, Sizes.columns> out_tiles(out.matrix);
    const auto [row, column] = position_in_squares(blockIdx.x, out_tiles.count(0), out_tiles.count(1), group_rows);

    struct Memory {
        typename XTiles::Buffer x;
        typename WeightTiles::Buffer gate;
        typename WeightTiles::Buffer y;
        typename hopper::Sums<Sizes, 2>::Memory sums;
        hopper::LoadBarrier barriers[Config.stages];
    };
    static_assert(Config.num_weights == 2 && sizeof(Memory) <= Config.shared_bytes());
    Memory &memory = *reinterpret_cast<Memory *>(shared_memory);
    XTiles x_tiles(memory.x, x, num_terms, row);
    WeightTiles gate_tiles(memory.gate, gate, num_terms, column);
    WeightTiles y_tiles(memory.y, y, num_terms, column);
    hopper::Sums<Sizes, 2> sums;
    hopper::for_each_tile(
        memory.barriers, [&] { sums.add_products(x_tiles, gate_tiles, y_tiles); }, x_tiles, gate_tiles, y_tiles);
    __syncthreads();
    sums.store(memory.sums, out.first(0, 0, 0), out_tiles[row, column],
               [](const float gate, const float y, unsigned, unsigned) { return lofi::SiluMultiply{}(gate, y); });
}

// The compiler only uses as many registers as a core has for one block, because it knows the number of threads
#define MATMUL_ADD_GELU_KERNEL(I)                                                                                      \
    __global__ __launch_bounds__(lofi::HOPPER_TILES[I].tiles.threads, 1) void matmul_add_gelu_to_bf16_##I(             \
        MatrixView<bf16> out, const __grid_constant__ TensorMap x, const __grid_constant__ TensorMap weight,           \
        size_t num_terms, const float *bias, unsigned group_rows) {                                                    \
        matmul_add<lofi::HOPPER_TILES[I]>(out, x, weight, num_terms, bias, group_rows, lofi::Gelu{});                  \
    }

#define GATED_MATMUL_KERNEL(I)                                                                                         \
    __global__ __launch_bounds__(lofi::HOPPER_GATED_TILES[I].tiles.threads, 1) void gated_matmul_to_bf16_##I(          \
        MatrixView<bf16> out, const __grid_constant__ TensorMap x, const __grid_constant__ TensorMap gate,             \
        const __grid_constant__ TensorMap y, size_t num_terms, unsigned group_rows) {                                  \
        gated_matmul<lofi::HOPPER_GATED_TILES[I]>(out, x, gate, y, num_terms, group_rows);                             \
    }

extern "C" {
MATMUL_ADD_GELU_KERNEL(0)
MATMUL_ADD_GELU_KERNEL(1)
MATMUL_ADD_GELU_KERNEL(2)
GATED_MATMUL_KERNEL(0)
GATED_MATMUL_KERNEL(1)
GATED_MATMUL_KERNEL(2)
}
