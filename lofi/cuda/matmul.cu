/**
 * @file
 * @brief The kernels for products of matrices with tensor cores. The other kernels are in kernels.cu.
 */
#include <cstddef>
#include <type_traits>
#include <utility>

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

/**
 * @brief out = func(x @ weights..., row, column) for up to 16 rows, where reading the weights takes most of the time
 *
 * Tiles would be almost empty. Here, each thread reads 16 bytes of a column of the weight straight into the registers
 * for the tensor cores, without shared memory. A block computes 8 columns, and each of its warps some of the terms.
 *
 * A warp reads 32 terms at once: each of 4 threads has 8 neighbors, which are four pairs. The tensor cores want these
 * threads to have the pairs 0 and 4, 1 and 5, 2 and 6, 3 and 7 of 16 terms. But the order of the terms doesn't matter,
 * if it is the same for both matrices. So the first two pairs of all threads are the first product, and the other two
 * the second one.
 *
 * @tparam Warps Of a block. More of them can ask for longer sums at once.
 * @param x The first row, as const bf16 *, or as RowToNormalize if the rows have to be normalized first. The size of a
 *          row is only known at the end, so the sums are then divided by it.
 * @param func Gets the sum for each weight, the row and the column
 * @param weights All with the same sizes
 */
template <unsigned Warps, typename X, typename To, typename... Weights>
__device__ void multiply_few_rows(To *out, const X &x, const lofi::FewRows &sizes, const auto &func,
                                  const Weights *...weights) {
    constexpr bool normalizes = std::is_same_v<X, lofi::RowToNormalize>;
    constexpr unsigned num_weights = sizeof...(Weights);
    constexpr unsigned num_loads = 4; // Steps, before the first one is used
    constexpr unsigned step_terms = 32;
    const auto rows = static_cast<unsigned>(sizes.rows);
    const auto columns = static_cast<unsigned>(sizes.columns);
    const auto num_terms = static_cast<unsigned>(sizes.num_terms);
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    const unsigned first_column = blockIdx.x * 8;
    const unsigned own = lane / 4; // The column, and the row in each 8 of them
    const unsigned first_term = lane % 4 * 8;
    const bool has_column = first_column + own < columns;

    struct Loaded {
        uint4 weights[num_loads][num_weights];
        std::conditional_t<normalizes, float4[2], uint4> x[num_loads][2];
        float4 norm_weight[num_loads][normalizes ? 2 : 1];
    };
    const uint4 no_numbers = make_uint4(0, 0, 0, 0);
    const float4 no_floats = make_float4(0, 0, 0, 0);
    const auto load = [&](Loaded &loaded, const unsigned first_step) {
#pragma unroll
        for (unsigned i = 0; i < num_loads; ++i) {
            const unsigned term = (first_step + i * Warps) * step_terms + first_term;
            const bool exists = term < num_terms;
            const size_t position = (first_column + own) * sizes.stride + term;
            unsigned weight = 0;
            ((loaded.weights[i][weight++] =
                  exists && has_column ? *reinterpret_cast<const uint4 *>(weights + position) : no_numbers),
             ...);
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned row = j * 8 + own;
                const bool has_row = exists && row < rows;
                if constexpr (normalizes) {
                    const auto *const from = reinterpret_cast<const float4 *>(x.data + size_t{row} * num_terms + term);
                    loaded.x[i][j][0] = has_row ? from[0] : no_floats;
                    loaded.x[i][j][1] = has_row ? from[1] : no_floats;
                } else {
                    const uint4 *const from = reinterpret_cast<const uint4 *>(x + size_t{row} * num_terms + term);
                    loaded.x[i][j] = has_row ? *from : no_numbers;
                }
            }
            if constexpr (normalizes) {
                const auto *const from = reinterpret_cast<const float4 *>(x.weight + term);
                loaded.norm_weight[i][0] = exists ? from[0] : no_floats;
                loaded.norm_weight[i][1] = exists ? from[1] : no_floats;
            }
        }
    };

    float sums[num_weights][4] = {};
    float squares[2] = {};
    // Four pairs of neighbors in x, with the weight of the norm
    const auto pairs_of = [&](const Loaded &loaded, const unsigned i, const unsigned half) {
        if constexpr (normalizes) {
            alignas(16) bf16 rounded[8];
#pragma unroll
            for (unsigned k = 0; k < 2; ++k) {
                const float4 four = loaded.x[i][half][k];
                const float4 weight = loaded.norm_weight[i][k];
                squares[half] += four.x * four.x + four.y * four.y + four.z * four.z + four.w * four.w;
                rounded[k * 4] = four.x * weight.x;
                rounded[k * 4 + 1] = four.y * weight.y;
                rounded[k * 4 + 2] = four.z * weight.z;
                rounded[k * 4 + 3] = four.w * weight.w;
            }
            return *reinterpret_cast<const uint4 *>(rounded);
        } else {
            return loaded.x[i][half];
        }
    };
    for (unsigned step = warp; step * step_terms < num_terms; step += num_loads * Warps) {
        Loaded loaded;
        load(loaded, step);
#pragma unroll
        for (unsigned i = 0; i < num_loads; ++i) {
            const uint4 upper = pairs_of(loaded, i, 0);
            const uint4 lower = pairs_of(loaded, i, 1);
            const unsigned first[4] = {upper.x, lower.x, upper.y, lower.y};
            const unsigned second[4] = {upper.z, lower.z, upper.w, lower.w};
#pragma unroll
            for (unsigned weight = 0; weight < num_weights; ++weight) {
                const uint4 pairs = loaded.weights[i][weight];
                TensorCore::add_product(sums[weight], first, pairs.x, pairs.y);
                TensorCore::add_product(sums[weight], second, pairs.z, pairs.w);
            }
        }
    }

    // Add up what the warps have
    __shared__ float all_sums[Warps][num_weights][4][32];
    __shared__ float all_squares[normalizes ? Warps : 1][16];
#pragma unroll
    for (unsigned weight = 0; weight < num_weights; ++weight) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            all_sums[warp][weight][i][lane] = sums[weight][i];
        }
    }
    if constexpr (normalizes) {
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            float sum = squares[i];
            sum += __shfl_xor_sync(~0u, sum, 1);
            sum += __shfl_xor_sync(~0u, sum, 2);
            if (lane % 4 == 0) {
                all_squares[warp][i * 8 + own] = sum;
            }
        }
    }
    __syncthreads();
    const unsigned i = warp; // The first four warps have a result in each thread, in the order of the sums
    const unsigned row = i / 2 * 8 + own;
    const unsigned column = first_column + lane % 4 * 2 + i % 2;
    if (i >= 4 || row >= rows || column >= columns) {
        return;
    }
    const auto total = [&](const unsigned weight) {
        float sum = 0;
#pragma unroll
        for (unsigned other = 0; other < Warps; ++other) {
            sum += all_sums[other][weight][i][lane];
        }
        return sum;
    };
    float scale = 1;
    if constexpr (normalizes) {
        float sum = 0;
#pragma unroll
        for (unsigned other = 0; other < Warps; ++other) {
            sum += all_squares[other][row];
        }
        scale = 1 / sqrtf(sum / static_cast<float>(num_terms) + x.eps);
    }
    out[size_t{row} * columns + column] = [&]<size_t... I>(std::index_sequence<I...>) {
        return static_cast<To>(func(total(I) * scale..., row, column));
    }(std::index_sequence_for<Weights...>{});
}

/**
 * @brief The same for a block with 256 or 512 threads
 */
__device__ void multiply_few_rows(const auto &...args) {
    if (blockDim.x == 256) {
        multiply_few_rows<8>(args...);
    } else {
        multiply_few_rows<16>(args...);
    }
}

#define FEW_ROWS_KERNELS(PREFIX, X)                                                                                    \
    __global__ void PREFIX##multiply_few_rows_float(float *out, X x, lofi::FewRows sizes, const bf16 *weight,          \
                                                    const bf16 *, const float *before) {                               \
        const auto add = [&](const float sum, const unsigned row, const unsigned column) {                             \
            return before ? sum + before[row * sizes.columns + column] : sum;                                          \
        };                                                                                                             \
        multiply_few_rows(out, x, sizes, add, weight);                                                                 \
    }                                                                                                                  \
    __global__ void PREFIX##gated_multiply_few_rows_to_bf16_float(bf16 *out, X x, lofi::FewRows sizes,                 \
                                                                  const bf16 *gate, const bf16 *weight) {              \
        const auto combine = [](const float gate, const float sum, unsigned, unsigned) {                               \
            return lofi::SiluMultiply{}(gate, sum);                                                                    \
        };                                                                                                             \
        multiply_few_rows(out, x, sizes, combine, gate, weight);                                                       \
    }

extern "C" {
FEW_ROWS_KERNELS(, const bf16 *)
FEW_ROWS_KERNELS(normalize_and_, lofi::RowToNormalize)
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
