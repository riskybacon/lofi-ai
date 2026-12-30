/**
 * @brief What a kernel gets instead of a Tensor
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <lofi/shared/tiles/tiles.hpp>

namespace lofi {

/**
 * @brief Elements in memory, and where each of them is
 *
 *     out[row, column] = x[row, column];
 *
 * It doesn't own the memory and has no gradient, so it can be an argument of a kernel. Every view has
 * MAX_RANK dimensions, so that a kernel works for tensors with any number of them.
 */
template <typename T>
struct TensorView {
    T *data;
    View<MAX_RANK> view;

    /**
     * @brief The element at a position. Doesn't check it.
     */
    constexpr T &operator[](const auto... position) const { return data[view[position...]]; }

    constexpr size_t extents(const size_t axis) const { return view.extents(axis); }
};

/**
 * @brief The rows of a tensor along an axis
 */
template <typename T>
struct TensorRows {
    TensorView<T> first; //< The first element of each row
    ssize_t stride;      //< From one element of a row to the next
};

/**
 * @brief Matrices with the same extents, in the last two dimensions of a tensor
 */
template <typename T>
struct MatrixView {
    T *data;
    View<MAX_RANK - 2> batch; //< The first element of each matrix
    View<2> matrix;           //< The elements of the first one, relative to its first element

    /**
     * @brief The first element of a matrix
     */
    constexpr T *first(const auto... position) const { return data + static_cast<ssize_t>(batch[position...]); }

    /**
     * @brief Whether kernels can read 16 bytes of a row with one instruction, starting at each multiple of 16 bytes
     */
    bool has_aligned_rows() const {
        const auto is_aligned = [](const ssize_t distance) {
            return distance * static_cast<ssize_t>(sizeof(T)) % 16 == 0;
        };
        bool out = matrix.strides(1) == 1 && is_aligned(matrix.strides(0)) &&
                   reinterpret_cast<uintptr_t>(first(0, 0, 0)) % 16 == 0;
        for (size_t axis = 0; axis < batch.rank; ++axis) {
            out = out && is_aligned(batch.strides(axis));
        }
        return out;
    }
};

/**
 * @brief The number of threads in each block of a kernel
 */
inline constexpr unsigned THREADS_PER_BLOCK = 256;

/**
 * @brief How a matmul with tensor cores is divided
 *
 * The kernels are compiled for these shapes, and matmul_bf16() chooses one of them. No formula tells which shapes are
 * fast on a GPU, so benchmark/matmul_tiles.cpp compares them.
 */
struct MatmulTiles {
    size_t rows; //< The part of the result that each block of threads computes
    size_t columns;
    unsigned threads; //< In each block
    size_t warp_rows; //< The part of it that each warp computes
    size_t warp_columns;
};

inline constexpr MatmulTiles SMALL_MATMUL_TILES{64, 64, 128, 32, 32};

/**
 * @brief For large results, because each element is read only half as often
 *
 * There are few threads, but each has so many sums in its registers that two blocks fill all registers of a core.
 * With few blocks, a part of the GPU is idle, and the small ones are faster.
 */
inline constexpr MatmulTiles LARGE_MATMUL_TILES{128, 128, 128, 64, 64};

/**
 * @brief The same for gated_matmul(), whose blocks compute two products. They have as many sums as the ones above.
 */
inline constexpr MatmulTiles SMALL_GATED_TILES{64, 32, 128, 32, 16};
inline constexpr MatmulTiles LARGE_GATED_TILES{128, 64, 128, 64, 32};

/**
 * @brief The same for the kernels in matmul_hopper.cu, where four warps multiply together
 *
 * In tiles, warp_rows and warp_columns are the part that these four compute.
 */
struct HopperTiles {
    MatmulTiles tiles;
    unsigned stages;   //< The number of input tiles in shared memory at once
    double round_time; //< How long blocks that fill the GPU take, compared with the first shape. Measured on an H100.
    size_t num_weights = 1; //< How many products with the same input a block computes

    /**
     * @brief What a block needs: the tiles of all inputs, a barrier for each stage, a bias, and 1 KB for each warp to
     *        write its results. This is too much to be reserved by the kernel itself, so the CPU asks for it.
     */
    constexpr size_t shared_bytes() const {
        const size_t bytes = (tiles.rows + num_weights * tiles.columns) * 128 * stages + tiles.threads / 32 * 1024 +
                             tiles.columns * sizeof(float) + stages * sizeof(uint64_t);
        return (bytes + 1023) / 1024 * 1024;
    }
};

/**
 * @brief The small ones are faster if there are few results, and the large ones read each input less often. With 35
 *        sizes on an H100, choosing the best of these three took 1.002 times as long as the best of 11 shapes.
 */
inline constexpr HopperTiles HOPPER_TILES[] = {
    {{64, 64, 128, 64, 64}, 4, 1}, {{64, 128, 128, 64, 128}, 4, 1.1}, {{256, 128, 512, 64, 128}, 4, 2}};

/**
 * @brief The same for gated_matmul(). For 72 sizes, the best of these three took 1.003 times as long as the best of
 * eight.
 */
inline constexpr HopperTiles HOPPER_GATED_TILES[] = {
    {{64, 32, 128, 64, 32}, 4, 1, 2}, {{64, 64, 128, 64, 64}, 4, 1.1, 2}, {{128, 128, 256, 64, 128}, 4, 2, 2}};

/**
 * @brief Describes a matrix in GPU memory for the hardware of an H100 that loads tiles, see hopper::start_load()
 *
 * Only the CPU can create it, and only the hardware can read it. CUDA calls it CUtensorMap.
 */
struct alignas(128) TensorMap {
    uint64_t opaque[16];
};

/**
 * @brief A matrix whose rows are all multiplied with the same vector, which gives one result for each row
 */
template <typename T, typename In>
struct MatrixTimesVector {
    T *out;           //< One element for each row
    const In *matrix; //< The elements of a row are next to each other, and it starts at a multiple of 16 bytes
    size_t rows;
    size_t stride;             //< From one row to the next, a multiple of 16 bytes
    const T *addend = nullptr; //< Is added to the results, if there is one
};

/**
 * @brief A row that a kernel normalizes before it multiplies it, see RmsNormalize
 */
struct RowToNormalize {
    static constexpr size_t max_size = 4096; //< Each block of threads keeps it in shared memory

    const float *data; //< This and the weight start at multiples of 16 bytes
    const float *weight;
    float eps;
};

inline constexpr size_t MAX_FEW_ROWS = 16; //< One instruction of the tensor cores computes as many

/**
 * @brief The sizes of a product with few rows. The first matrix and the result have no gaps, and the weight is
 *        transposed in memory.
 */
struct FewRows {
    size_t rows;
    size_t columns;
    size_t num_terms; //< In each sum. A multiple of 8.
    size_t stride;    //< Of the weight, from one column to the next
};

/**
 * @brief How attention for the next token of a text is divided, see attention_parts() in kernels.cu
 *
 * These are compiled into the kernels, because loops with a fixed size are faster. They fit all sizes of Qwen3.
 */
inline constexpr size_t ATTENTION_QUERIES = 2;           //< That a block computes for the same keys
inline constexpr size_t ATTENTION_GROUP = 16;            //< How many neighboring tokens of a prompt a block can compute
inline constexpr unsigned ATTENTION_GROUP_THREADS = 128; //< In such a block
inline constexpr size_t ATTENTION_SHARED_BYTES = 100'000; //< That it needs for heads with 256 elements

/**
 * @brief The queries, keys and values of new tokens, and the cache with those of the tokens before
 *
 * Every pointer to numbers in T or In is the start of rows with 128 or 256 elements, one for each head, that start at
 * multiples of 16 bytes. There is one for each head, first all of the first token. Only between the heads of two new
 * tokens, there can be other numbers, because one product can compute the queries, keys and values.
 */
template <typename T, typename In>
struct NewTokens {
    const T *queries;
    const T *keys;
    const T *values;
    const T *query_weight; //< For the norm
    const T *key_weight;
    T eps;
    const T *cos; //< Of the rotation, for half of a row, and then the next token
    const T *sin;
    const size_t *position; //< Of each token in its text
    const size_t *place;    //< Of its text in the cache
    const size_t *groups;   //< The first token of each group of neighbors in a text, and the end of the last group
    In *cached_keys;        //< A row for each position, then the next head, and then the next place
    In *cached_values;
    size_t num_places;
    size_t context_size; //< The number of positions
    size_t heads;        //< Of one token
    size_t key_value_heads;
    size_t query_distance;     //< From the first query of a token to the one of the next token, in elements
    size_t key_value_distance; //< The same for the keys, and for the values
};

/**
 * @brief The heads of linear attention, and how many tokens it mixes, see linear_attention() in kernels.cu
 *
 * These fit all sizes of Qwen3.5 and later.
 */
inline constexpr size_t LINEAR_HEAD_SIZE = 128;
inline constexpr size_t LINEAR_PART_COLUMNS = 64;      //< Of a matrix, for each block with parts of texts
inline constexpr size_t LINEAR_SHARED_BYTES = 100'000; //< At most, for each of these blocks
inline constexpr size_t MIXED_TOKENS = 4;

/**
 * @brief The inputs of linear attention for new tokens, and what it knows about the texts so far
 */
template <typename T>
struct NewLinearTokens {
    const T *queries_keys_values; //< The rows of all heads of a token, first the queries
    const T *decay;               //< One number for each head with values
    const T *step;                //< The same
    size_t distance;              //< From one token to the next, for all of them
    const T *mix;                 //< MIXED_TOKENS numbers for each channel
    const T *rate;
    const T *rate_bias;
    const size_t *position;     //< Of each token in its text
    const size_t *place;        //< Of its text in the memory
    const size_t *parts;        //< The first token of each part of a text, and the end of the last one
    const size_t *groups;       //< The same for groups of up to ATTENTION_GROUP tokens, which are pieces of the parts
    const size_t *first_groups; //< Of each part
    T *matrices;                //< A matrix for each head with values, and then the next place. Starts at 16 bytes.
    T *recent;                  //< MIXED_TOKENS rows for each place, see LinearMemory
    size_t num_places;
    size_t key_heads;
    size_t value_heads;
};

/**
 * @brief Numbers for a group of tokens and a head with values, see prepare_linear_attention()
 */
template <typename In>
struct LinearFactors {
    static constexpr size_t size = ATTENTION_GROUP;

    alignas(32) In changes[size * size]; //< What each token changes, from what all tokens read
    In results[size * size];             //< What each token gets from these changes
    float read_key[size];
    float read_query[size];
    float write_key[size];
    float decay; //< Of the matrix, for the whole group
};

/**
 * @brief What linear attention calculates for all groups of tokens at once, before it changes the matrices
 */
template <typename In>
struct PreparedLinearTokens {
    In *rows;      //< (groups, key_heads, 2, ATTENTION_GROUP, LINEAR_HEAD_SIZE), first the queries and then the keys
    float *values; //< (groups, value_heads, ATTENTION_GROUP, LINEAR_HEAD_SIZE), times the steps
    LinearFactors<In> *factors; //< (groups, value_heads)
};

inline constexpr size_t MAX_NORMALIZED_SUM = 8192; //< Elements of a row, see add_and_normalize()

/**
 * @brief How many results of a kernel can consist of parts from several blocks, see is_last_part()
 */
inline constexpr size_t MAX_SHARED_RESULTS = 4096;
inline constexpr size_t MAX_ATTENTION_PARTS = 64; //< For each query

/**
 * @brief What a query has collected from some of the keys. The other parts have other keys.
 */
template <typename T, size_t N>
struct AttentionPart {
    T max; //< Of the scores
    T sum; //< Of exp(score - max)
    T values[N];
};

/**
 * @brief An element that could be the largest one, and where it is
 */
template <typename T>
struct MaxElement {
    T value = 0;
    size_t index = SIZE_MAX; //< This one if there is no element yet

    constexpr bool exists() const { return index != SIZE_MAX; }
};

/**
 * @brief Where kernels report an index that is out of range, because they can't throw
 */
struct IndexError {
    size_t index;
    size_t size; //< The number of elements that the index could select. 0 if there was no error.
};

// CUDA copies the arguments of a kernel byte by byte
static_assert(std::is_trivially_copyable_v<TensorView<float>> && std::is_trivially_copyable_v<MatrixView<float>>);

} // namespace lofi
