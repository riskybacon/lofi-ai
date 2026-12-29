/**
 * @brief The kernels. nvcc compiles only this file, and lofi/cuda.hpp starts them by their names.
 *
 * Each name is an operation and an element type. The operation has to be in kernel_operations in
 * lofi/cuda.hpp.
 */
#include <array>
#include <bit>
#include <cstddef>
#include <iterator>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include <cuda_bf16.h>

#include <lofi/shared/functions.hpp>
#include <lofi/shared/row_functions.hpp>
#include <lofi/shared/tensor_view.hpp>

using lofi::AttentionPart;
using lofi::IndexError;
using lofi::MatmulTiles;
using lofi::MatrixView;
using lofi::MAX_RANK;
using lofi::MaxElement;
using lofi::TensorRows;
using lofi::TensorView;
using lofi::THREADS_PER_BLOCK;
using lofi::TileBuffer;
using lofi::Tiles;
using lofi::View;

using bf16 = __nv_bfloat16; // The same bits as std::bfloat16_t

/**
 * @brief Call func with the position of element i of x, counted row by row, if there is one
 *
 * Dividing is slow on the GPU, so this stops at the first dimension that is large enough for i. All
 * dimensions before it have position 0, and the compiler leaves out their part of the math. Without gaps, a
 * tensor only has one dimension here, because kernel_views() joins them. That needs no division.
 *
 * @param later The position in the dimensions after Axis
 */
template <size_t Axis = MAX_RANK - 1, typename T, typename Func>
__device__ void with_position(const TensorView<T> &x, const size_t i, const Func func, const auto... later) {
    if (i < x.extents(Axis)) {
        [&]<size_t... Before>(std::index_sequence<Before...>) {
            func((Before * 0)..., i, later...);
        }(std::make_index_sequence<Axis>{});
    } else if constexpr (Axis > 0) {
        with_position<Axis - 1>(x, i / x.extents(Axis), func, i % x.extents(Axis), later...);
    }
}

/**
 * @brief Call func with the position of one element of x, a different one in each thread. Threads without one
 *        do nothing.
 */
template <typename T, typename Func>
__device__ void for_element_of_thread(const TensorView<T> &x, const Func func) {
    with_position(x, size_t{blockIdx.x} * blockDim.x + threadIdx.x, func);
}

/**
 * @brief out = func(x...) for each element. out can be the same tensor as one of the inputs.
 */
template <typename Func, typename T, typename... In>
__device__ void elementwise(const Func func, const TensorView<T> &out, const TensorView<In> &...x) {
    for_element_of_thread(out, [&](const auto... position) { out[position...] = func(x[position...]...); });
}

/**
 * @brief y += x. No element of y may be repeated, because several threads would then change it at the same time.
 *
 * If x has more bits than y, the sum is only rounded once.
 */
template <typename T, typename From>
__device__ void accumulate(const TensorView<T> &y, const TensorView<const From> &x) {
    using Sum = std::conditional_t<(sizeof(From) > sizeof(T)), From, T>;
    for_element_of_thread(y, [&](const auto... position) {
        y[position...] = static_cast<T>(static_cast<Sum>(y[position...]) + static_cast<Sum>(x[position...]));
    });
}

/**
 * @brief Several threads of a block that share the work for one result, like a sum
 *
 * One thread for each result would leave most of the GPU idle if there are only a few hundred of them.
 */
struct Team {
    unsigned size;
    unsigned distance; //< From one thread of the team to the next. 1, or 32 for threads in different warps.
    unsigned member;   //< The number of this thread in the team
    size_t result;     //< Which result it works on

    /**
     * @param size 32 if the terms are next to each other in memory: a warp is fastest if its threads read
     *             neighbors. Several warps can work together, so this can also be 64, 128 or 256. Otherwise 8, and each
     *             warp works on 32 results next to each other.
     */
    __device__ explicit Team(const unsigned size) : size(size), distance(size >= 32 ? 1 : 32) {
        const unsigned teams = THREADS_PER_BLOCK / size;
        member = threadIdx.x / distance % size;
        result = size_t{blockIdx.x} * teams + (size >= 32 ? threadIdx.x / size : threadIdx.x % 32);
    }

    /**
     * @brief Combine the values of all members, for example to their sum. All of them get the result.
     *
     * Every thread has to call this. The order is always the same, and so is the result.
     *
     * @param func func(x, y) has to be the same as func(y, x)
     */
    template <typename Value, typename Func>
    __device__ Value combine(Value value, const Func func) const {
        // The threads of a warp can exchange values without shared memory: first each two neighbors, then two pairs...
        if (size >= 32) {
#pragma unroll
            for (unsigned other = 1; other < 32; other *= 2) {
                value = func(value, from_lane(value, threadIdx.x % 32 ^ other));
            }
        }
        // What is left are the results of a few warps, or 8 threads in different warps
        const unsigned count = size >= 32 ? size / 32 : size;
        if (count > 1) {
            __shared__ Value values[THREADS_PER_BLOCK];
            const unsigned first = threadIdx.x - member * distance;
            const unsigned step = size >= 32 ? 32 : distance;
            if (size < 32 || member % 32 == 0) {
                values[threadIdx.x] = value;
            }
            __syncthreads();
            value = values[first];
            for (unsigned i = 1; i < count; ++i) {
                value = func(value, values[first + i * step]);
            }
            __syncthreads(); // Before the next call changes them
        }
        return value;
    }

  private:
    /**
     * @brief The value of another thread in the same warp. All 32 of them have to call this.
     */
    template <typename Value>
    static __device__ Value from_lane(const Value &value, const unsigned lane) {
        struct Words {
            unsigned x[sizeof(Value) / 4];
        };
        auto words = std::bit_cast<Words>(value);
#pragma unroll
        for (unsigned &word : words.x) {
            word = __shfl_sync(0xffffffff, word, lane);
        }
        return std::bit_cast<Value>(words);
    }
};

/**
 * @brief How a formula in lofi/shared/row_functions.hpp works along a row: a team shares it
 *
 * Every thread of a block has to call the same functions in the same order, even if there is no row for it.
 */
struct RowTeam {
    Team team;
    size_t n;     //< The size of a row
    bool has_row; //< The last block can have more teams than there are rows

    template <typename Func>
    __device__ void for_each(const Func func) const {
        for (size_t i = team.member; has_row && i < n; i += team.size) {
            func(i);
        }
    }

    template <typename Func>
    __device__ void once(const Func func) const {
        if (has_row && team.member == 0) {
            func();
        }
    }

    template <typename Func>
    __device__ auto sum(const Func func) const {
        std::remove_cvref_t<decltype(func(0))> sum = 0;
        for_each([&](const size_t i) { sum += func(i); });
        return team.combine(sum, [](const auto x, const auto y) { return x + y; });
    }

    template <typename Func>
    __device__ auto mean(const Func func) const {
        const auto total = sum(func);
        return total / static_cast<std::remove_const_t<decltype(total)>>(n);
    }

    template <typename Func>
    __device__ auto max(const Func func) const {
        // Without an element, a thread has the smallest number, which never replaces another one
        using T = std::remove_cvref_t<decltype(func(0))>;
        const auto larger = [](const T x, const T y) { return lofi::is_new_max(y, x) ? y : x; };
        T max = -std::numeric_limits<T>::infinity();
        for_each([&](const size_t i) { max = larger(max, func(i)); });
        return team.combine(max, larger);
    }
};

/**
 * @brief Call a formula from lofi/shared/row_functions.hpp for each row
 */
template <typename Func, typename... T>
__device__ void compute_rows(const Func func, const size_t n, const unsigned team_size,
                             const TensorRows<T> &...arrays) {
    const Team team(team_size);
    // Only find the rows here. Threads take different paths in with_position(), so they can't wait for each other.
    const auto row = [&]<typename U>(const TensorRows<U> &x) {
        U *first = nullptr;
        with_position(x.first, team.result, [&](const auto... position) { first = &x.first[position...]; });
        return lofi::Row<U>{first, x.stride};
    };
    [&](const auto... rows) { func(RowTeam{team, n, ((rows.data != nullptr) && ...)}, rows...); }(row(arrays)...);
}

/**
 * @brief Divide the elements along an axis into parts, and add up each of them
 *
 * @param out The sums, with one element along the axis for each part
 * @param first The first element of each part
 * @param part The number of each part. It has no data, only a view that counts them.
 * @param part_size The number of elements in each part. The last one can have fewer.
 * @param n The number of elements along the axis
 * @param stride The distance between them
 */
template <typename T>
__device__ void sum(const TensorView<T> &out, const TensorView<const T> &first, const TensorView<const T> &part,
                    const size_t part_size, const size_t n, const ssize_t stride, const unsigned team_size) {
    const Team team(team_size);
    using Sum = std::conditional_t<std::is_same_v<T, bf16>, float, T>; // 16 bits would lose many small terms
    Sum sum = 0;
    with_position(out, team.result, [&](const auto... position) {
        const size_t left = n - part.view[position...] * part_size;
        const T *x = &first[position...] + static_cast<ssize_t>(team.member) * stride;
        for (size_t i = team.member; i < part_size && i < left; i += team.size) {
            sum += static_cast<Sum>(*x);
            x += static_cast<ssize_t>(team.size) * stride;
        }
    });
    sum = team.combine(sum, [](const Sum x, const Sum y) { return x + y; });
    if (team.member == 0) {
        with_position(out, team.result, [&](const auto... position) { out[position...] = static_cast<T>(sum); });
    }
}

/**
 * @brief The larger one of two elements, or the first one if they are the same
 */
template <typename T>
__device__ MaxElement<T> larger(const MaxElement<T> &x, const MaxElement<T> &y) {
    if (!x.exists() || !y.exists()) {
        return x.exists() ? x : y;
    }
    if (lofi::is_new_max(y.value, x.value)) {
        return y;
    }
    const bool is_smaller = lofi::is_new_max(x.value, y.value);
    return is_smaller || x.index < y.index ? x : y;
}

/**
 * @brief The index of the largest element along an axis, and of the first one if there are several
 */
template <typename T>
__device__ void argmax(const TensorView<size_t> &out, const TensorView<const T> &first, const size_t n,
                       const ssize_t stride, const unsigned team_size) {
    const Team team(team_size);
    MaxElement<T> max{};
    with_position(out, team.result, [&](const auto... position) {
        const T *x = &first[position...] + static_cast<ssize_t>(team.member) * stride;
        for (size_t i = team.member; i < n; i += team.size) {
            max = larger(max, {*x, i});
            x += static_cast<ssize_t>(team.size) * stride;
        }
    });
    max = team.combine(max, larger<T>);
    if (team.member == 0) {
        with_position(out, team.result, [&](const auto... position) { out[position...] = max.index; });
    }
}

/**
 * @brief The largest element in each part of a few long rows. A block of threads works on each part.
 *
 * @param out num_parts elements for each row
 */
template <typename T>
__device__ void max_of_parts(MaxElement<T> *out, const TensorView<const T> &first, const size_t n, const ssize_t stride,
                             const size_t num_parts, const size_t part_size) {
    const Team team(THREADS_PER_BLOCK);
    MaxElement<T> max{};
    with_position(first, team.result / num_parts, [&](const auto... position) {
        const T *const x = &first[position...];
        const size_t begin = team.result % num_parts * part_size;
        const size_t end = min(begin + part_size, n);
        constexpr size_t num_loads = 4; // Before the first one is used
        for (size_t i = begin + team.member; i < end; i += num_loads * team.size) {
            T values[num_loads];
#pragma unroll
            for (size_t k = 0; k < num_loads; ++k) {
                const size_t index = i + k * team.size;
                values[k] = index < end ? x[static_cast<ssize_t>(index) * stride] : T{0};
            }
#pragma unroll
            for (size_t k = 0; k < num_loads; ++k) {
                const size_t index = i + k * team.size;
                max = larger(max, index < end ? MaxElement<T>{values[k], index} : MaxElement<T>{});
            }
        }
    });
    max = team.combine(max, larger<T>);
    if (team.member == 0) {
        out[team.result] = max;
    }
}

/**
 * @brief The index of the largest element of each row, from the results of max_of_parts()
 */
template <typename T>
__device__ void argmax_of_parts(const TensorView<size_t> &out, const MaxElement<T> *parts, const size_t num_parts) {
    const Team team(32);
    MaxElement<T> max{};
    with_position(out, team.result, [&](const auto...) {
        for (size_t i = team.member; i < num_parts; i += team.size) {
            max = larger(max, parts[team.result * num_parts + i]);
        }
    });
    max = team.combine(max, larger<T>);
    if (team.member == 0) {
        with_position(out, team.result, [&](const auto... position) { out[position...] = max.index; });
    }
}

/**
 * @brief Call func with the distance to the element that index selects. If it is out of range, only report that.
 */
template <typename Func>
__device__ void with_selected(const size_t index, const size_t n, const ssize_t stride, IndexError *error,
                              const Func func) {
    if (index < n) {
        func(static_cast<ssize_t>(index) * stride);
    } else {
        error->index = index;
        error->size = n;
    }
}

/**
 * @brief out = the elements of x that index selects along an axis
 *
 * @param first The elements that index 0 would select
 */
template <typename T>
__device__ void gather(const TensorView<T> &out, const TensorView<const T> &first,
                       const TensorView<const size_t> &index, const size_t n, const ssize_t stride, IndexError *error) {
    for_element_of_thread(out, [&](const auto... position) {
        with_selected(index[position...], n, stride, error,
                      [&](const ssize_t distance) { out[position...] = (&first[position...])[distance]; });
    });
}

/**
 * @brief Add g to the elements that index selects. Several threads can select the same one.
 */
template <typename T>
__device__ void scatter_add(const TensorView<T> &first, const TensorView<const T> &g,
                            const TensorView<const size_t> &index, const size_t n, const ssize_t stride,
                            IndexError *error) {
    for_element_of_thread(g, [&](const auto... position) {
        with_selected(index[position...], n, stride, error,
                      [&](const ssize_t distance) { atomicAdd(&(&first[position...])[distance], g[position...]); });
    });
}

/**
 * @brief Replace the elements of x that index selects along an axis. Each of them can only be selected once.
 */
template <typename T>
__device__ void index_copy(const TensorView<T> &first, const TensorView<const T> &y,
                           const TensorView<const size_t> &index, const size_t n, const ssize_t stride,
                           IndexError *error) {
    for_element_of_thread(y, [&](const auto... position) {
        with_selected(index[position...], n, stride, error,
                      [&](const ssize_t distance) { (&first[position...])[distance] = y[position...]; });
    });
}

/**
 * @brief func(x...) for each element, where func can change all of them
 */
template <typename Func, typename T, typename... Others>
__device__ void update(const Func func, const TensorView<T> &x, const TensorView<Others> &...others) {
    for_element_of_thread(x, [&](const auto... position) { func(x[position...], others[position...]...); });
}

/**
 * @brief out = the elements of x as another type
 */
template <typename To, typename From>
__device__ void convert(const TensorView<To> &out, const TensorView<const From> &x) {
    for_element_of_thread(out, [&](const auto... position) { out[position...] = static_cast<To>(x[position...]); });
}

template <typename T>
__device__ void fill(const TensorView<T> &y, const T value) {
    for_element_of_thread(y, [&](const auto... position) { y[position...] = value; });
}

/**
 * @brief The elements of a tile that one thread copies from GPU memory to shared memory: a few neighbors in some rows
 *
 * Reading and writing are separate, so that a thread can start to read everything that it needs, and does something
 * else until the elements arrive. This made a matmul 2 times faster than reading one row after the other.
 *
 * @tparam Threads The number of threads in the block. Together, they copy the whole tile.
 * @tparam Aligned The result of MatrixView::has_aligned_rows(). Then one instruction reads 16 bytes, which is up to 4
 * times faster.
 */
template <typename T, size_t Rows, size_t Columns, unsigned Threads, bool Aligned>
class TileCopy {
    static constexpr unsigned size = sizeof(T) < 4 ? 16 / sizeof(T) : 4;
    static constexpr unsigned per_row = Columns / size; //< Threads
    static constexpr unsigned rows_per_thread = Rows * per_row / Threads;
    static_assert(Columns % size == 0 && Threads % per_row == 0 && rows_per_thread > 0);

    struct Elements {
        T x[size];
    };
    struct Words {
        unsigned x[sizeof(Elements) / 4];
    };

    // All loops over these are unrolled, so they are in registers. Words stay words until write(), because taking them
    // apart would wait for them.
    std::conditional_t<Aligned, Words, Elements> loaded_[rows_per_thread];
    unsigned num_columns_; //< Of the tile. Smaller at the end of the array.

    static __device__ unsigned column() { return threadIdx.x % per_row * size; }
    static __device__ unsigned row(const unsigned i) { return threadIdx.x / per_row + i * (Threads / per_row); }

    /**
     * @brief The bits of a word that belong to elements in the array
     */
    __device__ unsigned mask(const unsigned word) const {
        const int bytes = (static_cast<int>(num_columns_) - static_cast<int>(column())) * static_cast<int>(sizeof(T)) -
                          static_cast<int>(word) * 4;
        return bytes >= 4 ? ~0u : bytes <= 0 ? 0 : (1u << (bytes * 8)) - 1;
    }

  public:
    /**
     * @brief Start to read. Elements outside of the array become 0.
     */
    template <typename Tile>
    __device__ void read(const T *data, const Tile &tile) {
        const T *from = data + static_cast<ssize_t>(tile[row(0), column()]);
        const ssize_t next_row = tile.strides(0) * (Threads / per_row);
        const ssize_t next_column = tile.strides(1);
        num_columns_ = tile.extents(1);
        const unsigned num_rows = column() < num_columns_ ? tile.extents(0) : 0;
#pragma unroll
        for (unsigned i = 0; i < rows_per_thread; ++i, from += next_row) {
            auto &x = loaded_[i].x;
            if constexpr (Aligned) {
                // This can read a few elements after the end of a row, but only from the same 16 bytes as its last one.
                // Such memory always exists, and write() doesn't use them.
#pragma unroll
                for (unsigned word = 0; word < sizeof(Words) / 4; word += 4) {
                    const uint4 four =
                        row(i) < num_rows ? *reinterpret_cast<const uint4 *>(from + word * 4 / sizeof(T)) : uint4{};
                    x[word] = four.x;
                    x[word + 1] = four.y;
                    x[word + 2] = four.z;
                    x[word + 3] = four.w;
                }
            } else {
#pragma unroll
                for (unsigned j = 0; j < size; ++j) {
                    const bool exists = row(i) < num_rows && column() + j < num_columns_;
                    x[j] = exists ? from[j * next_column] : T(0);
                }
            }
        }
    }

    /**
     * @brief Wait for the elements, and write them with the element type of the buffer
     */
    template <typename Out, size_t Padding>
    __device__ void write(TileBuffer<Out, Rows, Columns, Padding> &out) const {
        // Two versions of the same loop, because removing elements takes many instructions
        if (Aligned && num_columns_ < Columns) {
            write<true>(out);
        } else {
            write<false>(out);
        }
    }

  private:
    /**
     * @tparam AtEnd Whether the tile is at the end of the array, so that some of the loaded elements aren't in it
     */
    template <bool AtEnd, typename Out, size_t Padding>
    __device__ void write(TileBuffer<Out, Rows, Columns, Padding> &out) const {
#pragma unroll
        for (unsigned i = 0; i < rows_per_thread; ++i) {
            auto loaded = loaded_[i];
            if constexpr (Aligned && AtEnd) {
#pragma unroll
                for (unsigned word = 0; word < sizeof(Words) / 4; ++word) {
                    loaded.x[word] &= mask(word);
                }
            }
            Out *const to = &out[row(i), column()];
            if constexpr (std::is_same_v<T, Out>) {
                *reinterpret_cast<uint4 *>(to) = std::bit_cast<uint4>(loaded);
            } else {
                const auto elements = std::bit_cast<Elements>(loaded);
#pragma unroll
                for (unsigned j = 0; j < size; ++j) {
                    to[j] = Out(elements.x[j]);
                }
            }
        }
    }
};

/**
 * @brief Products of matrices with 16 x 16 elements, which the 32 threads of a warp compute together
 *
 * The names of the instructions and which thread has which element are from the PTX reference of NVIDIA:
 * https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions
 * wmma in mma.h is simpler, but doesn't always use ldmatrix, which made this up to 2 times slower.
 *
 * Each thread has two neighbors in rows that are 8 apart. In all of these, lane is the number of the thread in its
 * warp.
 */
struct TensorCore {
    static constexpr size_t size = 16;

    /**
     * @brief The elements of one matrix that a thread has, always two in each number
     */
    struct Input {
        unsigned x[4];
    };

    float sums[2][4] = {}; //< For columns 0 to 7, and 8 to 15

    /**
     * @brief One instruction reads four matrices with 8 x 8 elements, and each thread gives it the address of one row
     *
     * @tparam Transpose Whether the instruction transposes each of the four
     * @tparam Swap Whether the second one is right of the first one, and not below it
     */
    template <bool Transpose, bool Swap>
    static __device__ Input load(const bf16 *first, const size_t stride) {
        const unsigned lane = threadIdx.x % 32;
        const unsigned matrix = lane / 8;
        const unsigned below = Swap ? matrix / 2 : matrix % 2;
        const unsigned right = Swap ? matrix % 2 : matrix / 2;
        const auto address =
            static_cast<unsigned>(__cvta_generic_to_shared(first + (lane % 8 + below * 8) * stride + right * 8));
        Input out;
        if constexpr (Transpose) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(out.x[0]), "=r"(out.x[1]), "=r"(out.x[2]), "=r"(out.x[3])
                         : "r"(address));
        } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(out.x[0]), "=r"(out.x[1]), "=r"(out.x[2]), "=r"(out.x[3])
                         : "r"(address));
        }
        return out;
    }

    /**
     * @brief Read the first matrix of a product from shared memory
     *
     * @tparam Transposed Whether the transposed matrix is in memory
     * @param first The first element. The address, and the distance between rows, must be a multiple of 16 bytes.
     */
    template <bool Transposed>
    static __device__ Input load_a(const bf16 *first, const size_t stride) {
        return load<Transposed, Transposed>(first, stride);
    }

    /**
     * @brief The same for the second matrix. The instruction for products needs its columns, so this is the other way
     *        around.
     */
    template <bool Transposed>
    static __device__ Input load_b(const bf16 *first, const size_t stride) {
        return load<!Transposed, Transposed>(first, stride);
    }

    /**
     * @brief sums += a @ b
     */
    __device__ void add_product(const Input &a, const Input &b) {
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            auto &sum = sums[half];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                         : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
                         : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[half * 2]),
                           "r"(b.x[half * 2 + 1]));
        }
    }

    /**
     * @brief Write the sums of this thread. The other threads of the warp write the rest.
     */
    __device__ void store(TileBuffer<float, size, size> &out) const {
        const unsigned lane = threadIdx.x % 32;
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                out[lane / 4 + i / 2 * 8, lane % 4 * 2 + i % 2 + half * 8] = sums[half][i];
            }
        }
    }
};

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
 * @brief The tiles of the inputs, and the shared memory of a block, see matmul()
 *
 * @tparam In The element type of the inputs in GPU memory
 */
template <MatmulConfig Config, typename In>
struct MatmulBuffers {
    // How many columns of a and rows of b are in shared memory. More are faster, because the threads wait for each
    // other less often, but each thread needs registers for the bytes that it reads ahead.
    static constexpr size_t shared_size = 128 / sizeof(In);
    static constexpr size_t block = Config.tiles.block;

    template <bool SumAlongRows>
    struct Input {
        static constexpr size_t rows = SumAlongRows ? block : shared_size;
        static constexpr size_t columns = SumAlongRows ? shared_size : block;

        using AllTiles = Tiles<rows, columns>;
        using Iterator = typename AllTiles::template Iterator<SumAlongRows ? 1 : 0>;
        using Copy = TileCopy<In, rows, columns, Config.tiles.threads, Config.aligned>;

        TileBuffer<bf16, rows, columns, 8> buffer; // With padding, see TileBuffer

        /**
         * @brief The tiles that belong to one row or column of tiles of the result
         */
        static __device__ Iterator tiles(const View<2> &view, const size_t position) {
            return AllTiles(view).template along < SumAlongRows ? 1 : 0 > (position).begin();
        }

        /**
         * @param position In the rows of a or the columns of b
         * @param k Which term of the sums
         */
        __device__ const bf16 *address(const size_t position, const size_t k) {
            return SumAlongRows ? &buffer[position, k] : &buffer[k, position];
        }
    };
    using A = Input<!Config.transposed_a>;
    using B = Input<Config.transposed_b>;

    A a;
    B b;
    TileBuffer<float, 16, 16> out[Config.tiles.threads / 32]; // One for each warp
};

/**
 * @brief Write the results of a warp to GPU memory
 *
 * They go through shared memory, so that the warp writes whole rows. That is faster.
 *
 * @tparam Whole Whether all of them belong to the array, and one instruction can write 16 bytes of a row
 * @param tile Where they belong
 */
template <bool Whole, typename T, size_t PartRows, size_t PartColumns, typename Tile>
__device__ void write_products(T *out, const Tile &tile, const TensorCore (&products)[PartRows][PartColumns],
                               TileBuffer<float, TensorCore::size, TensorCore::size> &buffer) {
    constexpr size_t size = TensorCore::size;
    constexpr unsigned neighbors = Whole ? 16 / sizeof(T) : 1;
    const auto parts = tile.template divide<size, size>();
#pragma unroll
    for (unsigned i = 0; i < PartRows; ++i) {
#pragma unroll
        for (unsigned j = 0; j < PartColumns; ++j) {
            const auto part = parts[i, j];
            products[i][j].store(buffer);
            __syncwarp();
#pragma unroll
            for (unsigned element = threadIdx.x % 32 * neighbors; element < size * size; element += 32 * neighbors) {
                const unsigned row = element / size;
                const unsigned column = element % size;
                if constexpr (Whole && std::is_same_v<T, float>) {
                    // As one value. The compiler split the write again if this read four numbers.
                    *reinterpret_cast<uint4 *>(&out[part[row, column]]) =
                        *reinterpret_cast<const uint4 *>(&buffer[row, column]);
                } else if constexpr (Whole) {
                    // Also as one value. This made gated_matmul() up to 1.5 times faster than a write for each number.
                    alignas(16) T rounded[neighbors];
#pragma unroll
                    for (unsigned k = 0; k < neighbors; ++k) {
                        rounded[k] = buffer[row, column + k];
                    }
                    *reinterpret_cast<uint4 *>(&out[part[row, column]]) = *reinterpret_cast<const uint4 *>(rounded);
                } else if (part.contains(row, column)) {
                    out[part[row, column]] = buffer[row, column];
                }
            }
            __syncwarp();
        }
    }
}

/**
 * @brief The tile of one block, see matmul()
 */
template <MatmulConfig Config, typename T, typename In>
__device__ void matmul_tile(MatmulBuffers<Config, In> &buffers, T *out, const In *a, const In *b,
                            const typename Tiles<Config.tiles.block, Config.tiles.block>::Tile &out_tile,
                            typename MatmulBuffers<Config, In>::A::Iterator a_tile,
                            typename MatmulBuffers<Config, In>::B::Iterator b_tile) {
    constexpr MatmulTiles Sizes = Config.tiles;
    constexpr size_t size = TensorCore::size;
    constexpr size_t shared_size = MatmulBuffers<Config, In>::shared_size;
    constexpr unsigned num_warps = Sizes.threads / 32;
    constexpr unsigned warps_per_row = Sizes.block / Sizes.warp_columns;
    constexpr unsigned part_rows = Sizes.warp_rows / size;
    constexpr unsigned part_columns = Sizes.warp_columns / size;
    static_assert(num_warps * Sizes.warp_rows * Sizes.warp_columns == Sizes.block * Sizes.block);

    const unsigned warp = threadIdx.x / 32;
    const unsigned warp_row = warp / warps_per_row;
    const unsigned warp_column = warp % warps_per_row;

    // All loops over i and j are unrolled, so these arrays are in registers
    TensorCore products[part_rows][part_columns];
    typename MatmulBuffers<Config, In>::A::Copy next_a;
    typename MatmulBuffers<Config, In>::B::Copy next_b;
    const auto read = [&]() {
        next_a.read(a, *a_tile);
        next_b.read(b, *b_tile);
    };

    constexpr auto end = std::default_sentinel;
    if (a_tile != end) {
        read();
    }
    while (a_tile != end) {
        next_a.write(buffers.a.buffer);
        next_b.write(buffers.b.buffer);
        __syncthreads();
        ++a_tile;
        ++b_tile;
        if (a_tile != end) {
            read(); // The elements arrive while the tensor cores work
        }
#pragma unroll
        for (size_t k = 0; k < shared_size; k += size) {
            TensorCore::Input a_parts[part_rows];
            TensorCore::Input b_parts[part_columns];
#pragma unroll
            for (unsigned i = 0; i < part_rows; ++i) {
                a_parts[i] = TensorCore::load_a<Config.transposed_a>(
                    buffers.a.address(warp_row * Sizes.warp_rows + i * size, k), buffers.a.buffer.stride);
            }
#pragma unroll
            for (unsigned j = 0; j < part_columns; ++j) {
                b_parts[j] = TensorCore::load_b<Config.transposed_b>(
                    buffers.b.address(warp_column * Sizes.warp_columns + j * size, k), buffers.b.buffer.stride);
            }
#pragma unroll
            for (unsigned i = 0; i < part_rows; ++i) {
#pragma unroll
                for (unsigned j = 0; j < part_columns; ++j) {
                    products[i][j].add_product(a_parts[i], b_parts[j]);
                }
            }
        }
        __syncthreads(); // Before the next step changes the buffers
    }

    const auto tile = out_tile.template divide<Sizes.warp_rows, Sizes.warp_columns>()[warp_row, warp_column];
    const auto address = reinterpret_cast<uintptr_t>(out + static_cast<ssize_t>(tile[0u, 0u]));
    const bool aligned = tile.strides(1) == 1 && tile.strides(0) * sizeof(T) % 16 == 0 && address % 16 == 0;
    if (aligned && tile.extents(0) == Sizes.warp_rows && tile.extents(1) == Sizes.warp_columns) {
        write_products<true>(out, tile, products, buffers.out[warp]);
    } else {
        write_products<false>(out, tile, products, buffers.out[warp]);
    }
}

/**
 * @brief out = a @ b, computed by the tensor cores with 16-bit floats, and added up with 32 bits
 *
 * Tensor cores multiply matrices with 16 x 16 elements. The threads of a warp do this together. The work is divided
 * into tiles, and each smaller tile is in faster memory. With SMALL_MATMUL_TILES:
 *
 * - The tile of a block has 64 x 64 results. Its inputs are copied to shared memory, some columns of a and rows of b
 *   at once, see MatmulBuffers.
 * - The tile of a warp has 32 x 32 results, which it adds up in registers.
 * - The tensor cores compute 16 x 16 results at once.
 *
 * Blocks with neighboring numbers run at about the same time. They read the same tiles of a if they are in the same
 * row, and the same tiles of b if they are in the same column. If they form a square, they read the fewest different
 * tiles, and find most of them in the cache.
 *
 * If a or b is transposed in memory, it is copied to shared memory like that. The instruction that loads it from there
 * can transpose it.
 *
 * @param a With the layout in memory: a.T if Config.transposed_a. The same for b.
 * @param group_rows The number of rows of such a square
 */
template <MatmulConfig Config, typename T, typename In>
__device__ void matmul(const MatrixView<T> &out, const MatrixView<const In> &a, const MatrixView<const In> &b,
                       const unsigned group_rows) {
    using Buffers = MatmulBuffers<Config, In>;
    const Tiles<Config.tiles.block, Config.tiles.block> out_tiles(out.matrix);

    // Which tile of which matrix this block computes
    unsigned block = blockIdx.x;
    const auto next = [&block](const size_t extent) {
        const unsigned position = block % static_cast<unsigned>(extent);
        block /= static_cast<unsigned>(extent);
        return position;
    };
    const unsigned rows = out_tiles.count(0);
    const unsigned columns = out_tiles.count(1);
    const unsigned position = next(size_t{rows} * columns);
    const unsigned first_row = position / (group_rows * columns) * group_rows;
    const unsigned rows_here = min(group_rows, rows - first_row); // The last group can have fewer
    const unsigned row = first_row + position % (group_rows * columns) % rows_here;
    const unsigned column = position % (group_rows * columns) / rows_here;
    const unsigned k = next(out.batch.extents(2));
    const unsigned j = next(out.batch.extents(1));
    const unsigned i = block;

    __shared__ Buffers buffers;
    matmul_tile<Config>(buffers, out.first(i, j, k), a.first(i, j, k), b.first(i, j, k), out_tiles[row, column],
                        Buffers::A::tiles(a.matrix, row), Buffers::B::tiles(b.matrix, column));
}

/**
 * @brief out = silu(x @ gate) * (x @ y), like two matmul() that share the tiles of x, and then SiluMultiply
 *
 * Each warp computes the same results of both products, so the two numbers that belong together are in the same thread,
 * and the products are never in GPU memory.
 *
 * @tparam Sizes The rows, and the columns of both products together. This has the same number of sums in registers as
 *               a matmul with these tiles.
 * @param x With aligned rows
 * @param gate, y Transposed in memory, also with aligned rows
 */
template <MatmulTiles Sizes, typename To>
__device__ void gated_matmul(const MatrixView<To> &out, const MatrixView<const bf16> &x,
                             const MatrixView<const bf16> &gate, const MatrixView<const bf16> &y,
                             const unsigned group_rows) {
    constexpr unsigned size = TensorCore::size;
    constexpr unsigned rows = Sizes.block;
    constexpr unsigned columns = Sizes.block / 2;
    constexpr unsigned warp_rows = Sizes.warp_rows;
    constexpr unsigned warp_columns = Sizes.warp_columns / 2;
    constexpr unsigned part_rows = warp_rows / size;
    constexpr unsigned part_columns = warp_columns / size;
    constexpr unsigned terms = 64; // In shared memory at once
    static_assert(warp_columns % size == 0 && Sizes.threads / 32 * warp_rows * warp_columns == rows * columns);

    // Blocks that run at the same time form squares, see matmul()
    const Tiles<rows, columns> out_tiles(out.matrix);
    const unsigned all_rows = out_tiles.count(0);
    const unsigned all_columns = out_tiles.count(1);
    const unsigned first_row = blockIdx.x / (group_rows * all_columns) * group_rows;
    const unsigned rows_here = min(group_rows, all_rows - first_row);
    const unsigned row = first_row + blockIdx.x % (group_rows * all_columns) % rows_here;
    const unsigned column = blockIdx.x % (group_rows * all_columns) / rows_here;

    struct Buffers {
        TileBuffer<bf16, rows, terms, 8> x; // With padding, see TileBuffer
        TileBuffer<bf16, columns, terms, 8> gate;
        TileBuffer<bf16, columns, terms, 8> y;
        TileBuffer<float, size, size> out[Sizes.threads / 32];
    };
    __shared__ Buffers buffers;

    using WeightTiles = Tiles<columns, terms>;
    auto x_tile = Tiles<rows, terms>(x.matrix).template along<1>(row).begin();
    auto gate_tile = WeightTiles(gate.matrix).template along<1>(column).begin();
    auto y_tile = WeightTiles(y.matrix).template along<1>(column).begin();
    TileCopy<bf16, rows, terms, Sizes.threads, true> next_x;
    TileCopy<bf16, columns, terms, Sizes.threads, true> next_gate;
    TileCopy<bf16, columns, terms, Sizes.threads, true> next_y;
    const auto read = [&] {
        next_x.read(x.first(0, 0, 0), *x_tile);
        next_gate.read(gate.first(0, 0, 0), *gate_tile);
        next_y.read(y.first(0, 0, 0), *y_tile);
    };

    const unsigned warp = threadIdx.x / 32;
    const unsigned warp_row = warp / (columns / warp_columns);
    const unsigned warp_column = warp % (columns / warp_columns);
    TensorCore gates[part_rows][part_columns];
    TensorCore others[part_rows][part_columns];
    constexpr auto end = std::default_sentinel;
    if (x_tile != end) {
        read();
    }
    while (x_tile != end) {
        next_x.write(buffers.x);
        next_gate.write(buffers.gate);
        next_y.write(buffers.y);
        __syncthreads();
        ++x_tile;
        ++gate_tile;
        ++y_tile;
        if (x_tile != end) {
            read(); // The elements arrive while the tensor cores work
        }
#pragma unroll
        for (unsigned k = 0; k < terms; k += size) {
            TensorCore::Input x_parts[part_rows];
#pragma unroll
            for (unsigned i = 0; i < part_rows; ++i) {
                x_parts[i] =
                    TensorCore::load_a<false>(&buffers.x[warp_row * warp_rows + i * size, k], buffers.x.stride);
            }
#pragma unroll
            for (unsigned j = 0; j < part_columns; ++j) {
                const unsigned first = warp_column * warp_columns + j * size;
                const auto gate_part = TensorCore::load_b<true>(&buffers.gate[first, k], buffers.gate.stride);
                const auto y_part = TensorCore::load_b<true>(&buffers.y[first, k], buffers.y.stride);
#pragma unroll
                for (unsigned i = 0; i < part_rows; ++i) {
                    gates[i][j].add_product(x_parts[i], gate_part);
                    others[i][j].add_product(x_parts[i], y_part);
                }
            }
        }
        __syncthreads(); // Before the next step changes the buffers
    }

#pragma unroll
    for (unsigned i = 0; i < part_rows; ++i) {
#pragma unroll
        for (unsigned j = 0; j < part_columns; ++j) {
#pragma unroll
            for (unsigned half = 0; half < 2; ++half) {
#pragma unroll
                for (unsigned k = 0; k < 4; ++k) {
                    float &sum = gates[i][j].sums[half][k];
                    sum = lofi::SiluMultiply{}(sum, others[i][j].sums[half][k]);
                }
            }
        }
    }
    const auto tile = out_tiles[row, column].template divide<warp_rows, warp_columns>()[warp_row, warp_column];
    To *const first = out.first(0, 0, 0);
    if (tile.extents(0) == warp_rows && tile.extents(1) == warp_columns) {
        write_products<true>(first, tile, gates, buffers.out[warp]);
    } else {
        write_products<false>(first, tile, gates, buffers.out[warp]);
    }
}

/**
 * @brief 16 bytes that a thread reads with one instruction, as several numbers
 *
 * They stay as they are until one of them is used, because taking them apart waits for them.
 */
template <typename T>
struct Neighbors {
    static constexpr unsigned size = 16 / sizeof(T);

    uint4 words;

    /**
     * @param x Starts at a multiple of 16 bytes
     * @param exists Without it, all of them are 0
     */
    __device__ Neighbors(const T *x, const bool exists)
        : words(exists ? *reinterpret_cast<const uint4 *>(x) : uint4{0, 0, 0, 0}) {}

    /**
     * @param i Has to be known when this is compiled, like in an unrolled loop
     */
    __device__ float operator[](const unsigned i) const {
        const unsigned word = i * sizeof(T) / 4;
        const unsigned bits = word == 0 ? words.x : word == 1 ? words.y : word == 2 ? words.z : words.w;
        if constexpr (std::is_same_v<T, bf16>) {
            return __uint_as_float(i % 2 == 0 ? bits << 16 : bits & 0xffff0000);
        } else {
            return __uint_as_float(bits);
        }
    }
};

/**
 * @brief The threads of a warp that work together with this one, as a mask, if each Size neighbors do
 *
 * With this mask, threads only wait for their own group. The others can already be somewhere else.
 */
template <unsigned Size>
__device__ unsigned group_mask() {
    return Size == 32 ? ~0u : ((1u << Size % 32) - 1) << (threadIdx.x % 32 / Size * Size);
}

/**
 * @brief The sum of the numbers of such a group. All of its threads have to call this.
 */
template <unsigned Size = 32>
__device__ float sum_of_lanes(float x) {
#pragma unroll
    for (unsigned other = 1; other < Size; other *= 2) {
        x += __shfl_xor_sync(group_mask<Size>(), x, other);
    }
    return x;
}

/**
 * @brief Four times 16 bytes of a row, which a thread asks for at once
 *
 * A warp reads the row in steps of this size. On an Orin, four loads were faster than one or two. The indexes have 32
 * bits, because then the threads need fewer registers, and more of them can work at the same time.
 */
class Loads {
    static constexpr unsigned count = 4;
    static constexpr unsigned warp = 32;
    using Loaded = Neighbors<bf16>;
    std::array<Loaded, count> loaded_;

    template <unsigned... I>
    __device__ Loads(const bf16 *x, const unsigned first, const unsigned n, std::integer_sequence<unsigned, I...>)
        : loaded_{Loaded(x + first + I * warp * Loaded::size, first + I * warp * Loaded::size < n)...} {}

  public:
    static constexpr unsigned step = count * warp * Loaded::size;

    /**
     * @brief Where this thread starts in a row
     */
    static __device__ unsigned begin() { return threadIdx.x % warp * Loaded::size; }

    /**
     * @param x A row that starts at a multiple of 16 bytes
     * @param n Its size. Elements behind it are 0.
     */
    __device__ Loads(const bf16 *x, const unsigned first, const unsigned n)
        : Loads(x, first, n, std::make_integer_sequence<unsigned, count>{}) {}

    __device__ float sum_of_products(const Loads &y) const {
        float sum = 0;
#pragma unroll
        for (unsigned i = 0; i < count; ++i) {
#pragma unroll
            for (unsigned j = 0; j < Loaded::size; ++j) {
                sum += loaded_[i][j] * y.loaded_[i][j];
            }
        }
        return sum;
    }
};

/**
 * @brief The sum of x[i] * y[i], which a warp computes together. All of its threads get the result.
 *
 * With a single row, tensor cores have little to do, and reading the matrix from memory takes almost all of the time.
 *
 * @param x, y Start at multiples of 16 bytes
 * @param n A multiple of 8
 * @param first, sum Where this thread continues, and what it has so far
 */
__device__ float dot_product(const bf16 *x, const bf16 *y, const unsigned n, unsigned first = Loads::begin(),
                             float sum = 0) {
    for (; first < n; first += Loads::step) {
        const Loads x_loaded(x, first, n);
        const Loads y_loaded(y, first, n);
        sum += x_loaded.sum_of_products(y_loaded);
    }
    return sum_of_lanes(sum);
}

/**
 * @brief The same as RmsNormalize for a row without gaps, on which a block of threads works together
 *
 * @param x, weight Start at multiples of 16 bytes
 * @param n A multiple of 4
 * @param after_first_loads Is called when the first elements are on their way, to start other loads
 */
template <typename To>
__device__ void normalize_row(To *out, const float *x, const float *weight, const unsigned n, const float eps,
                              const auto after_first_loads) {
    using Loaded = Neighbors<float>;
    const unsigned begin = threadIdx.x * Loaded::size;
    const unsigned step = blockDim.x * Loaded::size;
    const Loaded first_x(x + begin, begin < n);
    const Loaded first_weight(weight + begin, begin < n);
    after_first_loads();

    const auto sum_of_squares = [](const Loaded &x) { return x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]; };
    float sum = sum_of_squares(first_x);
    for (unsigned i = begin + step; i < n; i += step) {
        sum += sum_of_squares(Loaded(x + i, true));
    }
    sum = Team(blockDim.x).combine(sum, [](const float x, const float y) { return x + y; });
    const float inverse_size = 1 / sqrtf(sum / static_cast<float>(n) + eps);

    const auto write = [&](const unsigned i, const Loaded &x, const Loaded &weight) {
#pragma unroll
        for (unsigned k = 0; k < Loaded::size; ++k) {
            out[i + k] = static_cast<To>(x[k] * inverse_size * weight[k]);
        }
    };
    if (begin < n) {
        write(begin, first_x, first_weight);
    }
    for (unsigned i = begin + step; i < n; i += step) {
        write(i, Loaded(x + i, true), Loaded(weight + i, true));
    }
}

/**
 * @brief Calls func with the row x, and its dot_product() with y
 *
 * @param n The size of x
 * @param size The same, or 0 if there is no y for this warp
 */
__device__ void with_row(const bf16 *x, const unsigned, const bf16 *y, const unsigned size, const auto func) {
    func(x, dot_product(x, y, size));
}

/**
 * @brief The same for a row that has to be normalized first. All threads of the block have to call this.
 *
 * Every block computes the norm again. That is faster than another kernel that does it once, because the memory isn't
 * idle: the first elements of y are already on their way. They come after the ones for the norm, which would otherwise
 * wait behind them. On an Orin, this order saved 2 us of 53.
 */
__device__ void with_row(const lofi::RowToNormalize &x, const unsigned n, const bf16 *y, const unsigned size,
                         const auto func) {
    __shared__ __align__(16) bf16 normalized[lofi::RowToNormalize::max_size];
    std::optional<Loads> first_of_y;
    normalize_row(normalized, x.data, x.weight, n, x.eps, [&] { first_of_y.emplace(y, Loads::begin(), size); });
    __syncthreads();
    const float sum = Loads(normalized, Loads::begin(), size).sum_of_products(*first_of_y);
    func(static_cast<const bf16 *>(normalized), dot_product(normalized, y, size, Loads::begin() + Loads::step, sum));
}

/**
 * @brief Multiply up to three matrices with the same vector. Each warp computes one result.
 *
 * One kernel for all of them is faster than one for each, because the GPU is only busy with the last results of a
 * kernel when it ends.
 *
 * The matrices are separate arguments, and not an array: with an index that is only known at run time, the compiler
 * doesn't know that they are in GPU memory. The loads were then up to 2 times slower.
 */
template <typename T>
__device__ void multiply_with_vector(const lofi::MatrixTimesVector<T, bf16> &a,
                                     const lofi::MatrixTimesVector<T, bf16> &b,
                                     const lofi::MatrixTimesVector<T, bf16> &c, const bf16 *x, const size_t n) {
    size_t row = (size_t{blockIdx.x} * blockDim.x + threadIdx.x) / 32;
    const auto compute = [&](const lofi::MatrixTimesVector<T, bf16> &product) {
        const float sum = dot_product(x, product.matrix + row * product.stride, n);
        if (threadIdx.x % 32 == 0) {
            product.out[row] = static_cast<T>(product.addend ? product.addend[row] + sum : sum);
        }
    };
    if (row < a.rows) {
        compute(a);
    } else if (row -= a.rows; row < b.rows) {
        compute(b);
    } else if (row -= b.rows; row < c.rows) {
        compute(c);
    }
}

/**
 * @brief The same for a vector that has to be normalized first, without an addend
 *
 * Here, a warp first chooses its matrix, because all warps of the block have to normalize together.
 */
__device__ void normalize_and_multiply(const lofi::MatrixTimesVector<float, bf16> &a,
                                       const lofi::MatrixTimesVector<float, bf16> &b,
                                       const lofi::MatrixTimesVector<float, bf16> &c, const lofi::RowToNormalize &x,
                                       const size_t n) {
    size_t row = (size_t{blockIdx.x} * blockDim.x + threadIdx.x) / 32;
    lofi::MatrixTimesVector<float, bf16> product{};
    if (row < a.rows) {
        product = a;
    } else if (row -= a.rows; row < b.rows) {
        product = b;
    } else if (row -= b.rows; row < c.rows) {
        product = c;
    }
    const bool exists = row < product.rows; // The last block can have too many threads
    with_row(x, n, product.matrix + row * product.stride, exists ? n : 0, [&](const bf16 *, const float sum) {
        if (exists && threadIdx.x % 32 == 0) {
            product.out[row] = sum;
        }
    });
}

/**
 * @brief Multiply two matrices with the same vector, and then out = silu(gate) * y for each pair of results
 */
template <typename T, typename To, typename Row>
__device__ void gated_multiply_with_vector(const lofi::MatrixTimesVector<To, bf16> &gate,
                                           const lofi::MatrixTimesVector<To, bf16> &y, const Row &x, const size_t n) {
    const size_t row = (size_t{blockIdx.x} * blockDim.x + threadIdx.x) / 32;
    const unsigned size = row < gate.rows ? n : 0;
    with_row(x, n, gate.matrix + row * gate.stride, size, [&](const bf16 *x, const float gate_sum) {
        const float y_sum = dot_product(x, y.matrix + row * y.stride, size);
        if (size > 0 && threadIdx.x % 32 == 0) {
            gate.out[row] = static_cast<To>(lofi::SiluMultiply{}(static_cast<T>(gate_sum), static_cast<T>(y_sum)));
        }
    });
}

/**
 * @brief A row of attention that a group of threads shares. Each of them has these elements in registers.
 *
 * With BF16, these are as many as a thread can load at once, and half of a warp shares a row.
 */
template <typename In>
using RowPart = std::array<float, Neighbors<In>::size>;

template <typename In>
inline constexpr unsigned ROW_THREADS = lofi::ATTENTION_HEAD_SIZE / Neighbors<In>::size;

/**
 * @brief The elements that start at x, which has to be a multiple of 16 bytes
 */
template <typename In>
__device__ RowPart<In> load_part(const float *x) {
    using Loaded = Neighbors<float>;
    RowPart<In> out;
    const auto loaded = [&]<size_t... I>(std::index_sequence<I...>) {
        return std::array{Loaded(x + I * Loaded::size, true)...};
    }(std::make_index_sequence<out.size() / Loaded::size>{});
#pragma unroll
    for (unsigned i = 0; i < out.size(); ++i) {
        out[i] = loaded[i / Loaded::size][i % Loaded::size];
    }
    return out;
}

/**
 * @brief Normalize and rotate a query or key of a new token, see RmsNormalizeAndRotate, and round it to In
 */
template <typename In>
__device__ RowPart<In> normalize_and_rotate(RowPart<In> x, const RowPart<In> &weight, const RowPart<In> &cos,
                                            const RowPart<In> &sin, const float eps) {
    constexpr unsigned group_size = ROW_THREADS<In>;
    const bool first_half = threadIdx.x % group_size < group_size / 2;
    float sum = 0;
#pragma unroll
    for (const float element : x) {
        sum += element * element;
    }
    // Dividing each element took a third of the time that attention needs for a new token without earlier ones
    constexpr float inverse_n = 1 / static_cast<float>(lofi::ATTENTION_HEAD_SIZE);
    const float inverse_size = 1 / sqrtf(sum_of_lanes<group_size>(sum) * inverse_n + eps);
#pragma unroll
    for (unsigned i = 0; i < x.size(); ++i) {
        const float normed = x[i] * inverse_size * weight[i];
        const float other = __shfl_xor_sync(group_mask<group_size>(), normed, group_size / 2); // In the other half
        const float rotated = first_half ? normed * cos[i] - other * sin[i] : normed * cos[i] + other * sin[i];
        x[i] = static_cast<float>(static_cast<In>(rotated));
    }
    return x;
}

/**
 * @brief Add up what several threads or blocks have collected with softmax, each relative to its own largest score
 *
 * @param max, sum, value Functions of the number of the part
 * @param use_total Called with the largest score of all, and the sum relative to it
 * @return The sum of the values, also relative to it
 */
__device__ float combine_shares(const size_t num_parts, const auto max, const auto sum, const auto value,
                                const auto use_total) {
    float largest = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < num_parts; ++i) {
        largest = fmaxf(largest, max(i));
    }
    float total = 0;
    float out = 0;
    for (size_t i = 0; i < num_parts; ++i) {
        // A part without any keys has -infinity as its largest score. If all are like that, this must not become NaN.
        const float scale = max(i) == largest ? 1 : expf(max(i) - largest);
        total += scale * sum(i);
        out += scale * value(i);
    }
    use_total(largest, total);
    return out;
}

/**
 * @brief Attention for the next token of each text: compare its queries with all keys so far, and collect the values.
 *        Also puts its own keys and values into the cache.
 *
 * Like in dot_product(), reading takes almost all of the time. This reads each key and each value once, for
 * ATTENTION_QUERIES queries that share them, and doesn't store the scores. Every block normalizes and rotates its
 * queries itself, while the first keys are on their way.
 *
 * A group of threads reads a key together, which is half of a warp with BF16. For softmax, it would need the largest
 * score before the first exp(). Instead, it uses the largest one so far, and scales what it already has when there is a
 * larger one.
 *
 * The indexes have 32 bits to save registers. With more than 128 in each thread, a core only has room for one block.
 *
 * @param out The results, if parts is nullptr. Then there has to be one part for each query.
 * @param parts For each query num_parts parts, each from one block. combine_attention() adds them up.
 */
template <typename In>
__device__ void attention_parts(In *out, AttentionPart<float> *parts, const lofi::NewTokens<float, In> &token,
                                const unsigned num_parts, IndexError *error) {
    using Loaded = Neighbors<In>;
    constexpr unsigned n = lofi::ATTENTION_HEAD_SIZE;
    constexpr unsigned num_queries = lofi::ATTENTION_QUERIES;
    constexpr unsigned group_size = ROW_THREADS<In>;
    constexpr unsigned warp_groups = 32 / group_size;
    constexpr unsigned num_loads = 4; // Of keys, and as many of values, before the first one is used

    const unsigned queries_per_key = token.heads / token.key_value_heads;
    const unsigned part = blockIdx.x % num_parts;
    const unsigned first_query = blockIdx.x / num_parts * num_queries;
    const unsigned head = first_query / queries_per_key; // Of all texts
    const unsigned text = first_query / static_cast<unsigned>(token.heads);
    constexpr unsigned num_groups = THREADS_PER_BLOCK / group_size;
    const unsigned group = threadIdx.x / group_size;
    const unsigned first_element = threadIdx.x % group_size * Loaded::size;
    const size_t position = token.position[text];
    const size_t place = token.place[text];
    const unsigned num_earlier = place < token.num_places ? min(position, token.context_size) : 0;
    const size_t cached_head = place * token.key_value_heads + head % static_cast<unsigned>(token.key_value_heads);
    const size_t first_cached = cached_head * token.context_size * n + first_element;
    In *const keys = token.cached_keys + first_cached;
    In *const values = token.cached_values + first_cached;

    // The small things first, because they would have to wait behind the keys and values
    const auto cos = load_part<In>(token.cos + text * (n / 2) + first_element % (n / 2));
    const auto sin = load_part<In>(token.sin + text * (n / 2) + first_element % (n / 2));
    const auto query_weight = load_part<In>(token.query_weight + first_element);
    const float *const first_new_query = token.queries + text * token.query_distance +
                                         first_query % static_cast<unsigned>(token.heads) * n + first_element;
    const auto new_queries = [&]<unsigned... Q>(std::integer_sequence<unsigned, Q...>) {
        return std::array{load_part<In>(first_new_query + Q * n)...};
    }(std::make_integer_sequence<unsigned, num_queries>{});

    // The groups of a warp take neighboring keys, and a warp num_loads times as many before the next warp
    const unsigned warp = group / warp_groups;
    constexpr unsigned num_warps = num_groups / warp_groups;
    constexpr unsigned warp_keys = num_loads * warp_groups;
    const auto load = [&](const In *from, const unsigned key) {
        return [&]<unsigned... I>(std::integer_sequence<unsigned, I...>) {
            return std::array{Loaded(from + (key + I * warp_groups) * n, key + I * warp_groups < num_earlier)...};
        }(std::make_integer_sequence<unsigned, num_loads>{});
    };
    unsigned key = (part * num_warps + warp) * warp_keys + group % warp_groups;
    auto loaded_keys = load(keys, key);
    auto loaded_values = load(values, key);

    static_assert(n == 128);
    constexpr float inverse_root = 0.08838834764831845f; // 1 / sqrt(n)
    float query[num_queries][Loaded::size];
    float collected[num_queries][Loaded::size];
    float largest[num_queries];
    float sum[num_queries];
#pragma unroll
    for (unsigned q = 0; q < num_queries; ++q) {
        const auto rotated = normalize_and_rotate<In>(new_queries[q], query_weight, cos, sin, token.eps);
        largest[q] = -std::numeric_limits<float>::infinity();
        sum[q] = 0;
#pragma unroll
        for (unsigned i = 0; i < Loaded::size; ++i) {
            query[q][i] = rotated[i] * inverse_root;
            collected[q][i] = 0;
        }
    }

    // Compare the queries with Count keys, and collect the values of those that exist
    const auto collect = [&]<size_t Count>(const auto &some_keys, const auto &some_values,
                                           const std::array<bool, Count> &exists) {
#pragma unroll
        for (unsigned q = 0; q < num_queries; ++q) {
            float scores[Count];
            float new_largest = largest[q];
#pragma unroll
            for (unsigned k = 0; k < Count; ++k) {
                float score = 0;
#pragma unroll
                for (unsigned i = 0; i < Loaded::size; ++i) {
                    score += some_keys[k][i] * query[q][i];
                }
                score = sum_of_lanes<group_size>(score);
                scores[k] = exists[k] ? score : -std::numeric_limits<float>::infinity();
                new_largest = fmaxf(new_largest, scores[k]);
            }
            const float scale = expf(largest[q] - new_largest);
            largest[q] = new_largest;
            sum[q] *= scale;
#pragma unroll
            for (unsigned i = 0; i < Loaded::size; ++i) {
                collected[q][i] *= scale;
            }
#pragma unroll
            for (unsigned k = 0; k < Count; ++k) {
                const float share = expf(scores[k] - new_largest);
                sum[q] += share;
#pragma unroll
                for (unsigned i = 0; i < Loaded::size; ++i) {
                    collected[q][i] += share * some_values[k][i];
                }
            }
        }
    };

    // The new token itself, for a single group
    if (part == 0 && group == 0) {
        const size_t from =
            text * token.key_value_distance + head % static_cast<unsigned>(token.key_value_heads) * n + first_element;
        const std::array<RowPart<In>, 1> new_key = {normalize_and_rotate<In>(
            load_part<In>(token.keys + from), load_part<In>(token.key_weight + first_element), cos, sin, token.eps)};
        std::array<RowPart<In>, 1> new_value = {load_part<In>(token.values + from)};
#pragma unroll
        for (float &element : new_value[0]) {
            element = static_cast<float>(static_cast<In>(element));
        }
        collect(new_key, new_value, std::array{true});
        if (first_query % queries_per_key == 0) {
            with_selected(place, token.num_places, 0, error, [&](ssize_t) {
                with_selected(position, token.context_size, n, error, [&](const ssize_t cached) {
#pragma unroll
                    for (unsigned i = 0; i < Loaded::size; ++i) {
                        keys[cached + i] = static_cast<In>(new_key[0][i]);
                        values[cached + i] = static_cast<In>(new_value[0][i]);
                    }
                });
            });
        }
    }

    // The tokens before it
    while (key < num_earlier) {
        const auto exists = [&]<unsigned... I>(std::integer_sequence<unsigned, I...>) {
            return std::array{key + I * warp_groups < num_earlier...};
        }(std::make_integer_sequence<unsigned, num_loads>{});
        collect(loaded_keys, loaded_values, exists);
        key += num_parts * num_warps * warp_keys;
        loaded_keys = load(keys, key);
        loaded_values = load(values, key);
    }

    // Combine the groups of this block: first the largest score, then each group scales what it has. The loops are
    // unrolled, so that a thread asks for all numbers before it waits for the first one.
    __shared__ float all_largest[num_queries][num_groups];
    __shared__ float all_sums[num_queries][num_groups];
    __shared__ float all_collected[num_queries][num_groups][n];
    if (first_element == 0) {
#pragma unroll
        for (unsigned q = 0; q < num_queries; ++q) {
            all_largest[q][group] = largest[q];
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned q = 0; q < num_queries; ++q) {
        float max = -std::numeric_limits<float>::infinity();
#pragma unroll
        for (unsigned i = 0; i < num_groups; ++i) {
            max = fmaxf(max, all_largest[q][i]);
        }
        // If no group has any keys, this must not become NaN
        const float scale = largest[q] == max ? 1 : expf(largest[q] - max);
        largest[q] = max;
        if (first_element == 0) {
            all_sums[q][group] = scale * sum[q];
        }
#pragma unroll
        for (unsigned i = 0; i < Loaded::size; ++i) {
            all_collected[q][group][first_element + i] = scale * collected[q][i];
        }
    }
    __syncthreads();
    // Now each thread has one element of one query
    static_assert(num_queries * n == THREADS_PER_BLOCK);
    const unsigned q = threadIdx.x / n;
    const unsigned element = threadIdx.x % n;
    float total = 0;
    float value = 0;
#pragma unroll
    for (unsigned i = 0; i < num_groups; ++i) {
        total += all_sums[q][i];
        value += all_collected[q][i][element];
    }
    if (parts == nullptr) {
        out[(first_query + q) * n + element] = static_cast<In>(value / total);
        return;
    }
    AttentionPart<float> &result = parts[(first_query + q) * num_parts + part];
    result.values[element] = value;
    if (element == 0) {
        result.max = largest[q];
        result.sum = total;
    }
}

/**
 * @brief The same as TensorCore for float, which tensor cores can't multiply
 */
struct FloatCore {
    static constexpr size_t size = TensorCore::size;

    struct Rows {
        float x[2][size];
    };
    struct Columns {
        float x[4][size];
    };

    float sums[2][4] = {}; //< The same elements as in TensorCore

    /**
     * @brief Read neighbors, four with each instruction, because threads often need rows that start in the same bank
     */
    static __device__ void load_row(float (&out)[size], const float *first) {
#pragma unroll
        for (unsigned k = 0; k < size; k += 4) {
            const float4 four = *reinterpret_cast<const float4 *>(first + k);
            out[k] = four.x;
            out[k + 1] = four.y;
            out[k + 2] = four.z;
            out[k + 3] = four.w;
        }
    }

    template <bool Transposed>
        requires(!Transposed)
    static __device__ Rows load_a(const float *first, const size_t stride) {
        const unsigned row = threadIdx.x % 32 / 4;
        Rows out;
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            load_row(out.x[i], first + (row + i * 8) * stride);
        }
        return out;
    }

    template <bool Transposed>
    static __device__ Columns load_b(const float *first, const size_t stride) {
        const unsigned column = threadIdx.x % 4 * 2;
        Columns out;
#pragma unroll
        for (unsigned i = 0; i < 4; i += 2) {
            const unsigned position = column + i / 2 * 8;
            if constexpr (Transposed) {
                load_row(out.x[i], first + position * stride);
                load_row(out.x[i + 1], first + (position + 1) * stride);
            } else {
#pragma unroll
                for (unsigned k = 0; k < size; ++k) {
                    const float2 two = *reinterpret_cast<const float2 *>(first + k * stride + position);
                    out.x[i][k] = two.x;
                    out.x[i + 1][k] = two.y;
                }
            }
        }
        return out;
    }

    __device__ void add_product(const Rows &a, const Columns &b) {
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
#pragma unroll
                for (unsigned k = 0; k < size; ++k) {
                    sums[half][i] += a.x[i / 2][k] * b.x[half * 2 + i % 2][k];
                }
            }
        }
    }
};

/**
 * @brief Call func with each element of a product that this thread has, and its row and column
 */
template <typename Core>
__device__ void for_each_sum(Core &core, const auto func) {
    const unsigned lane = threadIdx.x % 32;
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            func(core.sums[half][i], lane / 4 + i / 2 * 8, lane % 4 * 2 + i % 2 + half * 8);
        }
    }
}

/**
 * @brief Some rows of a cache, on their way to shared memory. A block of threads reads them together.
 */
template <typename In, size_t Rows>
class CachedRows {
    using Loaded = Neighbors<In>;
    static constexpr unsigned per_row = lofi::ATTENTION_HEAD_SIZE / Loaded::size;
    static constexpr unsigned count = Rows * per_row / lofi::ATTENTION_GROUP_THREADS;

    std::array<Loaded, count> loaded_;

    template <unsigned... I>
    __device__ CachedRows(const In *first, const unsigned row, const unsigned num_rows,
                          std::integer_sequence<unsigned, I...>)
        : loaded_{
              Loaded(first + (size_t{row} * per_row + threadIdx.x + I * lofi::ATTENTION_GROUP_THREADS) * Loaded::size,
                     row + (threadIdx.x + I * lofi::ATTENTION_GROUP_THREADS) / per_row < num_rows)...} {}

  public:
    /**
     * @param row The first one. Those that aren't before num_rows are 0.
     */
    __device__ CachedRows(const In *first, const unsigned row, const unsigned num_rows)
        : CachedRows(first, row, num_rows, std::make_integer_sequence<unsigned, count>{}) {}

    template <typename Buffer>
    __device__ void store(Buffer &buffer) const {
#pragma unroll
        for (unsigned i = 0; i < count; ++i) {
            const unsigned position = threadIdx.x + i * lofi::ATTENTION_GROUP_THREADS;
            *reinterpret_cast<uint4 *>(&buffer[position / per_row, position % per_row * Loaded::size]) =
                loaded_[i].words;
        }
    }
};

/**
 * @brief Normalize and rotate the keys of new tokens, and put them into the cache, with the values
 */
template <typename In>
__device__ void store_in_cache(const lofi::NewTokens<float, In> &token, const size_t first_token,
                               const size_t num_tokens, IndexError *error) {
    using Loaded = Neighbors<In>;
    constexpr unsigned n = lofi::ATTENTION_HEAD_SIZE;
    const size_t row = (size_t{blockIdx.x} * blockDim.x + threadIdx.x) / ROW_THREADS<In>;
    const unsigned first_element = threadIdx.x % ROW_THREADS<In> * Loaded::size;
    if (row >= num_tokens * token.key_value_heads) {
        return;
    }
    const size_t i = first_token + row / token.key_value_heads;
    const size_t head = row % token.key_value_heads;
    const size_t from = i * token.key_value_distance + head * n + first_element;
    const size_t rotation = i * (n / 2) + first_element % (n / 2);
    const auto value = load_part<In>(token.values + from);
    const auto key =
        normalize_and_rotate<In>(load_part<In>(token.keys + from), load_part<In>(token.key_weight + first_element),
                                 load_part<In>(token.cos + rotation), load_part<In>(token.sin + rotation), token.eps);
    const auto write = [](In *to, const RowPart<In> &x) {
        alignas(16) In rounded[Loaded::size];
#pragma unroll
        for (unsigned k = 0; k < Loaded::size; ++k) {
            rounded[k] = static_cast<In>(x[k]);
        }
        *reinterpret_cast<uint4 *>(to) = *reinterpret_cast<const uint4 *>(rounded);
    };
    with_selected(token.place[i], token.num_places, token.key_value_heads, error, [&](const ssize_t place) {
        with_selected(token.position[i], token.context_size, n, error, [&](const ssize_t position) {
            const size_t to = (place + head) * token.context_size * n + position + first_element;
            write(token.cached_keys + to, key);
            write(token.cached_values + to, value);
        });
    });
}

/**
 * @brief The shared memory of a block, see attention_of_group(). The compiler allows 48 KB, which float needs
 * completely.
 */
template <typename In>
struct AttentionBuffers {
    static constexpr unsigned n = lofi::ATTENTION_HEAD_SIZE;
    static constexpr unsigned num_queries = lofi::ATTENTION_GROUP * lofi::ATTENTION_QUERIES;
    static constexpr unsigned num_keys = 128 / sizeof(In); // At once

    template <typename T, size_t Rows, size_t Columns>
    using Buffer = TileBuffer<T, Rows, Columns, std::is_same_v<In, bf16> ? 8 : 0>; // With padding, see TileBuffer

    struct Softmax {
        union {
            Buffer<float, num_queries, num_keys> scores;
            Buffer<In, num_queries, num_keys> shares;
        };
        float scale[num_queries];
    };

    Buffer<In, num_queries, n> queries;
    Buffer<In, num_keys, n> values;
    union {
        Buffer<In, num_keys, n> keys;
        Softmax softmax; // Replaces the keys after they were used
    };
};

/**
 * @brief Attention for some neighboring tokens of a text, whose keys and values are already in the cache
 *
 * A block computes ATTENTION_GROUP tokens, for ATTENTION_QUERIES heads that share keys. It goes through the keys and
 * values in tiles, and multiplies them with tensor cores if they have 16 bits. The scores stay in shared memory. Like
 * in attention_parts(), softmax is relative to the largest score so far.
 *
 * Neighboring blocks have the same keys, so that they find them in the cache of the GPU.
 */
template <typename In>
__device__ void attention_of_group(In *out, const lofi::NewTokens<float, In> &token, const size_t num_groups) {
    using Buffers = AttentionBuffers<In>;
    using Core = std::conditional_t<std::is_same_v<In, bf16>, TensorCore, FloatCore>;
    using KeyRows = CachedRows<In, Buffers::num_keys>;
    constexpr unsigned n = Buffers::n;
    constexpr unsigned size = Core::size;
    constexpr unsigned num_queries = Buffers::num_queries;
    constexpr unsigned tile_keys = Buffers::num_keys;
    constexpr unsigned group_size = lofi::ATTENTION_GROUP;
    constexpr unsigned threads = lofi::ATTENTION_GROUP_THREADS;
    static_assert(lofi::ATTENTION_GROUP_THREADS == 128 && group_size == size && num_queries == 2 * size);

    const size_t group = blockIdx.x % num_groups;
    const size_t first_head = blockIdx.x / num_groups * lofi::ATTENTION_QUERIES;
    const size_t key_head = first_head / (token.heads / token.key_value_heads);
    const size_t first_token = token.groups[group];
    const unsigned num_tokens = token.groups[group + 1] - first_token;
    const size_t position = token.position[first_token];
    const size_t place = token.place[first_token];
    const unsigned num_keys = place < token.num_places ? min(position + num_tokens, token.context_size) : 0;
    const size_t first_cached = (place * token.key_value_heads + key_head) * token.context_size * n;
    const unsigned warp = threadIdx.x / 32;
    constexpr float inverse_root = 0.08838834764831845f; // 1 / sqrt(n)
    static_assert(n == 128);
    // If there are fewer tokens, the last one is there several times
    const auto token_of = [&](const unsigned query) { return min(query % group_size, num_tokens - 1); };

    // They are on their way while this block prepares the queries
    KeyRows loaded_keys(token.cached_keys + first_cached, 0, num_keys);
    KeyRows loaded_values(token.cached_values + first_cached, 0, num_keys);
    __shared__ Buffers buffers;
    {
        constexpr unsigned row_threads = ROW_THREADS<In>;
        constexpr unsigned rows_at_once = threads / row_threads;
        constexpr unsigned num_rows = num_queries / rows_at_once; // For each thread
        const unsigned first_element = threadIdx.x % row_threads * Neighbors<In>::size;
        const auto query_of = [&](const unsigned i) { return i * rows_at_once + threadIdx.x / row_threads; };
        // Ask for all of them before using the first one
        RowPart<In> rows[num_rows];
        RowPart<In> cos[num_rows];
        RowPart<In> sin[num_rows];
        const auto weight = load_part<In>(token.query_weight + first_element);
#pragma unroll
        for (unsigned i = 0; i < num_rows; ++i) {
            const size_t row = first_token + token_of(query_of(i));
            const size_t head = first_head + query_of(i) / group_size;
            const size_t rotation = row * (n / 2) + first_element % (n / 2);
            rows[i] = load_part<In>(token.queries + row * token.query_distance + head * n + first_element);
            cos[i] = load_part<In>(token.cos + rotation);
            sin[i] = load_part<In>(token.sin + rotation);
        }
#pragma unroll
        for (unsigned i = 0; i < num_rows; ++i) {
            const auto rotated = normalize_and_rotate<In>(rows[i], weight, cos[i], sin[i], token.eps);
#pragma unroll
            for (unsigned k = 0; k < rotated.size(); ++k) {
                buffers.queries[query_of(i), first_element + k] = static_cast<In>(rotated[k]);
            }
        }
    }

    // For softmax, four threads share a query
    const unsigned query = threadIdx.x / 4;
    const unsigned last_key = position + token_of(query);
    const auto combine = [](float x, const auto func) {
        x = func(x, __shfl_xor_sync(~0u, x, 1));
        return func(x, __shfl_xor_sync(~0u, x, 2));
    };
    float largest = -std::numeric_limits<float>::infinity();
    float sum = 0;        // Of the shares that this thread has seen
    Core collected[2][2]; // Each warp has 32 columns of the values, for all queries

    for (unsigned key = 0; key < num_keys; key += tile_keys) {
        __syncthreads(); // Nobody needs the last tile anymore
        loaded_keys.store(buffers.keys);
        loaded_values.store(buffers.values);
        __syncthreads();
        // The next tile is on its way while this one is used
        loaded_keys = KeyRows(token.cached_keys + first_cached, key + tile_keys, num_keys);
        loaded_values = KeyRows(token.cached_values + first_cached, key + tile_keys, num_keys);

        // Two warps have the queries of one head each, for the first half of the keys, and two for the second half
        constexpr unsigned warp_products = tile_keys / 2 / size;
        const unsigned first_query = warp % 2 * size;
        const unsigned first_key = warp / 2 * (tile_keys / 2);
        Core scores[warp_products];
#pragma unroll
        for (unsigned k = 0; k < n; k += size) {
            const auto a = Core::template load_a<false>(&buffers.queries[first_query, k], buffers.queries.stride);
#pragma unroll
            for (unsigned j = 0; j < warp_products; ++j) {
                scores[j].add_product(
                    a, Core::template load_b<true>(&buffers.keys[first_key + j * size, k], buffers.keys.stride));
            }
        }
        __syncthreads(); // The scores replace the keys
#pragma unroll
        for (unsigned j = 0; j < warp_products; ++j) {
            for_each_sum(scores[j], [&](const float score, const unsigned row, const unsigned column) {
                buffers.softmax.scores[first_query + row, first_key + j * size + column] = score * inverse_root;
            });
        }
        __syncthreads();

        constexpr unsigned thread_keys = tile_keys / 4;
        const unsigned own_keys = threadIdx.x % 4 * thread_keys;
        float own_scores[thread_keys];
        float new_largest = largest;
#pragma unroll
        for (unsigned i = 0; i < thread_keys; ++i) {
            own_scores[i] = key + own_keys + i <= last_key ? buffers.softmax.scores[query, own_keys + i]
                                                           : -std::numeric_limits<float>::infinity();
            new_largest = fmaxf(new_largest, own_scores[i]);
        }
        new_largest = combine(new_largest, [](const float x, const float y) { return fmaxf(x, y); });
        const float scale = expf(largest - new_largest);
        largest = new_largest;
        sum *= scale;
        __syncthreads(); // The shares replace the scores
        buffers.softmax.scale[query] = scale;
#pragma unroll
        for (unsigned i = 0; i < thread_keys; ++i) {
            const In share = static_cast<In>(expf(own_scores[i] - new_largest));
            buffers.softmax.shares[query, own_keys + i] = share;
            sum += static_cast<float>(share);
        }
        __syncthreads();

#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                for_each_sum(collected[i][j], [&](float &value, const unsigned row, unsigned) {
                    value *= buffers.softmax.scale[i * size + row];
                });
            }
        }
#pragma unroll
        for (unsigned k = 0; k < tile_keys; k += size) {
            const auto left = Core::template load_b<false>(&buffers.values[k, warp * 32], buffers.values.stride);
            const auto right =
                Core::template load_b<false>(&buffers.values[k, warp * 32 + size], buffers.values.stride);
#pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                const auto a =
                    Core::template load_a<false>(&buffers.softmax.shares[i * size, k], buffers.softmax.shares.stride);
                collected[i][0].add_product(a, left);
                collected[i][1].add_product(a, right);
            }
        }
    }

    __syncthreads();
    buffers.softmax.scale[query] = 1 / combine(sum, [](const float x, const float y) { return x + y; });
    __syncthreads();
    // Through shared memory, so that each thread writes 16 bytes at once
    auto &results = buffers.queries;
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            for_each_sum(collected[i][j], [&](const float value, const unsigned row, const unsigned column) {
                results[i * size + row, warp * 32 + j * size + column] =
                    static_cast<In>(value * buffers.softmax.scale[i * size + row]);
            });
        }
    }
    __syncthreads();
    constexpr unsigned neighbors = Neighbors<In>::size;
#pragma unroll
    for (unsigned i = threadIdx.x; i < num_queries * n / neighbors; i += lofi::ATTENTION_GROUP_THREADS) {
        const unsigned row = i * neighbors / n;
        const unsigned element = i * neighbors % n;
        if (row % group_size < num_tokens) {
            In *const to =
                out + ((first_token + row % group_size) * token.heads + first_head + row / group_size) * n + element;
            *reinterpret_cast<uint4 *>(to) = *reinterpret_cast<const uint4 *>(&results[row, element]);
        }
    }
}

/**
 * @brief The values that the queries have collected from all keys, with the parts of attention_parts()
 */
template <typename In>
__device__ void combine_attention(In *out, const AttentionPart<float> *parts, const size_t num_parts,
                                  const size_t num_queries) {
    const size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const size_t query = i / lofi::ATTENTION_HEAD_SIZE;
    const size_t element = i % lofi::ATTENTION_HEAD_SIZE;
    if (query < num_queries) {
        parts += query * num_parts;
        float total = 0;
        const float collected = combine_shares(
            num_parts, [&](const size_t part) { return parts[part].max; },
            [&](const size_t part) { return parts[part].sum; },
            [&](const size_t part) { return parts[part].values[element]; },
            [&](const float, const float sum) { total = sum; });
        out[i] = static_cast<In>(collected / total);
    }
}

// One input
#define KERNEL_1(NAME, T, FORMULA)                                                                                     \
    __global__ void NAME##_##T(TensorView<T> out, TensorView<const T> x, FORMULA func) { elementwise(func, out, x); }

// Two inputs
#define KERNEL_2(NAME, T, FORMULA)                                                                                     \
    __global__ void NAME##_##T(TensorView<T> out, TensorView<const T> x, TensorView<const T> y, FORMULA func) {        \
        elementwise(func, out, x, y);                                                                                  \
    }

// Formulas for a row, with 2, 3 or 4 arrays
#define ROW_KERNEL_2(NAME, T, FORMULA)                                                                                 \
    __global__ void NAME##_##T(TensorRows<T> a, TensorRows<T> b, size_t n, unsigned team_size, FORMULA func) {         \
        compute_rows(func, n, team_size, a, b);                                                                        \
    }
#define ROW_KERNEL_3(NAME, T, FORMULA)                                                                                 \
    __global__ void NAME##_##T(TensorRows<T> a, TensorRows<T> b, TensorRows<T> c, size_t n, unsigned team_size,        \
                               FORMULA func) {                                                                         \
        compute_rows(func, n, team_size, a, b, c);                                                                     \
    }
#define ROW_KERNEL_4(NAME, T, FORMULA)                                                                                 \
    __global__ void NAME##_##T(TensorRows<T> a, TensorRows<T> b, TensorRows<T> c, TensorRows<T> d, size_t n,           \
                               unsigned team_size, FORMULA func) {                                                     \
        compute_rows(func, n, team_size, a, b, c, d);                                                                  \
    }

// Several operations at once, see lofi/fused.hpp. The result has the type TO.
#define SILU_MULTIPLY_KERNEL(NAME, T, TO)                                                                              \
    __global__ void NAME##_##T(TensorView<TO> out, TensorView<const T> x, TensorView<const T> y,                       \
                               lofi::SiluMultiply func) {                                                              \
        elementwise(func, out, x, y);                                                                                  \
    }
#define RMS_NORMALIZE_KERNEL(NAME, T, TO)                                                                              \
    __global__ void NAME##_##T(TensorRows<TO> out, TensorRows<T> x, TensorRows<T> weight, size_t n,                    \
                               unsigned team_size, lofi::RmsNormalize<T> func) {                                       \
        compute_rows(func, n, team_size, out, x, weight);                                                              \
    }
#define RMS_NORMALIZE_AND_ROTATE_KERNEL(NAME, T, TO)                                                                   \
    __global__ void NAME##_##T(TensorRows<TO> out, TensorRows<T> x, TensorRows<T> weight, TensorRows<T> cos,           \
                               TensorRows<T> sin, size_t n, unsigned team_size, lofi::RmsNormalizeAndRotate<T> func) { \
        compute_rows(func, n, team_size, out, x, weight, cos, sin);                                                    \
    }
#define MASKED_SOFTMAX_KERNEL(NAME, T, TO)                                                                             \
    __global__ void NAME##_##T(TensorRows<TO> out, TensorRows<T> x, TensorRows<T> mask, size_t n, unsigned team_size,  \
                               lofi::MaskedSoftmax<T> func) {                                                          \
        compute_rows(func, n, team_size, out, x, mask);                                                                \
    }

// Products of matrices with one vector
#define GATED_MULTIPLY_KERNEL(NAME, T, TO, ROW)                                                                        \
    __global__ void NAME##_##T(lofi::MatrixTimesVector<TO, bf16> gate, lofi::MatrixTimesVector<TO, bf16> y, ROW x,     \
                               size_t n) {                                                                             \
        gated_multiply_with_vector<T>(gate, y, x, n);                                                                  \
    }

// Products with tensor cores, for inputs with the element type IN. The others are the numbers of a MatmulConfig.
#define MATMUL_KERNEL(NAME, T, IN, ...)                                                                                \
    __global__ void NAME##_##T(MatrixView<T> out, MatrixView<const IN> a, MatrixView<const IN> b,                      \
                               unsigned group_rows) {                                                                  \
        matmul<MatmulConfig{__VA_ARGS__}>(out, a, b, group_rows);                                                      \
    }

// For all types, also for BF16, which only matrices and their gradients need
#define BASIC_KERNELS(T)                                                                                               \
    __global__ void accumulate_float_##T(TensorView<T> y, TensorView<const float> x) { accumulate(y, x); }             \
    __global__ void accumulate_double_##T(TensorView<T> y, TensorView<const double> x) { accumulate(y, x); }           \
    __global__ void accumulate_bf16_##T(TensorView<T> y, TensorView<const bf16> x) { accumulate(y, x); }               \
    __global__ void sum_##T(TensorView<T> out, TensorView<const T> first, TensorView<const T> part, size_t part_size,  \
                            size_t n, ssize_t stride, unsigned team_size) {                                            \
        sum(out, first, part, part_size, n, stride, team_size);                                                        \
    }                                                                                                                  \
    __global__ void gather_##T(TensorView<T> out, TensorView<const T> first, TensorView<const size_t> index, size_t n, \
                               ssize_t stride, IndexError *error) {                                                    \
        gather(out, first, index, n, stride, error);                                                                   \
    }                                                                                                                  \
    __global__ void index_copy_##T(TensorView<T> first, TensorView<const T> y, TensorView<const size_t> index,         \
                                   size_t n, ssize_t stride, IndexError *error) {                                      \
        index_copy(first, y, index, n, stride, error);                                                                 \
    }                                                                                                                  \
    __global__ void fill_##T(TensorView<T> y, T value) { fill(y, value); }                                             \
    __global__ void to_float_##T(TensorView<float> out, TensorView<const T> x) { convert(out, x); }                    \
    __global__ void to_double_##T(TensorView<double> out, TensorView<const T> x) { convert(out, x); }                  \
    __global__ void to_bf16_##T(TensorView<bf16> out, TensorView<const T> x) { convert(out, x); }                      \
    KERNEL_1(copy, T, lofi::Copy)

#define KERNELS(T)                                                                                                     \
    BASIC_KERNELS(T)                                                                                                   \
    __global__ void argmax_##T(TensorView<size_t> out, TensorView<const T> first, size_t n, ssize_t stride,            \
                               unsigned team_size) {                                                                   \
        argmax(out, first, n, stride, team_size);                                                                      \
    }                                                                                                                  \
    __global__ void max_of_parts_##T(MaxElement<T> *out, TensorView<const T> first, size_t n, ssize_t stride,          \
                                     size_t num_parts, size_t part_size) {                                             \
        max_of_parts(out, first, n, stride, num_parts, part_size);                                                     \
    }                                                                                                                  \
    __global__ void argmax_of_parts_##T(TensorView<size_t> out, const MaxElement<T> *parts, size_t num_parts) {        \
        argmax_of_parts(out, parts, num_parts);                                                                        \
    }                                                                                                                  \
    __global__ void scatter_add_##T(TensorView<T> first, TensorView<const T> g, TensorView<const size_t> index,        \
                                    size_t n, ssize_t stride, IndexError *error) {                                     \
        scatter_add(first, g, index, n, stride, error);                                                                \
    }                                                                                                                  \
    __global__ void adam_step_##T(TensorView<T> parameter, TensorView<T> mean, TensorView<T> square,                   \
                                  TensorView<T> grad, lofi::AdamStep<T> func) {                                        \
        update(func, parameter, mean, square, grad);                                                                   \
    }                                                                                                                  \
    __global__ void rotate_##T(TensorView<T> out_x, TensorView<T> out_y, TensorView<T> x, TensorView<T> y,             \
                               TensorView<T> cos, TensorView<T> sin, lofi::Rotate func) {                              \
        update(func, out_x, out_y, x, y, cos, sin);                                                                    \
    }                                                                                                                  \
    __global__ void multiply_with_vector_##T(lofi::MatrixTimesVector<T, bf16> a, lofi::MatrixTimesVector<T, bf16> b,   \
                                             lofi::MatrixTimesVector<T, bf16> c, const bf16 *x, size_t n) {            \
        multiply_with_vector(a, b, c, x, n);                                                                           \
    }                                                                                                                  \
    GATED_MULTIPLY_KERNEL(gated_multiply_with_vector, T, T, const bf16 *)                                              \
    GATED_MULTIPLY_KERNEL(gated_multiply_with_vector_to_bf16, T, bf16, const bf16 *)                                   \
    MATMUL_KERNEL(matmul_bf16, T, T, lofi::SMALL_MATMUL_TILES, false)                                                  \
    MATMUL_KERNEL(aligned_matmul_bf16, T, T, lofi::SMALL_MATMUL_TILES, true)                                           \
    MATMUL_KERNEL(large_matmul_bf16, T, T, lofi::LARGE_MATMUL_TILES, true)                                             \
    MATMUL_KERNEL(matmul_of_bf16, T, bf16, lofi::SMALL_MATMUL_TILES, false)                                            \
    MATMUL_KERNEL(aligned_matmul_of_bf16, T, bf16, lofi::SMALL_MATMUL_TILES, true)                                     \
    MATMUL_KERNEL(large_matmul_of_bf16, T, bf16, lofi::LARGE_MATMUL_TILES, true)                                       \
    MATMUL_KERNEL(aligned_matmul_of_transposed_a, T, bf16, lofi::SMALL_MATMUL_TILES, true, true, false)                \
    MATMUL_KERNEL(large_matmul_of_transposed_a, T, bf16, lofi::LARGE_MATMUL_TILES, true, true, false)                  \
    MATMUL_KERNEL(aligned_matmul_of_transposed_b, T, bf16, lofi::SMALL_MATMUL_TILES, true, false, true)                \
    MATMUL_KERNEL(large_matmul_of_transposed_b, T, bf16, lofi::LARGE_MATMUL_TILES, true, false, true)                  \
    KERNEL_1(add_number, T, lofi::AddNumber<T>)                                                                        \
    KERNEL_1(multiply_number, T, lofi::MultiplyNumber<T>)                                                              \
    KERNEL_1(divide_number, T, lofi::DivideNumber<T>)                                                                  \
    KERNEL_1(number_subtract, T, lofi::NumberSubtract<T>)                                                              \
    KERNEL_1(number_divide, T, lofi::NumberDivide<T>)                                                                  \
    KERNEL_1(pow, T, lofi::Pow<T>)                                                                                     \
    KERNEL_1(exp, T, lofi::Exp)                                                                                        \
    KERNEL_1(log, T, lofi::Log)                                                                                        \
    KERNEL_1(tanh, T, lofi::Tanh)                                                                                      \
    KERNEL_1(erf, T, lofi::Erf)                                                                                        \
    KERNEL_1(gelu, T, lofi::Gelu)                                                                                      \
    KERNEL_1(silu, T, lofi::Silu)                                                                                      \
    KERNEL_2(add, T, lofi::Add)                                                                                        \
    KERNEL_2(subtract, T, lofi::Subtract)                                                                              \
    KERNEL_2(multiply, T, lofi::Multiply)                                                                              \
    KERNEL_2(divide, T, lofi::Divide)                                                                                  \
    KERNEL_2(gelu_gradient, T, lofi::GeluGradient)                                                                     \
    KERNEL_2(silu_gradient, T, lofi::SiluGradient)                                                                     \
    ROW_KERNEL_2(softmax, T, lofi::Softmax)                                                                            \
    ROW_KERNEL_3(softmax_gradient, T, lofi::SoftmaxGradient)                                                           \
    ROW_KERNEL_2(log_softmax, T, lofi::LogSoftmax)                                                                     \
    ROW_KERNEL_3(log_softmax_gradient, T, lofi::LogSoftmaxGradient)                                                    \
    SILU_MULTIPLY_KERNEL(silu_multiply, T, T)                                                                          \
    SILU_MULTIPLY_KERNEL(silu_multiply_to_bf16, T, bf16)                                                               \
    RMS_NORMALIZE_KERNEL(rms_normalize, T, T)                                                                          \
    RMS_NORMALIZE_KERNEL(rms_normalize_to_bf16, T, bf16)                                                               \
    RMS_NORMALIZE_AND_ROTATE_KERNEL(rms_normalize_and_rotate, T, T)                                                    \
    RMS_NORMALIZE_AND_ROTATE_KERNEL(rms_normalize_and_rotate_to_bf16, T, bf16)                                         \
    MASKED_SOFTMAX_KERNEL(masked_softmax, T, T)                                                                        \
    MASKED_SOFTMAX_KERNEL(masked_softmax_to_bf16, T, bf16)                                                             \
    ROW_KERNEL_4(standardize, T, lofi::Standardize<T>)                                                                 \
    ROW_KERNEL_4(standardize_gradient, T, lofi::StandardizeGradient)

// Only for float, because they read four neighbors at once. IN is the type of the keys and values.
#define ALIGNED_RMS_NORMALIZE_KERNEL(NAME, TO)                                                                         \
    __global__ void NAME##_float(TO *out, const float *x, const float *weight, size_t n, float eps) {                  \
        normalize_row(out + blockIdx.x * n, x + blockIdx.x * n, weight, n, eps, [] {});                                \
    }
#define ATTENTION_KERNELS(OF, IN)                                                                                      \
    __global__ void attention_parts##OF##_float(                                                                       \
        IN *out, AttentionPart<float> *parts, lofi::NewTokens<float, IN> token, size_t num_parts, IndexError *error) { \
        attention_parts(out, parts, token, num_parts, error);                                                          \
    }                                                                                                                  \
    __global__ void combine_attention##OF##_float(IN *out, const AttentionPart<float> *parts, size_t num_parts,        \
                                                  size_t num_queries) {                                                \
        combine_attention(out, parts, num_parts, num_queries);                                                         \
    }                                                                                                                  \
    __global__ void store_in_cache##OF##_float(lofi::NewTokens<float, IN> token, size_t first_token,                   \
                                               size_t num_tokens, IndexError *error) {                                 \
        store_in_cache(token, first_token, num_tokens, error);                                                         \
    }                                                                                                                  \
    __global__ void attention_of_group##OF##_float(IN *out, lofi::NewTokens<float, IN> token, size_t num_groups) {     \
        attention_of_group(out, token, num_groups);                                                                    \
    }

extern "C" {
KERNELS(float)
KERNELS(double)
BASIC_KERNELS(bf16)
ALIGNED_RMS_NORMALIZE_KERNEL(aligned_rms_normalize, float)
ALIGNED_RMS_NORMALIZE_KERNEL(aligned_rms_normalize_to_bf16, bf16)
// Only with BF16 results, because nothing else needs this so far
__global__ void gated_matmul_to_bf16_float(MatrixView<bf16> out, MatrixView<const bf16> x, MatrixView<const bf16> gate,
                                           MatrixView<const bf16> y, unsigned group_rows) {
    gated_matmul<lofi::SMALL_MATMUL_TILES>(out, x, gate, y, group_rows);
}
__global__ void large_gated_matmul_to_bf16_float(MatrixView<bf16> out, MatrixView<const bf16> x,
                                                 MatrixView<const bf16> gate, MatrixView<const bf16> y,
                                                 unsigned group_rows) {
    gated_matmul<lofi::LARGE_MATMUL_TILES>(out, x, gate, y, group_rows);
}
__global__ void normalize_and_multiply_float(lofi::MatrixTimesVector<float, bf16> a,
                                             lofi::MatrixTimesVector<float, bf16> b,
                                             lofi::MatrixTimesVector<float, bf16> c, lofi::RowToNormalize x, size_t n) {
    normalize_and_multiply(a, b, c, x, n);
}
GATED_MULTIPLY_KERNEL(normalize_and_gated_multiply, float, float, lofi::RowToNormalize)
GATED_MULTIPLY_KERNEL(normalize_and_gated_multiply_to_bf16, float, bf16, lofi::RowToNormalize)
ATTENTION_KERNELS(, float)
ATTENTION_KERNELS(_of_bf16, bf16)
}
