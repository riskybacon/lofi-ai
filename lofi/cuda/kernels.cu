/**
 * @brief All kernels except the products of large matrices, which are in matmul.cu. nvcc compiles only these two files,
 *        and lofi/cuda.hpp starts the kernels by their names.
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

#include <lofi/cuda/parts.hpp>
#include <lofi/cuda/tensor_core.hpp>
#include <lofi/shared/functions.hpp>
#include <lofi/shared/random.hpp>
#include <lofi/shared/row_functions.hpp>
#include <lofi/shared/tensor_view.hpp>

using lofi::AttentionPart;
using lofi::IndexError;
using lofi::MAX_RANK;
using lofi::MaxElement;
using lofi::TensorRows;
using lofi::TensorView;
using lofi::THREADS_PER_BLOCK;
using lofi::TileBuffer;
using lofi::View;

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
     *             warp works on 32 results next to each other. With 1, each thread works alone, for results with only a
     *             few terms.
     */
    __device__ explicit Team(const unsigned size) : size(size), distance(size == 1 || size >= 32 ? 1 : 32) {
        const unsigned teams = THREADS_PER_BLOCK / size;
        member = threadIdx.x / distance % size;
        result = size_t{blockIdx.x} * teams + (distance == 1 ? threadIdx.x / size : threadIdx.x % 32);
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
 * @brief out = func(a random number) for each element. Each thread makes four of them, which are neighbors.
 */
template <typename T, typename Func>
__device__ void fill_with_random(T *out, const size_t size, const uint64_t key, const Func func) {
    const size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const auto random = lofi::random_numbers(key, i);
#pragma unroll
    for (size_t k = 0; k < 4; ++k) {
        if (4 * i + k < size) {
            out[4 * i + k] = func(random[k]);
        }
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
 * @param step More than Loads::step if other warps compute the rest of the sum
 */
__device__ float dot_product(const bf16 *x, const bf16 *y, const unsigned n, unsigned first = Loads::begin(),
                             float sum = 0, const unsigned step = Loads::step) {
    for (; first < n; first += step) {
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
 * @brief sum += x, and normed = the same as RmsNormalize for this sum. Each block has a row without gaps.
 *
 * A thread keeps its elements in registers, so each number is only read once.
 *
 * @param n A multiple of 4, and at most MAX_NORMALIZED_SUM
 */
__device__ void add_and_normalize(float *sum, bf16 *normed, const float *x, const float *weight, const size_t n,
                                  const float eps) {
    constexpr unsigned step = THREADS_PER_BLOCK * 4;
    constexpr unsigned count = lofi::MAX_NORMALIZED_SUM / step;
    const size_t row = blockIdx.x * n;
    const auto for_own = [&](const auto func) { // Calls func(i, the first of four elements)
#pragma unroll
        for (unsigned i = 0; i < count; ++i) {
            const unsigned first = i * step + threadIdx.x * 4;
            if (first < n) {
                func(i, first);
            }
        }
    };
    float4 values[count];
    float4 addends[count];
    float4 weights[count];
    for_own([&](const unsigned i, const unsigned first) {
        values[i] = *reinterpret_cast<const float4 *>(sum + row + first);
        addends[i] = *reinterpret_cast<const float4 *>(x + row + first);
        weights[i] = *reinterpret_cast<const float4 *>(weight + first);
    });
    float squares = 0;
    for_own([&](const unsigned i, const unsigned first) {
        float4 &value = values[i];
        const float4 y = addends[i];
        value = {value.x + y.x, value.y + y.y, value.z + y.z, value.w + y.w};
        *reinterpret_cast<float4 *>(sum + row + first) = value;
        squares += value.x * value.x + value.y * value.y + value.z * value.z + value.w * value.w;
    });
    squares = Team(THREADS_PER_BLOCK).combine(squares, [](const float x, const float y) { return x + y; });
    const float scale = 1 / sqrtf(squares / static_cast<float>(n) + eps);
    for_own([&](const unsigned i, const unsigned first) {
        const float4 value = values[i];
        const float4 w = weights[i];
        const __nv_bfloat162 pairs[] = {__floats2bfloat162_rn(value.x * scale * w.x, value.y * scale * w.y),
                                        __floats2bfloat162_rn(value.z * scale * w.z, value.w * scale * w.w)};
        *reinterpret_cast<uint2 *>(normed + row + first) = {reinterpret_cast<const unsigned &>(pairs[0]),
                                                            reinterpret_cast<const unsigned &>(pairs[1])};
    });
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
 * @brief Multiply up to three matrices with the same vector
 *
 * One kernel for all of them is faster than one for each, because the GPU is only busy with the last results of a
 * kernel when it ends.
 *
 * The matrices are separate arguments, and not an array: with an index that is only known at run time, the compiler
 * doesn't know that they are in GPU memory. The loads were then up to 2 times slower.
 *
 * @param team How many warps of a block compute each result. With long rows, one alone has to wait for its loads
 *             several times, one after the other. If this isn't 1, a block must have rows of only one matrix, and no
 *             threads without a row, because all of them have to wait at the same __syncthreads().
 */
template <typename T>
__device__ void
multiply_with_vector(const lofi::MatrixTimesVector<T, bf16> &a, const lofi::MatrixTimesVector<T, bf16> &b,
                     const lofi::MatrixTimesVector<T, bf16> &c, const bf16 *x, const size_t n, const unsigned team) {
    const unsigned warp = threadIdx.x / 32;
    const unsigned member = warp % team;
    size_t row = (size_t{blockIdx.x} * (blockDim.x / 32) + warp) / team;
    __shared__ float sums[THREADS_PER_BLOCK / 32];
    const auto compute = [&](const lofi::MatrixTimesVector<T, bf16> &product) {
        float sum = dot_product(x, product.matrix + row * product.stride, n, Loads::begin() + member * Loads::step, 0,
                                team * Loads::step);
        if (team > 1) {
            if (threadIdx.x % 32 == 0) {
                sums[warp] = sum;
            }
            __syncthreads();
            sum = 0;
            for (unsigned i = 0; i < team; ++i) {
                sum += sums[warp - member + i];
            }
        }
        if (threadIdx.x % 32 == 0 && member == 0) {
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
 * @brief The elements that a thread loads if a group of threads shares a row of attention with N elements
 *
 * These are as many as it can load at once, or more if the row is too long for a warp. With BF16, half of a warp shares
 * 128 elements, and a whole one 256.
 */
template <typename In, unsigned N>
class LoadedPart {
    static constexpr unsigned count = N / Neighbors<In>::size > 32 ? N / Neighbors<In>::size / 32 : 1;

    std::array<Neighbors<In>, count> loaded_;

    template <size_t... I>
    __device__ LoadedPart(const In *x, const bool exists, std::index_sequence<I...>)
        : loaded_{Neighbors<In>(x + I * Neighbors<In>::size, exists)...} {}

  public:
    static constexpr unsigned size = count * Neighbors<In>::size;

    /**
     * Like for Neighbors
     */
    __device__ LoadedPart(const In *x, const bool exists) : LoadedPart(x, exists, std::make_index_sequence<count>{}) {}

    __device__ float operator[](const unsigned i) const {
        return loaded_[i / Neighbors<In>::size][i % Neighbors<In>::size];
    }
};

/**
 * @brief The same elements in registers, for math
 */
template <typename In, unsigned N>
using RowPart = std::array<float, LoadedPart<In, N>::size>;

template <typename In, unsigned N>
inline constexpr unsigned ROW_THREADS = N / LoadedPart<In, N>::size;

/**
 * @brief 1 / sqrt(N), which the scores are multiplied with
 */
template <unsigned N>
inline constexpr float INVERSE_ROOT = N == 128 ? 0.08838834764831845f : 0.0625f;

/**
 * @brief The elements that start at x, which has to be a multiple of 16 bytes
 */
template <typename In, unsigned N>
__device__ RowPart<In, N> load_part(const float *x) {
    using Loaded = Neighbors<float>;
    RowPart<In, N> out;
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
template <typename In, unsigned N>
__device__ RowPart<In, N> normalize_and_rotate(RowPart<In, N> x, const RowPart<In, N> &weight,
                                               const RowPart<In, N> &cos, const RowPart<In, N> &sin, const float eps) {
    constexpr unsigned group_size = ROW_THREADS<In, N>;
    const bool first_half = threadIdx.x % group_size < group_size / 2;
    float sum = 0;
#pragma unroll
    for (const float element : x) {
        sum += element * element;
    }
    // Dividing each element took a third of the time that attention needs for a new token without earlier ones
    constexpr float inverse_n = 1 / static_cast<float>(N);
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

__device__ unsigned finished_parts[lofi::MAX_SHARED_RESULTS]; //< Of attention_parts(), see is_last_part()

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
 * If there are few queries, several blocks share the keys of each one, and the last of them adds up what they have
 * collected.
 *
 * @param parts Memory for num_parts parts of each query. Not used if there is only one.
 */
template <unsigned N, typename In>
__device__ void attention_parts(In *out, AttentionPart<float, N> *parts, const lofi::NewTokens<float, In> &token,
                                const unsigned num_parts, IndexError *error) {
    using Loaded = LoadedPart<In, N>;
    constexpr unsigned n = N;
    constexpr unsigned num_queries = lofi::ATTENTION_QUERIES;
    constexpr unsigned group_size = ROW_THREADS<In, N>;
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
    const auto cos = load_part<In, N>(token.cos + text * (n / 2) + first_element % (n / 2));
    const auto sin = load_part<In, N>(token.sin + text * (n / 2) + first_element % (n / 2));
    const auto query_weight = load_part<In, N>(token.query_weight + first_element);
    const float *const first_new_query = token.queries + text * token.query_distance +
                                         first_query % static_cast<unsigned>(token.heads) * n + first_element;
    const auto new_queries = [&]<unsigned... Q>(std::integer_sequence<unsigned, Q...>) {
        return std::array{load_part<In, N>(first_new_query + Q * n)...};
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

    float query[num_queries][Loaded::size];
    float collected[num_queries][Loaded::size];
    float largest[num_queries];
    float sum[num_queries];
#pragma unroll
    for (unsigned q = 0; q < num_queries; ++q) {
        const auto rotated = normalize_and_rotate<In, N>(new_queries[q], query_weight, cos, sin, token.eps);
        largest[q] = -std::numeric_limits<float>::infinity();
        sum[q] = 0;
#pragma unroll
        for (unsigned i = 0; i < Loaded::size; ++i) {
            query[q][i] = rotated[i] * INVERSE_ROOT<N>;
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
        const std::array<RowPart<In, N>, 1> new_key = {
            normalize_and_rotate<In, N>(load_part<In, N>(token.keys + from),
                                        load_part<In, N>(token.key_weight + first_element), cos, sin, token.eps)};
        std::array<RowPart<In, N>, 1> new_value = {load_part<In, N>(token.values + from)};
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
    // Now half of the threads have the same elements of each query, one or two in each thread
    constexpr unsigned team_size = THREADS_PER_BLOCK / num_queries;
    constexpr unsigned num_elements = n / team_size;
    const unsigned q = threadIdx.x / team_size;
    const unsigned lane = threadIdx.x % team_size;
    float total = 0;
#pragma unroll
    for (unsigned i = 0; i < num_groups; ++i) {
        total += all_sums[q][i];
    }
    float value[num_elements];
#pragma unroll
    for (unsigned e = 0; e < num_elements; ++e) {
        value[e] = 0;
#pragma unroll
        for (unsigned i = 0; i < num_groups; ++i) {
            value[e] += all_collected[q][i][lane + e * team_size];
        }
    }
    In *const result = out + (first_query + q) * n + lane;
    if (num_parts == 1) {
#pragma unroll
        for (unsigned e = 0; e < num_elements; ++e) {
            result[e * team_size] = static_cast<In>(value[e] / total);
        }
        return;
    }
    AttentionPart<float, N> *const parts_of_query = parts + (first_query + q) * num_parts;
#pragma unroll
    for (unsigned e = 0; e < num_elements; ++e) {
        parts_of_query[part].values[lane + e * team_size] = value[e];
    }
    if (lane == 0) {
        parts_of_query[part].max = largest[q];
        parts_of_query[part].sum = total;
    }
    if (!is_last_part(finished_parts[first_query / num_queries], num_parts)) {
        return;
    }

    // Several loads at once, and the first ones before anything else, because a thread waits at the first use
    constexpr unsigned max_loads = 8;
    const auto load_values = [&](const unsigned first) {
        std::array<std::array<float, max_loads>, num_elements> values;
#pragma unroll
        for (unsigned e = 0; e < num_elements; ++e) {
#pragma unroll
            for (unsigned i = 0; i < max_loads; ++i) {
                values[e][i] = first + i < num_parts ? parts_of_query[first + i].values[lane + e * team_size] : 0;
            }
        }
        return values;
    };
    auto loaded = load_values(0);
    static_assert(lofi::MAX_ATTENTION_PARTS <= team_size);
    __shared__ float scales[num_queries][team_size];
    const bool has_part = lane < num_parts;
    const float max_of_part = has_part ? parts_of_query[lane].max : -std::numeric_limits<float>::infinity();
    const float sum_of_part = has_part ? parts_of_query[lane].sum : 0;
    const Team team(team_size);
    const float max = team.combine(max_of_part, [](const float x, const float y) { return fmaxf(x, y); });
    // A part without any keys has -infinity as its largest score. If all are like that, this must not become NaN.
    const float scale = max_of_part == max ? 1 : expf(max_of_part - max);
    scales[q][lane] = scale;
    total = team.combine(scale * sum_of_part, [](const float x, const float y) { return x + y; });
#pragma unroll
    for (float &x : value) {
        x = 0;
    }
    for (unsigned first = 0; first < num_parts; first += max_loads) {
#pragma unroll
        for (unsigned e = 0; e < num_elements; ++e) {
#pragma unroll
            for (unsigned i = 0; i < max_loads; ++i) {
                value[e] += first + i < num_parts ? scales[q][first + i] * loaded[e][i] : 0;
            }
        }
        loaded = load_values(first + max_loads);
    }
#pragma unroll
    for (unsigned e = 0; e < num_elements; ++e) {
        result[e * team_size] = static_cast<In>(value[e] / total);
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
    static __device__ Rows load_a(const float *first, const size_t stride) {
        const unsigned row = threadIdx.x % 32 / 4;
        Rows out;
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            if constexpr (Transposed) {
#pragma unroll
                for (unsigned k = 0; k < size; ++k) {
                    out.x[i][k] = first[k * stride + row + i * 8];
                }
            } else {
                load_row(out.x[i], first + (row + i * 8) * stride);
            }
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
 * @brief Some rows of a cache, on their way to shared memory. A block of threads reads them together.
 */
template <typename In, unsigned N, size_t Rows>
class CachedRows {
    using Loaded = Neighbors<In>;
    static constexpr unsigned per_row = N / Loaded::size;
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
template <unsigned N, typename In>
__device__ void store_in_cache(const lofi::NewTokens<float, In> &token, const size_t first_token,
                               const size_t num_tokens, IndexError *error) {
    using Loaded = LoadedPart<In, N>;
    constexpr unsigned n = N;
    const size_t row = (size_t{blockIdx.x} * blockDim.x + threadIdx.x) / ROW_THREADS<In, N>;
    const unsigned first_element = threadIdx.x % ROW_THREADS<In, N> * Loaded::size;
    if (row >= num_tokens * token.key_value_heads) {
        return;
    }
    const size_t i = first_token + row / token.key_value_heads;
    const size_t head = row % token.key_value_heads;
    const size_t from = i * token.key_value_distance + head * n + first_element;
    const size_t rotation = i * (n / 2) + first_element % (n / 2);
    const auto value = load_part<In, N>(token.values + from);
    const auto key = normalize_and_rotate<In, N>(
        load_part<In, N>(token.keys + from), load_part<In, N>(token.key_weight + first_element),
        load_part<In, N>(token.cos + rotation), load_part<In, N>(token.sin + rotation), token.eps);
    const auto write = [](In *to, const RowPart<In, N> &x) {
        alignas(16) In rounded[Loaded::size];
#pragma unroll
        for (unsigned k = 0; k < Loaded::size; ++k) {
            rounded[k] = static_cast<In>(x[k]);
        }
#pragma unroll
        for (unsigned k = 0; k < Loaded::size; k += Neighbors<In>::size) {
            *reinterpret_cast<uint4 *>(to + k) = *reinterpret_cast<const uint4 *>(rounded + k);
        }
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
 * @brief The shared memory of a block, see attention_of_group()
 *
 * The compiler allows 48 KB, which float needs completely for 128 elements. For 256, the launch has to ask for more.
 */
template <unsigned N, typename In>
struct AttentionBuffers {
    static constexpr unsigned n = N;
    static constexpr unsigned num_queries = lofi::ATTENTION_GROUP * lofi::ATTENTION_QUERIES;
    // At once. With twice as many for 256 elements in BF16, a thread would need too many registers.
    static constexpr unsigned num_keys = N == 128 && sizeof(In) == 2 ? 64 : 32;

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
 * @brief The shared memory of a block. The ones for long rows are too large for a variable, see
 *        ATTENTION_SHARED_BYTES.
 */
template <unsigned N, typename Buffers>
__device__ Buffers &shared_buffers() {
    if constexpr (N == 128) {
        __shared__ Buffers buffers;
        return buffers;
    } else {
        extern __shared__ std::byte memory[];
        static_assert(sizeof(Buffers) <= lofi::ATTENTION_SHARED_BYTES);
        return *reinterpret_cast<Buffers *>(memory);
    }
}

/**
 * @brief Attention for some neighboring tokens of a text, whose keys and values are already in the cache
 *
 * A block computes ATTENTION_GROUP tokens, for ATTENTION_QUERIES heads that share keys. It goes through the keys and
 * values in tiles, and multiplies them with tensor cores if they have 16 bits. The scores stay in shared memory. Like
 * in attention_parts(), softmax is relative to the largest score so far.
 *
 * Neighboring blocks have the same keys, so that they find them in the cache of the GPU.
 */
template <unsigned N, typename In>
__device__ void attention_of_group(In *out, const lofi::NewTokens<float, In> &token, const size_t num_groups) {
    using Buffers = AttentionBuffers<N, In>;
    using Core = std::conditional_t<std::is_same_v<In, bf16>, TensorCore, FloatCore>;
    using KeyRows = CachedRows<In, N, Buffers::num_keys>;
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
    // If there are fewer tokens, the last one is there several times
    const auto token_of = [&](const unsigned query) { return min(query % group_size, num_tokens - 1); };

    // They are on their way while this block prepares the queries
    KeyRows loaded_keys(token.cached_keys + first_cached, 0, num_keys);
    KeyRows loaded_values(token.cached_values + first_cached, 0, num_keys);
    Buffers &buffers = shared_buffers<N, Buffers>();
    {
        constexpr unsigned row_threads = ROW_THREADS<In, N>;
        constexpr unsigned rows_at_once = threads / row_threads;
        constexpr unsigned num_rows = num_queries / rows_at_once; // For each thread
        const unsigned first_element = threadIdx.x % row_threads * LoadedPart<In, N>::size;
        const auto query_of = [&](const unsigned i) { return i * rows_at_once + threadIdx.x / row_threads; };
        // Ask for all of them before using the first one
        RowPart<In, N> rows[num_rows];
        RowPart<In, N> cos[num_rows];
        RowPart<In, N> sin[num_rows];
        const auto weight = load_part<In, N>(token.query_weight + first_element);
#pragma unroll
        for (unsigned i = 0; i < num_rows; ++i) {
            const size_t row = first_token + token_of(query_of(i));
            const size_t head = first_head + query_of(i) / group_size;
            const size_t rotation = row * (n / 2) + first_element % (n / 2);
            rows[i] = load_part<In, N>(token.queries + row * token.query_distance + head * n + first_element);
            cos[i] = load_part<In, N>(token.cos + rotation);
            sin[i] = load_part<In, N>(token.sin + rotation);
        }
#pragma unroll
        for (unsigned i = 0; i < num_rows; ++i) {
            const auto rotated = normalize_and_rotate<In, N>(rows[i], weight, cos[i], sin[i], token.eps);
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
    constexpr unsigned warp_columns = n / (threads / 32);
    float largest = -std::numeric_limits<float>::infinity();
    float sum = 0;                          // Of the shares that this thread has seen
    Core collected[2][warp_columns / size]; // Each warp has some columns of the values, for all queries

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
                buffers.softmax.scores[first_query + row, first_key + j * size + column] = score * INVERSE_ROOT<N>;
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
            for (unsigned j = 0; j < warp_columns / size; ++j) {
                for_each_sum(collected[i][j], [&](float &value, const unsigned row, unsigned) {
                    value *= buffers.softmax.scale[i * size + row];
                });
            }
        }
#pragma unroll
        for (unsigned k = 0; k < tile_keys; k += size) {
            const auto columns = [&]<unsigned... J>(std::integer_sequence<unsigned, J...>) {
                return std::array{Core::template load_b<false>(&buffers.values[k, warp * warp_columns + J * size],
                                                               buffers.values.stride)...};
            }(std::make_integer_sequence<unsigned, warp_columns / size>{});
#pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                const auto a =
                    Core::template load_a<false>(&buffers.softmax.shares[i * size, k], buffers.softmax.shares.stride);
#pragma unroll
                for (unsigned j = 0; j < warp_columns / size; ++j) {
                    collected[i][j].add_product(a, columns[j]);
                }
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
        for (unsigned j = 0; j < warp_columns / size; ++j) {
            for_each_sum(collected[i][j], [&](const float value, const unsigned row, const unsigned column) {
                results[i * size + row, warp * warp_columns + j * size + column] =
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

__device__ void add(float4 &sum, const float4 &x) { sum = {sum.x + x.x, sum.y + x.y, sum.z + x.z, sum.w + x.w}; }

__device__ void add_scaled(float4 &sum, const float4 &x, const float factor) {
    sum = {sum.x + factor * x.x, sum.y + factor * x.y, sum.z + factor * x.z, sum.w + factor * x.w};
}

/**
 * @brief Linear attention, see linear_attention() in lofi/fused.hpp
 *
 * This is for tokens that are each the only new one of a text. Each block has one head and one text. It reads the
 * matrix of this head into registers, changes it and writes it back. A thread has four neighboring columns of some
 * rows, and a warp all columns of these rows. With more than 128 registers for each thread, a core would only have room
 * for one block.
 *
 * What a token reads from its matrix after the change is calculated together with what the change needs:
 *
 *     a = key @ M, b = query @ M
 *     change = step * (value - decay * a)
 *     out = decay * b + (query @ key^T) * change
 *     M = decay * M + key^T @ change
 */
__device__ void linear_attention(float *out, const lofi::NewLinearTokens<float> &token, IndexError *error) {
    constexpr unsigned n = lofi::LINEAR_HEAD_SIZE;
    constexpr unsigned mixed_tokens = lofi::MIXED_TOKENS;
    constexpr unsigned num_warps = THREADS_PER_BLOCK / 32;
    constexpr unsigned num_rows = n / num_warps; // For each thread
    static_assert(n == 32 * 4 && THREADS_PER_BLOCK == 2 * n);

    const size_t value_head = blockIdx.x % token.value_heads;
    const size_t text = blockIdx.x / token.value_heads;
    const size_t shared_by = token.value_heads / token.key_heads;
    const size_t key_head = value_head / shared_by;
    const size_t position = token.position[text];
    const size_t place = token.place[text];
    const bool has_place = place < token.num_places;
    if (!has_place) {
        with_selected(place, token.num_places, 0, error, [](ssize_t) {});
    }
    const bool has_memory = has_place && position > 0;
    const unsigned warp = threadIdx.x / 32;
    const unsigned first_row = warp * num_rows;
    const unsigned first_column = threadIdx.x % 32 * 4;
    const size_t channels = (2 * token.key_heads + token.value_heads) * n;

    // Half of the threads prepare the queries and keys, and the others the values
    const unsigned element = threadIdx.x % n;
    const bool has_keys = threadIdx.x < n;
    const size_t channel = (has_keys ? key_head : 2 * token.key_heads + value_head) * n + element;
    const std::array<size_t, 2> own_channels = {channel, channel + (has_keys ? token.key_heads * n : 0)};

    // Start all loads before the first use
    float4 matrix[num_rows];
    const size_t first_matrix = (place * token.value_heads + value_head) * n * n + first_row * n + first_column;
#pragma unroll
    for (unsigned i = 0; i < num_rows; ++i) {
        matrix[i] =
            has_memory ? *reinterpret_cast<const float4 *>(token.matrices + first_matrix + i * n) : float4{0, 0, 0, 0};
    }
    float mix[2][mixed_tokens];
    float inputs[2][mixed_tokens]; // Of the last tokens, the new one last
    float *const recent = token.recent + place * mixed_tokens * channels;
#pragma unroll
    for (unsigned c = 0; c < 2; ++c) {
#pragma unroll
        for (unsigned i = 0; i < mixed_tokens; ++i) {
            mix[c][i] = token.mix[own_channels[c] * mixed_tokens + i];
        }
#pragma unroll
        for (unsigned i = 0; i + 1 < mixed_tokens; ++i) {
            const size_t before = mixed_tokens - 1 - i;
            inputs[c][i] = has_memory && position >= before
                               ? recent[(position - before) % mixed_tokens * channels + own_channels[c]]
                               : 0;
        }
    }
    const size_t first_input = text * token.distance;
#pragma unroll
    for (unsigned c = 0; c < 2; ++c) {
        inputs[c][mixed_tokens - 1] = token.queries_keys_values[first_input + own_channels[c]];
    }
    const float decay_input = token.decay[first_input + value_head];
    const float step_input = token.step[first_input + value_head];
    const float rate = token.rate[value_head];
    const float rate_bias = token.rate_bias[value_head];

    __shared__ float4 query[n / 4];
    __shared__ float4 key[n / 4];
    __shared__ float4 value[n / 4];
    __shared__ float3 sums[4];                    // For the sizes of the query and the key, and their product
    __shared__ float4 products[2][num_warps][32]; // The rows of each warp times the key, and times the query
    float mixed[2];
#pragma unroll
    for (unsigned c = 0; c < 2; ++c) {
        float sum = 0;
#pragma unroll
        for (unsigned k = 0; k < mixed_tokens; ++k) {
            sum += inputs[c][k] * mix[c][k];
        }
        mixed[c] = lofi::SiluMultiply{}(sum, 1.f);
    }
    const float decay = expf(-rate * log1pf(expf(decay_input + rate_bias)));
    const float step = 1 / (1 + expf(-step_input));
    if (has_keys) {
        reinterpret_cast<float *>(query)[element] = mixed[0];
        reinterpret_cast<float *>(key)[element] = mixed[1];
        const float3 sum = {sum_of_lanes(mixed[0] * mixed[0]), sum_of_lanes(mixed[1] * mixed[1]),
                            sum_of_lanes(mixed[0] * mixed[1])};
        if (threadIdx.x % 32 == 0) {
            sums[warp] = sum;
        }
    } else {
        reinterpret_cast<float *>(value)[element] = mixed[0];
    }
    __syncthreads();

    float4 with_key = {0, 0, 0, 0};
    float4 with_query = {0, 0, 0, 0};
#pragma unroll
    for (unsigned row = 0; row < num_rows; row += 4) {
        const float4 four_keys = key[(first_row + row) / 4];
        const float4 four_queries = query[(first_row + row) / 4];
        const auto add_row = [&](const float4 &x, const float k, const float q) {
            add_scaled(with_key, x, k);
            add_scaled(with_query, x, q);
        };
        add_row(matrix[row], four_keys.x, four_queries.x);
        add_row(matrix[row + 1], four_keys.y, four_queries.y);
        add_row(matrix[row + 2], four_keys.z, four_queries.z);
        add_row(matrix[row + 3], four_keys.w, four_queries.w);
    }
    products[0][warp][threadIdx.x % 32] = with_key;
    products[1][warp][threadIdx.x % 32] = with_query;
    float3 sum = {0, 0, 0};
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        const float3 part = sums[k];
        sum.x += part.x;
        sum.y += part.y;
        sum.z += part.z;
    }
    constexpr float eps = 1e-6f;
    const float query_scale = INVERSE_ROOT<n> / sqrtf(sum.x + eps);
    const float key_scale = 1 / sqrtf(sum.y + eps);
    const float query_times_key = sum.z * query_scale * key_scale;
    __syncthreads();

    with_key = {0, 0, 0, 0};
    with_query = {0, 0, 0, 0};
#pragma unroll
    for (unsigned k = 0; k < num_warps; ++k) {
        add(with_key, products[0][k][threadIdx.x % 32]);
        add(with_query, products[1][k][threadIdx.x % 32]);
    }
    const float4 own_values = value[threadIdx.x % 32];
    const float key_factor = -decay * key_scale;
    const float4 change = {
        step * (own_values.x + key_factor * with_key.x), step * (own_values.y + key_factor * with_key.y),
        step * (own_values.z + key_factor * with_key.z), step * (own_values.w + key_factor * with_key.w)};
    if (warp == 0) {
        float4 result = {0, 0, 0, 0};
        add_scaled(result, with_query, decay * query_scale);
        add_scaled(result, change, query_times_key);
        *reinterpret_cast<float4 *>(out + (text * token.value_heads + value_head) * n + first_column) = result;
    }
#pragma unroll
    for (unsigned row = 0; row < num_rows; row += 4) {
        const float4 four_keys = key[(first_row + row) / 4];
        const auto update = [&](float4 &x, const float k) {
            const float factor = k * key_scale;
            x = {decay * x.x + factor * change.x, decay * x.y + factor * change.y, decay * x.z + factor * change.z,
                 decay * x.w + factor * change.w};
        };
        update(matrix[row], four_keys.x);
        update(matrix[row + 1], four_keys.y);
        update(matrix[row + 2], four_keys.z);
        update(matrix[row + 3], four_keys.w);
    }

    if (!has_place) {
        return;
    }
#pragma unroll
    for (unsigned i = 0; i < num_rows; ++i) {
        *reinterpret_cast<float4 *>(token.matrices + first_matrix + i * n) = matrix[i];
    }
    // Other blocks can still read the tokens before this one, but nobody needs the one that this replaces. That isn't
    // true for several tokens, see store_recent().
    float *const replaced = recent + position % mixed_tokens * channels;
    if (!has_keys || value_head % shared_by == 0) {
#pragma unroll
        for (unsigned c = 0; c < (has_keys ? 2 : 1); ++c) {
            replaced[own_channels[c]] = inputs[c][mixed_tokens - 1];
        }
    }
}

/**
 * @brief The shared memory of a block, see prepare_linear_attention()
 */
template <typename In>
struct PrepareLinearBuffers {
    static constexpr unsigned size = TensorCore::size; // Of a group of tokens
    static constexpr unsigned n = lofi::LINEAR_HEAD_SIZE;

    lofi::TileBuffer<In, size, n, 8> rows[2]; // Queries and keys. They don't all start in the same bank.
    float products[n / size][size][size];     // Keys with keys, and with queries, from each warp
    float4 squares[2][size][n / size / 4];    // Of queries and keys, from each warp
    float log_decays[size + 1];               // The sum of the logarithms for all tokens before each one
    float steps[size];
    alignas(16) float key_factors[size][size]; // The first index is the token that changes the matrix
};

/**
 * @brief What linear_attention_of_parts() needs of a group of tokens, and what doesn't depend on the matrix
 *
 * All groups can do this at the same time. Each block has one of them, and one head. What the tokens j of a group
 * change is only visible for later tokens i of the group as products of numbers with these changes:
 *
 *     key[i] @ (matrix before token i) = d(0, i) * key[i] @ M + sum of d(j + 1, i) * (key[i] @ key[j]^T) * change[j]
 *
 * M is the matrix before the group, and d(j, i) the product of the decays of the tokens from j to i, without i. So the
 * changes are the solution of equations with a triangular matrix, and this calculates its inverse. The queries are the
 * same, but they also see the change of their own token. The sizes of keys and queries are only in the factors, too.
 */
template <typename In>
__device__ void prepare_linear_attention(const lofi::NewLinearTokens<float> &token,
                                         const lofi::PreparedLinearTokens<In> &prepared) {
    using Core = std::conditional_t<std::is_same_v<In, bf16>, TensorCore, FloatCore>;
    using Buffers = PrepareLinearBuffers<In>;
    constexpr unsigned n = Buffers::n;
    constexpr unsigned size = Buffers::size;
    constexpr unsigned mixed_tokens = lofi::MIXED_TOKENS;
    constexpr unsigned num_warps = THREADS_PER_BLOCK / 32;
    static_assert(num_warps == n / size && num_warps == 8 && THREADS_PER_BLOCK == size * size);

    const size_t value_head = blockIdx.x % token.value_heads;
    const size_t group = blockIdx.x / token.value_heads;
    const size_t shared_by = token.value_heads / token.key_heads;
    const size_t key_head = value_head / shared_by;
    const size_t first_token = token.groups[group];
    const unsigned num_tokens = token.groups[group + 1] - first_token;
    const size_t position = token.position[first_token];
    const size_t place = token.place[first_token];
    const bool has_memory = place < token.num_places && position > 0;
    // Then the group before this one has the tokens before
    const bool continues = first_token > 0 && token.place[first_token - 1] == place;
    const unsigned thread = threadIdx.x;
    const unsigned warp = thread / 32;
    const size_t channels = (2 * token.key_heads + token.value_heads) * n;

    // Each thread prepares one element of the queries or keys of all tokens, and one of the values of eight tokens
    constexpr unsigned some = size * n / THREADS_PER_BLOCK;
    const bool has_keys = thread >= n;
    const unsigned element = thread % n;
    const unsigned first_value = thread / n * some;
    const std::array<size_t, 2> own_channels = {(key_head + (has_keys ? token.key_heads : 0)) * n + element,
                                                (2 * token.key_heads + value_head) * n + element};
    // Start all loads before the first use. After the end of the group, this is the last token again.
    const auto load = [&](const unsigned c, const unsigned i) {
        return token.queries_keys_values[(first_token + min(i, num_tokens - 1)) * token.distance + own_channels[c]];
    };
    float mix[2][mixed_tokens];
    float rows[mixed_tokens - 1 + size]; // The tokens before the first one come first
    float values[mixed_tokens - 1 + some];
#pragma unroll
    for (unsigned i = 0; i < mixed_tokens; ++i) {
        mix[0][i] = token.mix[own_channels[0] * mixed_tokens + i];
        mix[1][i] = token.mix[own_channels[1] * mixed_tokens + i];
    }
#pragma unroll
    for (unsigned i = 0; i < size; ++i) {
        rows[mixed_tokens - 1 + i] = load(0, i);
    }
#pragma unroll
    for (unsigned i = 0; i < some; ++i) {
        values[mixed_tokens - 1 + i] = load(1, first_value + i);
    }
#pragma unroll
    for (unsigned i = 0; i + 1 < mixed_tokens; ++i) {
        const unsigned before = mixed_tokens - 1 - i;
        const bool exists = continues || (has_memory && position >= before);
        const float *const row =
            continues ? token.queries_keys_values + (first_token - before) * token.distance
                      : token.recent + (place * mixed_tokens + (position - before) % mixed_tokens) * channels;
        rows[i] = exists ? row[own_channels[0]] : 0;
        values[i] = first_value > 0 ? load(1, first_value - before) : exists ? row[own_channels[1]] : 0;
    }
    const size_t number = (first_token + min(thread % size, num_tokens - 1)) * token.distance + value_head;
    const float decay_input = token.decay[number];
    const float step_input = token.step[number];
    const float rate = token.rate[value_head];
    const float rate_bias = token.rate_bias[value_head];

    __shared__ Buffers buffers;
    // Without branches, so that the compiler can work on several of them at the same time
    const auto mixed = [&](const float *const inputs, const unsigned c) {
        float sum = 0;
#pragma unroll
        for (unsigned k = 0; k < mixed_tokens; ++k) {
            sum += inputs[k] * mix[c][k];
        }
        return lofi::SiluMultiply{}(sum, 1.f);
    };
#pragma unroll
    for (unsigned i = 0; i < size; ++i) {
        rows[i] = mixed(rows + i, 0);
    }
#pragma unroll
    for (unsigned i = 0; i < some; ++i) {
        values[i] = mixed(values + i, 1);
    }
    // A token that doesn't exist changes nothing
#pragma unroll
    for (unsigned i = 0; i < size; ++i) {
        buffers.rows[has_keys][i, element] = static_cast<In>(i < num_tokens ? rows[i] : 0.f);
    }
    if (warp == 0) {
        const bool exists = thread < min(size, num_tokens);
        float sum = exists ? -rate * log1pf(expf(decay_input + rate_bias)) : 0;
#pragma unroll
        for (unsigned distance = 1; distance < size; distance *= 2) {
            const float before = __shfl_up_sync(~0u, sum, distance);
            sum += thread >= distance ? before : 0;
        }
        if (thread < size) {
            buffers.log_decays[thread + 1] = sum;
            buffers.steps[thread] = exists ? 1 / (1 + expf(-step_input)) : 0;
        } else if (thread == size) {
            buffers.log_decays[0] = 0;
        }
    }
    __syncthreads();

    // Each warp has 16 elements of all queries and keys
    {
        const auto load_rows = [&](const bool is_key) {
            return Core::template load_a<false>(&buffers.rows[is_key][0, warp * size], buffers.rows[is_key].stride);
        };
        const auto load_columns = [&](const bool is_key) {
            return Core::template load_b<true>(&buffers.rows[is_key][0, warp * size], buffers.rows[is_key].stride);
        };
        const auto keys = load_rows(true);
        const auto query_columns = load_columns(false);
        Core with_keys;
        Core with_queries;
        Core of_queries;
        with_keys.add_product(keys, load_columns(true));
        with_queries.add_product(keys, query_columns);
        of_queries.add_product(load_rows(false), query_columns);
        TensorCore::for_each([&](const unsigned half, const unsigned i, const unsigned row, const unsigned column) {
            buffers.products[warp][row][column] = row > column ? with_keys.sums[half][i] : with_queries.sums[half][i];
            if (row == column) {
                reinterpret_cast<float *>(buffers.squares[1][row])[warp] = with_keys.sums[half][i];
                reinterpret_cast<float *>(buffers.squares[0][row])[warp] = of_queries.sums[half][i];
            }
        });
    }
    float *const own_values = prepared.values + (group * token.value_heads + value_head) * size * n;
#pragma unroll
    for (unsigned i = 0; i < some; ++i) {
        own_values[(first_value + i) * n + element] = buffers.steps[first_value + i] * values[i];
    }
    if (value_head % shared_by == 0) { // The other heads with the same keys don't have to write them again
        constexpr unsigned neighbors = sizeof(uint4) / sizeof(In);
        In *const own_rows = prepared.rows + (group * token.key_heads + key_head) * 2 * size * n;
#pragma unroll
        for (unsigned i = 0; i < 2 * size * n / neighbors / THREADS_PER_BLOCK; ++i) {
            const unsigned first = (i * THREADS_PER_BLOCK + thread) * neighbors;
            const unsigned row = first / n;
            *reinterpret_cast<uint4 *>(own_rows + first) =
                *reinterpret_cast<const uint4 *>(&buffers.rows[row / size][row % size, first % n]);
        }
    }
    __syncthreads();

    const auto decay_of = [&](const unsigned from, const unsigned to) { // The product of all decays from <= i < to
        return expf(buffers.log_decays[to] - buffers.log_decays[from]);
    };
    const auto scale_of = [&](const bool is_key, const unsigned i) { // Key or query times this has the right size
        const float4 x = buffers.squares[is_key][i][0];
        const float4 y = buffers.squares[is_key][i][1];
        const float size_of_rows = is_key ? 1 : INVERSE_ROOT<n>;
        return size_of_rows * rsqrtf(x.x + x.y + x.z + x.w + y.x + y.y + y.z + y.w + 1e-6f);
    };
    auto &factors = prepared.factors[group * token.value_heads + value_head];
    // Below the diagonal for the key of token i and the change of an earlier token j, and in the other half for the
    // query of token j and the change of i
    {
        const unsigned i = thread / size;
        const unsigned j = thread % size;
        const bool is_key = i > j;
        float sum = 0;
#pragma unroll
        for (unsigned k = 0; k < num_warps; ++k) {
            sum += buffers.products[k][i][j];
        }
        const float key_scale = scale_of(true, i);
        const float other_scale = scale_of(is_key, j);
        const float factor = sum * key_scale * other_scale * (is_key ? decay_of(j + 1, i + 1) : decay_of(i + 1, j + 1));
        if (is_key) {
            buffers.key_factors[j][i] = -buffers.steps[i] * factor;
        }
        factors.results[j * size + i] = static_cast<In>(is_key ? 0.f : factor);
        if (i == j) {
            const float decay = decay_of(0, i + 1);
            factors.read_key[i] = -buffers.steps[i] * decay * key_scale;
            factors.read_query[i] = decay * other_scale;
            factors.write_key[i] = key_scale * decay_of(i + 1, size);
            if (i + 1 == size) {
                factors.decay = decay;
            }
        }
    }
    __syncthreads();

    if (thread < size) { // Each of these threads has a column of the inverse
        float inverse[size];
#pragma unroll
        for (unsigned i = 0; i < size; ++i) {
            inverse[i] = i == thread ? 1 : 0;
        }
        // In this order, the sums don't have to wait for each other
#pragma unroll
        for (unsigned j = 0; j + 1 < size; ++j) {
#pragma unroll
            for (unsigned i = j + 1; i < size; ++i) {
                inverse[i] += buffers.key_factors[j][i] * inverse[j];
            }
        }
#pragma unroll
        for (unsigned i = 0; i < size; ++i) {
            factors.changes[i * size + thread] = static_cast<In>(inverse[i]);
        }
    }
}

/**
 * @brief The shared memory of a block, see linear_attention_of_parts()
 */
template <typename In>
struct LinearBuffers {
    static constexpr unsigned size = TensorCore::size; // Of a group of tokens
    static constexpr unsigned n = lofi::LINEAR_HEAD_SIZE;
    static constexpr unsigned columns = lofi::LINEAR_PART_COLUMNS;
    static constexpr unsigned padding = 8; // So that the rows don't all start in the same bank

    lofi::TileBuffer<In, n, columns, padding> matrix;        // Before the group
    lofi::TileBuffer<In, size, columns, padding> read;       // What the changes are without the tokens before
    lofi::TileBuffer<In, size, columns, padding> changes[2]; // For the results, and for the matrix
    // For this group and the next one
    lofi::TileBuffer<In, size, n, padding> rows[2][2]; // The queries and keys
    lofi::LinearFactors<In> factors[2];
};

/**
 * @brief Linear attention for parts of texts, which have several new tokens
 *
 * Each block has some columns of the matrix of one head and one text, because no column depends on the others. It
 * changes them for one group of tokens after the other, with what prepare_linear_attention() has calculated:
 *
 *     read = values + key factors * keys @ M
 *     changes = inverse @ read
 *     out = query factors * queries @ M + result factors @ changes
 *     M = decay * M + keys^T @ (factors * changes)
 *
 * All products of matrices are with In. The sums of the tensor cores stay float, and one of them is the matrix.
 */
template <typename In>
__device__ void linear_attention_of_parts(float *out, const lofi::NewLinearTokens<float> &token,
                                          const lofi::PreparedLinearTokens<In> &prepared, IndexError *error) {
    using Core = std::conditional_t<std::is_same_v<In, bf16>, TensorCore, FloatCore>;
    using Buffers = LinearBuffers<In>;
    constexpr unsigned n = Buffers::n;
    constexpr unsigned size = Buffers::size;
    constexpr unsigned columns = Buffers::columns;
    constexpr unsigned num_warps = THREADS_PER_BLOCK / 32;
    constexpr unsigned num_tiles = columns / size; // Each warp has 16 rows of the matrix
    static_assert(num_warps == n / size && num_warps == 2 * num_tiles);

    const size_t first_column = blockIdx.x % (n / columns) * columns;
    const size_t head = blockIdx.x / (n / columns);
    const size_t value_head = head % token.value_heads;
    const size_t part = head / token.value_heads;
    const size_t key_head = value_head / (token.value_heads / token.key_heads);
    const size_t first_token = token.parts[part];
    const unsigned num_tokens = token.parts[part + 1] - first_token;
    const size_t first_group = token.first_groups[part];
    const unsigned num_groups = (num_tokens + size - 1) / size;
    const size_t place = token.place[first_token];
    const bool has_place = place < token.num_places;
    if (!has_place) {
        with_selected(place, token.num_places, 0, error, [](ssize_t) {});
    }
    const bool has_memory = has_place && token.position[first_token] > 0;
    const unsigned thread = threadIdx.x;
    const unsigned warp = thread / 32;
    // Half of the warps multiply the keys with some columns of the matrix, and the others the queries
    const bool has_keys = warp < num_tiles;
    const unsigned own_tile = warp % num_tiles;

    // Calls func(sums, row, column) for each two neighbors that this thread has
    const auto for_each_two = [](Core &core, const auto func) {
        const unsigned lane = threadIdx.x % 32;
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
#pragma unroll
            for (unsigned i = 0; i < 4; i += 2) {
                func(core.sums[half] + i, lane / 4 + i / 2 * 8, lane % 4 * 2 + half * 8);
            }
        }
    };
    const auto load_two = [](float *const sums, const float *const from) {
        const float2 two = *reinterpret_cast<const float2 *>(from);
        sums[0] = two.x;
        sums[1] = two.y;
    };
    const auto store_two = [](In *const to, const float x, const float y) {
        if constexpr (std::is_same_v<In, bf16>) {
            *reinterpret_cast<__nv_bfloat162 *>(to) = __floats2bfloat162_rn(x, y);
        } else {
            *reinterpret_cast<float2 *>(to) = {x, y};
        }
    };

    // Start all loads before the first use
    Core matrix[num_tiles];
    float *const own_matrix =
        token.matrices + (place * token.value_heads + value_head) * n * n + warp * size * n + first_column;
    if (has_memory) {
#pragma unroll
        for (unsigned tile = 0; tile < num_tiles; ++tile) {
            for_each_two(matrix[tile], [&](float *const sums, const unsigned row, const unsigned column) {
                load_two(sums, own_matrix + row * n + tile * size + column);
            });
        }
    }
    constexpr unsigned loads = 2 * size * n * sizeof(In) / sizeof(uint4) / THREADS_PER_BLOCK;
    constexpr unsigned factor_loads = sizeof(lofi::LinearFactors<In>) / sizeof(uint4);
    static_assert(factor_loads <= THREADS_PER_BLOCK && sizeof(lofi::LinearFactors<In>) % sizeof(uint4) == 0);
    struct Loaded {
        uint4 rows[loads];
        uint4 factors;
        Core values;
    };
    const auto load = [&](const unsigned i) {
        Loaded loaded;
        const size_t group = first_group + min(i, num_groups - 1);
        const auto *const rows =
            reinterpret_cast<const uint4 *>(prepared.rows + (group * token.key_heads + key_head) * 2 * size * n);
#pragma unroll
        for (unsigned k = 0; k < loads; ++k) {
            loaded.rows[k] = rows[k * THREADS_PER_BLOCK + thread];
        }
        const size_t own = group * token.value_heads + value_head;
        loaded.factors = reinterpret_cast<const uint4 *>(prepared.factors + own)[min(thread, factor_loads - 1)];
        if (has_keys) {
            const float *const values = prepared.values + own * size * n + first_column + own_tile * size;
            for_each_two(loaded.values, [&](float *const sums, const unsigned row, const unsigned column) {
                load_two(sums, values + row * n + column);
            });
        }
        return loaded;
    };
    Loaded next = load(0);

    extern __shared__ std::byte memory[];
    static_assert(sizeof(Buffers) <= lofi::LINEAR_SHARED_BYTES);
    Buffers &buffers = *reinterpret_cast<Buffers *>(memory);
    const auto store_matrix = [&] {
#pragma unroll
        for (unsigned tile = 0; tile < num_tiles; ++tile) {
            for_each_two(matrix[tile], [&](const float *const sums, const unsigned row, const unsigned column) {
                store_two(&buffers.matrix[warp * size + row, tile * size + column], sums[0], sums[1]);
            });
        }
    };
    const auto store_group = [&](const Loaded &loaded, const unsigned i) {
        constexpr unsigned neighbors = sizeof(uint4) / sizeof(In);
#pragma unroll
        for (unsigned k = 0; k < loads; ++k) {
            const unsigned first = (k * THREADS_PER_BLOCK + thread) * neighbors;
            const unsigned row = first / n;
            *reinterpret_cast<uint4 *>(&buffers.rows[i % 2][row / size][row % size, first % n]) = loaded.rows[k];
        }
        if (thread < factor_loads) {
            reinterpret_cast<uint4 *>(&buffers.factors[i % 2])[thread] = loaded.factors;
        }
    };
    const auto load_columns = [&](auto &buffer, const unsigned tile) {
        return Core::template load_b<false>(&buffer[0, tile * size], buffer.stride);
    };

    store_matrix();
    store_group(next, 0);
    for (unsigned group = 0; group < num_groups; ++group) {
        __syncthreads();
        const auto &factors = buffers.factors[group % 2];
        auto &rows = buffers.rows[group % 2];
        const Core values = next.values;
        next = load(group + 1); // They are on their way meanwhile

        Core product;
#pragma unroll
        for (unsigned k = 0; k < n / size; ++k) {
            product.add_product(
                Core::template load_a<false>(&rows[has_keys][0, k * size], rows[has_keys].stride),
                Core::template load_b<false>(&buffers.matrix[k * size, own_tile * size], buffers.matrix.stride));
        }
#pragma unroll
        for (unsigned k = 0; k < 2; ++k) { // Each thread has numbers of two rows
            const unsigned row = thread % 32 / 4 + k * 8;
            const float factor = has_keys ? factors.read_key[row] : factors.read_query[row];
#pragma unroll
            for (unsigned half = 0; half < 2; ++half) {
#pragma unroll
                for (unsigned i = k * 2; i < k * 2 + 2; ++i) {
                    product.sums[half][i] = values.sums[half][i] + factor * product.sums[half][i];
                }
            }
        }
        if (has_keys) {
            for_each_two(product, [&](const float *const sums, const unsigned row, const unsigned column) {
                store_two(&buffers.read[row, own_tile * size + column], sums[0], sums[1]);
            });
        }
        __syncthreads();

        if (has_keys) {
            Core changes;
            changes.add_product(Core::template load_a<false>(factors.changes, size),
                                load_columns(buffers.read, own_tile));
            for_each_two(changes, [&](const float *const sums, const unsigned row, const unsigned column) {
                const float factor = factors.write_key[row];
                store_two(&buffers.changes[0][row, own_tile * size + column], sums[0], sums[1]);
                store_two(&buffers.changes[1][row, own_tile * size + column], factor * sums[0], factor * sums[1]);
            });
        }
        const float decay = factors.decay;
#pragma unroll
        for (unsigned tile = 0; tile < num_tiles; ++tile) {
            for_each_sum(matrix[tile], [&](float &value, unsigned, unsigned) { value *= decay; });
        }
        __syncthreads();

        if (!has_keys) {
            product.add_product(Core::template load_a<false>(factors.results, size),
                                load_columns(buffers.changes[0], own_tile));
            for_each_two(product, [&](const float *const sums, const unsigned row, const unsigned column) {
                const unsigned i = group * size + row;
                if (i < num_tokens) {
                    float *const to = out + ((first_token + i) * token.value_heads + value_head) * n + first_column;
                    *reinterpret_cast<float2 *>(to + own_tile * size + column) = {sums[0], sums[1]};
                }
            });
        }
        const auto keys = Core::template load_a<true>(&rows[1][0, warp * size], rows[1].stride);
#pragma unroll
        for (unsigned tile = 0; tile < num_tiles; ++tile) {
            matrix[tile].add_product(keys, load_columns(buffers.changes[1], tile));
        }
        store_matrix();
        store_group(next, group + 1);
    }

    if (has_place) {
#pragma unroll
        for (unsigned tile = 0; tile < num_tiles; ++tile) {
            for_each_two(matrix[tile], [&](const float *const sums, const unsigned row, const unsigned column) {
                *reinterpret_cast<float2 *>(own_matrix + row * n + tile * size + column) = {sums[0], sums[1]};
            });
        }
    }
}

/**
 * @brief Remember the last tokens of each part, after linear_attention() has used the ones before them
 */
__device__ void store_recent(const lofi::NewLinearTokens<float> &token, const size_t num_parts) {
    constexpr unsigned mixed_tokens = lofi::MIXED_TOKENS;
    const size_t channels = (2 * token.key_heads + token.value_heads) * lofi::LINEAR_HEAD_SIZE;
    const size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const size_t channel = i % channels;
    const size_t before = i / channels % mixed_tokens; // The end
    const size_t part = i / channels / mixed_tokens;
    if (part >= num_parts || token.parts[part] + before >= token.parts[part + 1]) {
        return;
    }
    const size_t from = token.parts[part + 1] - 1 - before;
    if (token.place[from] < token.num_places) {
        const size_t row = token.place[from] * mixed_tokens + token.position[from] % mixed_tokens;
        token.recent[row * channels + channel] = token.queries_keys_values[from * token.distance + channel];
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
#define SIGMOID_MULTIPLY_KERNEL(NAME, T, TO)                                                                           \
    __global__ void NAME##_##T(TensorView<TO> out, TensorView<const T> x, TensorView<const TO> y,                      \
                               lofi::SigmoidMultiply func) {                                                           \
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
    __global__ void dropout_mask_##T(T *out, size_t size, uint64_t key, lofi::DropoutMask<T> func) {                   \
        fill_with_random(out, size, key, func);                                                                        \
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
                                             lofi::MatrixTimesVector<T, bf16> c, const bf16 *x, size_t n,              \
                                             unsigned team) {                                                          \
        multiply_with_vector(a, b, c, x, n, team);                                                                     \
    }                                                                                                                  \
    GATED_MULTIPLY_KERNEL(gated_multiply_with_vector, T, T, const bf16 *)                                              \
    GATED_MULTIPLY_KERNEL(gated_multiply_with_vector_to_bf16, T, bf16, const bf16 *)                                   \
    KERNEL_1(add_number, T, lofi::AddNumber<T>)                                                                        \
    KERNEL_1(multiply_number, T, lofi::MultiplyNumber<T>)                                                              \
    KERNEL_1(number_subtract, T, lofi::NumberSubtract<T>)                                                              \
    KERNEL_1(number_divide, T, lofi::NumberDivide<T>)                                                                  \
    KERNEL_1(pow, T, lofi::Pow<T>)                                                                                     \
    KERNEL_1(exp, T, lofi::Exp)                                                                                        \
    KERNEL_1(log, T, lofi::Log)                                                                                        \
    KERNEL_1(tanh, T, lofi::Tanh)                                                                                      \
    KERNEL_1(erf, T, lofi::Erf)                                                                                        \
    KERNEL_1(relu, T, lofi::Relu)                                                                                      \
    KERNEL_1(gelu, T, lofi::Gelu)                                                                                      \
    KERNEL_1(silu, T, lofi::Silu)                                                                                      \
    KERNEL_2(add, T, lofi::Add)                                                                                        \
    KERNEL_2(subtract, T, lofi::Subtract)                                                                              \
    KERNEL_2(multiply, T, lofi::Multiply)                                                                              \
    KERNEL_2(divide, T, lofi::Divide)                                                                                  \
    KERNEL_2(relu_gradient, T, lofi::ReluGradient)                                                                     \
    KERNEL_2(gelu_gradient, T, lofi::GeluGradient)                                                                     \
    KERNEL_2(silu_gradient, T, lofi::SiluGradient)                                                                     \
    ROW_KERNEL_2(softmax, T, lofi::Softmax)                                                                            \
    ROW_KERNEL_3(softmax_gradient, T, lofi::SoftmaxGradient)                                                           \
    ROW_KERNEL_2(log_softmax, T, lofi::LogSoftmax)                                                                     \
    ROW_KERNEL_3(log_softmax_gradient, T, lofi::LogSoftmaxGradient)                                                    \
    SILU_MULTIPLY_KERNEL(silu_multiply, T, T)                                                                          \
    SILU_MULTIPLY_KERNEL(silu_multiply_to_bf16, T, bf16)                                                               \
    SIGMOID_MULTIPLY_KERNEL(sigmoid_multiply, T, T)                                                                    \
    SIGMOID_MULTIPLY_KERNEL(sigmoid_multiply_to_bf16, T, bf16)                                                         \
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
#define ATTENTION_KERNELS(OF, IN, N)                                                                                   \
    __global__ void attention_parts##OF##_float(IN *out, AttentionPart<float, N> *parts,                               \
                                                lofi::NewTokens<float, IN> token, size_t num_parts,                    \
                                                IndexError *error) {                                                   \
        attention_parts<N>(out, parts, token, num_parts, error);                                                       \
    }                                                                                                                  \
    __global__ void store_in_cache##OF##_float(lofi::NewTokens<float, IN> token, size_t first_token,                   \
                                               size_t num_tokens, IndexError *error) {                                 \
        store_in_cache<N>(token, first_token, num_tokens, error);                                                      \
    }                                                                                                                  \
    __global__ void attention_of_group##OF##_float(IN *out, lofi::NewTokens<float, IN> token, size_t num_groups) {     \
        attention_of_group<N>(out, token, num_groups);                                                                 \
    }

extern "C" {
KERNELS(float)
KERNELS(double)
BASIC_KERNELS(bf16)
ALIGNED_RMS_NORMALIZE_KERNEL(aligned_rms_normalize, float)
ALIGNED_RMS_NORMALIZE_KERNEL(aligned_rms_normalize_to_bf16, bf16)
__global__ void normalize_and_multiply_float(lofi::MatrixTimesVector<float, bf16> a,
                                             lofi::MatrixTimesVector<float, bf16> b,
                                             lofi::MatrixTimesVector<float, bf16> c, lofi::RowToNormalize x, size_t n) {
    normalize_and_multiply(a, b, c, x, n);
}
GATED_MULTIPLY_KERNEL(normalize_and_gated_multiply, float, float, lofi::RowToNormalize)
GATED_MULTIPLY_KERNEL(normalize_and_gated_multiply_to_bf16, float, bf16, lofi::RowToNormalize)
__global__ void add_and_normalize_to_bf16_float(float *sum, bf16 *normed, const float *x, const float *weight, size_t n,
                                                float eps) {
    add_and_normalize(sum, normed, x, weight, n, eps);
}
#define LINEAR_PARTS_KERNELS(OF, IN)                                                                                   \
    __global__ void prepare_linear_attention##OF##_float(lofi::NewLinearTokens<float> token,                           \
                                                         lofi::PreparedLinearTokens<IN> prepared) {                    \
        prepare_linear_attention(token, prepared);                                                                     \
    }                                                                                                                  \
    __global__ void linear_attention_of_parts##OF##_float(                                                             \
        float *out, lofi::NewLinearTokens<float> token, lofi::PreparedLinearTokens<IN> prepared, IndexError *error) {  \
        linear_attention_of_parts(out, token, prepared, error);                                                        \
    }
LINEAR_PARTS_KERNELS(, float)
LINEAR_PARTS_KERNELS(_of_bf16, bf16)

__global__ void linear_attention_float(float *out, lofi::NewLinearTokens<float> token, IndexError *error) {
    linear_attention(out, token, error);
}
__global__ void store_recent_float(lofi::NewLinearTokens<float> token, size_t num_parts) {
    store_recent(token, num_parts);
}
ATTENTION_KERNELS(, float, 128)
ATTENTION_KERNELS(_of_bf16, bf16, 128)
ATTENTION_KERNELS(_256, float, 256)
ATTENTION_KERNELS(_256_of_bf16, bf16, 256)
}
