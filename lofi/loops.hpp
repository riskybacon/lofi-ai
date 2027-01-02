#pragma once
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <omp.h>

#include <lofi/device.hpp>
#include <lofi/layout.hpp>
#include <lofi/shared/functions.hpp>
#include <lofi/shared/random.hpp>
#include <lofi/shared/row_functions.hpp>
#include <lofi/simd.hpp>

using lofi::Row;

/**
 * @brief One dimension of a loop over N layouts
 */
template <size_t N>
struct LoopDim {
    size_t size = 1;
    std::array<ssize_t, N> strides{};
};

/**
 * @brief The dimensions of a loop over several layouts with the same extents, starting with the last one
 *
 * Dimensions that are next to each other in all layouts are joined, and dimensions of size 1 are
 * left out. A scalar still gets one dimension, so there is always at least one.
 */
template <size_t N>
Dims<LoopDim<N>> loop_dims(const Layout (&layouts)[N]) {
    Dims<LoopDim<N>> dims;
    for (size_t axis = layouts[0].rank(); axis-- > 0;) {
        LoopDim<N> dim{layouts[0].extents(axis)};
        if (dim.size == 1) {
            continue;
        }

        bool joined = dims.size() > 0;
        for (size_t k = 0; k < N; ++k) {
            dim.strides[k] = layouts[k].strides(axis);
            joined = joined && dim.strides[k] == dims.back().strides[k] * static_cast<ssize_t>(dims.back().size);
        }

        if (joined) {
            dims.back().size *= dim.size;
        } else {
            dims.push_back(dim);
        }
    }

    if (dims.size() == 0) {
        dims.push_back({});
    }
    return dims;
}

/**
 * @brief Walk through several layouts with the same extents at the same time, one row at a time
 *
 * This visits the elements in the same order as the iterators of the layouts, but leaves the loop
 * over a row to func, where the compiler can optimize it. Rows are as long as possible: if all layouts
 * are row by row and without gaps, there is only one.
 *
 * @param func Called as func(offsets, strides, n). Element i of the row has the index
 *             offsets[k] + i * strides[k] in layout k, and the row has n elements.
 */
template <size_t N, typename Func>
void for_each_row(const Layout (&layouts)[N], Func func) {
    std::array<ssize_t, N> offsets;
    for (size_t k = 0; k < N; ++k) {
        assert_equal_extents(layouts[k].extents(), layouts[0].extents());
        offsets[k] = layouts[k].offset();
    }

    if (layouts[0].size() == 0) {
        return;
    }

    const auto dims = loop_dims(layouts);
    const auto move = [&](const size_t d, const ssize_t steps) {
        for (size_t k = 0; k < N; ++k) {
            offsets[k] += steps * dims[d].strides[k];
        }
    };

    std::array<size_t, MAX_RANK> index{};
    while (true) {
        func(std::as_const(offsets), dims[0].strides, dims[0].size);

        // Move to the next row. At the end of a dimension, go back to its start and move in the next one.
        size_t d = 1;
        for (; d < dims.size() && ++index[d] == dims[d].size; ++d) {
            index[d] = 0;
            move(d, 1 - static_cast<ssize_t>(dims[d].size));
        }
        if (d == dims.size()) {
            return;
        }
        move(d, 1);
    }
}

/**
 * @brief Call func(a, b, ...) with element i of each row, for all i below n
 */
template <typename Func, typename... T>
void for_each_in_rows(const size_t n, Func func, const Row<T>... rows) {
    if (((rows.stride == 1) && ...)) {
        // The same loop, but the compiler can use vector instructions
        for (size_t i = 0; i < n; ++i) {
            func(rows.data[i]...);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            func(rows[i]...);
        }
    }
}

/**
 * @brief An array on a device, and which of its elements to use in which order
 *
 * The loops below only take elements on the CPU, so using them for memory of the GPU doesn't compile.
 */
template <typename T, Device D = Device::CPU>
struct Elements {
    T *data;
    Layout layout;

    Elements broadcast(const extent_type &extents) const { return {data, or_throw(layout.broadcast(extents))}; }

    /**
     * @brief Part i of n parts, divided along an axis
     */
    Elements part(const size_t axis, const size_t i, const size_t n) const {
        Dims<Range> range;
        for (size_t before = 0; before < axis; ++before) {
            range.push_back({0, layout.extents(before)});
        }
        range.push_back({layout.extents(axis) * i / n, layout.extents(axis) * (i + 1) / n});
        return {data, or_throw(layout.slice(range))};
    }
};

/**
 * @brief Call func(a, b, ...) with the elements at each position of several arrays with the same extents
 *
 * The arguments are references, so func can change the elements.
 */
template <typename Func, typename... T>
    requires std::invocable<const Func &, T &...>
void for_each_element(Func func, const Elements<T> &...arrays) {
    [&]<size_t... K>(std::index_sequence<K...>) {
        for_each_row({arrays.layout...}, [&](const auto &offsets, const auto &strides, const size_t n) {
            for_each_in_rows(n, func, Row{arrays.data + offsets[K], strides[K]}...);
        });
    }(std::index_sequence_for<T...>{});
}

/**
 * @brief y += x for each element. If x has more bits than y, the sum is only rounded once.
 */
template <typename T, typename From>
void add_elements(const Elements<T> &y, const Elements<From> &x) {
    using Sum = std::conditional_t<(sizeof(From) > sizeof(T)), From, T>;
    for_each_element([](T &y, const From &x) { y = static_cast<T>(static_cast<Sum>(y) + static_cast<Sum>(x)); }, y, x);
}

/**
 * @brief out = the elements of x as another type
 */
template <typename To, typename From>
void convert_elements(const Elements<To> &out, const Elements<From> &x) {
    for_each_element([](To &out, const From &x) { out = static_cast<To>(x); }, out, x);
}

template <typename T>
void fill_elements(const Elements<T> &y, const T &value) {
    for_each_element([value](T &y) { y = value; }, y);
}

/**
 * @brief out = func(a random number) for each element, where func is a formula in lofi/shared/random.hpp
 *
 * @param out The elements of a new tensor, so there are no gaps between them
 */
template <typename Func, typename T>
void fill_with_random(const Func func, const uint64_t key, const Elements<T> &out) {
    const size_t size = out.layout.size();
    for (size_t i = 0; i < size; i += 4) {
        const auto random = lofi::random_numbers(key, i / 4);
        for (size_t k = 0; k < std::min<size_t>(4, size - i); ++k) {
            out.data[i + k] = func(random[k]);
        }
    }
}

/**
 * @brief The same as for_each_element(), but on all cores if there are many elements
 *
 * This is only faster if func is slow, like std::exp(). For a sum, starting the threads takes longer
 * than the work. func must not change the same element at two positions, because two threads could
 * then do so at the same time.
 */
template <typename Func, typename... T>
    requires std::invocable<const Func &, T &...>
void for_each_element_parallel(Func func, const Elements<T> &...arrays) {
    const extent_type extents = std::get<0>(std::tie(arrays...)).layout.extents();
    if (num_elements(extents) < 1000) {
        for_each_element(func, arrays...);
        return;
    }

    // One part for each thread, along the largest dimension
    const size_t axis = std::ranges::max_element(extents) - extents.begin();
    const int num_parts = omp_get_max_threads();
    const auto run_part = [&](const int i) { for_each_element(func, arrays.part(axis, i, num_parts)...); };
#pragma omp parallel for
    for (int i = 0; i < num_parts; ++i) {
        run_part(i);
    }
}

/**
 * @brief out = func(x...) for each element
 */
template <typename Func, typename Out, typename... In>
void compute_elements(Func func, const Elements<Out> &out, const Elements<In> &...x) {
    for_each_element([func](Out &out, const In &...x) { out = func(x...); }, out, x...);
}

/**
 * @brief x = func(x, y...) for each element
 */
template <typename Func, typename T, typename... In>
void update_elements(Func func, const Elements<T> &x, const Elements<In> &...y) {
    for_each_element([func](T &x, const In &...y) { x = func(x, y...); }, x, y...);
}

/**
 * @brief For each index in extents, where the element of x is that index 0 selects along an axis
 *
 * The elements that other indexes select follow at the distance x.strides(axis).
 */
inline Layout first_selected(const Layout &x, const size_t axis, const extent_type &extents) {
    if (extents.size() != x.rank()) {
        std::stringstream ss;
        ss << "can't select from extents `" << x.extents() << "` with indexes with extents `" << extents << "`";
        throw std::invalid_argument(ss.str());
    }
    Dims<Range> firsts;
    for (size_t i = 0; i < extents.size(); ++i) {
        firsts.push_back({0, i == axis ? 1 : extents[i]});
    }
    return or_throw(or_throw(x.slice(firsts)).broadcast(extents));
}

/**
 * @brief Call func(y, x) for each element of y, and the element of x that index selects for it along an axis
 *
 * With three dimensions and axis 1, y[i][j][k] belongs to x[i][index[i][j][k]][k]. An element of x can
 * be selected more than once. Each index is checked before it is used.
 */
template <typename Func, typename Y, typename X>
void for_each_selected(Func func, const Elements<Y> &y, const Elements<X> &x, const size_t axis,
                       const Elements<size_t> &index) {
    const Layout x_firsts = first_selected(x.layout, axis, index.layout.extents());
    const ssize_t stride = x.layout.strides(axis);
    const size_t size = x.layout.extents(axis);

    const auto distance = [=](const size_t i) {
        if (i >= size) {
            std::stringstream ss;
            ss << "index " << i << " is out of range for axis " << axis << " with " << size << " elements";
            throw std::out_of_range(ss.str());
        }
        return static_cast<ssize_t>(i) * stride;
    };

    for_each_row({y.layout, x_firsts, index.layout}, [&](const auto &offsets, const auto &strides, const size_t n) {
        const Row y_row{y.data + offsets[0], strides[0]};
        const Row x_row{x.data + offsets[1], strides[1]};
        const Row index_row{index.data + offsets[2], strides[2]};
        if (index_row.stride == 0) {
            // One index for the whole row, so it is enough to look it up once
            for_each_in_rows(n, func, y_row, Row{x_row.data + distance(index_row[0]), x_row.stride});
        } else {
            for (size_t i = 0; i < n; ++i) {
                func(y_row[i], (&x_row[i])[distance(index_row[i])]);
            }
        }
    });
}

/**
 * @brief The same elements of N neighboring rows, see compute_rows()
 */
template <typename T, size_t N>
struct SimdRow {
    T *data;
    ssize_t stride;

    Simd<T, N> &operator[](const size_t i) const { return Simd<T, N>::at(data + static_cast<ssize_t>(i) * stride); }
};

template <typename T>
constexpr T larger(const T &x, const T &max) {
    return lofi::is_new_max(x, max) ? x : max;
}

/**
 * @brief How a formula in lofi/shared/row_functions.hpp works along a row on the CPU
 */
struct RowLoop {
    size_t n;

    template <typename Func>
    void for_each(const Func &func) const {
        for (size_t i = 0; i < n; ++i) {
            func(i);
        }
    }

    template <typename Func>
    void once(const Func &func) const {
        func();
    }

    /**
     * @brief Adds up 8 sums at the same time, so that the compiler can use vector instructions, unless a Simd has
     *        several numbers already.
     */
    template <typename Func>
    auto sum(const Func &func) const {
        using T = std::remove_cvref_t<decltype(func(0))>;
        constexpr size_t num_sums = T::size == 1 ? 8 : 1;
        std::array<T, num_sums> sums{};
        size_t i = 0;
        for (; i + num_sums <= n; i += num_sums) {
            for (size_t j = 0; j < num_sums; ++j) {
                sums[j] += func(i + j);
            }
        }
        T sum = 0;
        for (; i < n; ++i) {
            sum += func(i);
        }
        for (const T &x : sums) {
            sum += x;
        }
        return sum;
    }

    template <typename Func>
    auto mean(const Func &func) const {
        const auto total = sum(func);
        return total / static_cast<decltype(total)::value_type>(n);
    }

    template <typename Func>
    auto max(const Func &func) const {
        std::remove_cvref_t<decltype(func(0))> max = func(0);
        for (size_t i = 1; i < n; ++i) {
            max = larger(func(i), max);
        }
        return max;
    }
};

/**
 * @brief The first element of each row along an axis
 */
template <typename T, Device D>
Elements<T, D> first_of_rows(const size_t axis, const Elements<T, D> &x) {
    return {x.data, or_throw(x.layout.select(axis, 0, KeepDim::True))};
}

template <typename T, Device D>
bool has_gaps_along(const size_t axis, const Elements<T, D> &x) {
    return x.layout.extents(axis) > 1 && x.layout.strides(axis) != 1;
}

/**
 * @brief The rows of an array along an axis, where the next row is always at the same distance
 */
template <typename T>
struct Rows {
    T *data;
    ssize_t next_row;
    ssize_t stride;
    size_t size; //< Of a row. Can be 1 for values that belong to the whole row.

    T *first(const size_t row) const { return data + static_cast<ssize_t>(row) * next_row; }
};

/**
 * @brief Call a formula from lofi/shared/row_functions.hpp for N rows at once, as often as possible
 *
 * The rows of all results have to be next to each other. For inputs where they aren't, like in a transposed matrix,
 * this first copies the elements of the N rows to a buffer.
 *
 * @return The first row that is left
 */
template <size_t N, typename Func, typename T, size_t NumArrays>
size_t compute_neighboring_rows(const Func &func, const size_t n, size_t row, const size_t num_rows,
                                const std::array<Rows<T>, NumArrays> &arrays) {
    std::vector<T> buffer;
    for (; row + N <= num_rows; row += N) {
        const auto neighbors = [&](const size_t k) -> SimdRow<T, N> {
            const Rows<T> &x = arrays[k];
            if (x.next_row == 1) {
                return {x.first(row), x.stride};
            }
            buffer.resize(NumArrays * n * N);
            T *const copy = buffer.data() + k * n * N;
            for (size_t i = 0; i < x.size; ++i) {
                const T *const from = x.first(row) + static_cast<ssize_t>(i) * x.stride;
                for (size_t j = 0; j < N; ++j) {
                    copy[i * N + j] = from[static_cast<ssize_t>(j) * x.next_row];
                }
            }
            return {copy, N};
        };
        [&]<size_t... K>(std::index_sequence<K...>) {
            func(RowLoop{n}, neighbors(K)...);
        }(std::make_index_sequence<NumArrays>{});
    }
    return row;
}

/**
 * @brief Call a formula from lofi/shared/row_functions.hpp for each row along an axis
 *
 * If the elements of a row are next to each other, this computes one row after the other. If they aren't, like in the
 * columns of a matrix, it computes several rows at once. One after the other would go through the whole memory for
 * each row, and could not use vector instructions. This was up to 5 times slower.
 *
 * A single row uses a Simd with one number, so that exp() and the others are the same functions for all rows.
 *
 * @param arrays The arguments of the formula. They have the same extents, but can have only one element along
 *               the axis, for values that belong to the whole row.
 */
template <typename Func, typename T, std::same_as<Elements<T>>... Others>
void compute_rows(const Func &func, const size_t axis, const Elements<T> &out, const Others &...others) {
    if (out.layout.size() == 0) {
        return;
    }
    const auto compute = [&]<size_t... K>(std::index_sequence<K...>, const auto &...x) {
        const size_t n = out.layout.extents(axis);
        const bool has_gaps = (has_gaps_along(axis, x) || ...);
        for_each_row({first_of_rows(axis, x).layout...},
                     [&](const auto &offsets, const auto &next_row, const size_t num_rows) {
                         const std::array arrays{Rows<T>{x.data + offsets[K], next_row[K], x.layout.strides(axis),
                                                         x.layout.extents(axis)}...};
                         size_t row = 0;
                         if (has_gaps && ((K >= Func::num_results || next_row[K] == 1) && ...)) {
                             row = compute_neighboring_rows<16>(func, n, row, num_rows, arrays);
                             row = compute_neighboring_rows<4>(func, n, row, num_rows, arrays);
                         }
                         for (; row < num_rows; ++row) {
                             if (has_gaps) {
                                 func(RowLoop{n}, SimdRow<T, 1>{arrays[K].first(row), arrays[K].stride}...);
                             } else {
                                 func(RowLoop{n}, &Simd<T, 1>::at(arrays[K].first(row))...);
                             }
                         }
                     });
    };
    compute(std::index_sequence_for<T, Others...>{}, out, others...);
}

/**
 * @brief Copy elements that are both on the CPU
 */
template <typename T>
void copy_elements(const Elements<T> &to, const Elements<T> &from) {
    compute_elements(lofi::Copy{}, to, from);
}

/**
 * @brief out = the elements of x that index selects along an axis, see for_each_selected()
 */
template <typename T>
void gather_elements(const Elements<T> &out, const Elements<T> &x, const size_t axis, const Elements<size_t> &index) {
    for_each_selected([](T &out, const T &x) { out = x; }, out, x, axis, index);
}

/**
 * @brief Add g to the elements of x that index selects along an axis. An element can be selected more than once.
 */
template <typename T>
void scatter_add_elements(const Elements<T> &x, const Elements<T> &g, const size_t axis,
                          const Elements<size_t> &index) {
    for_each_selected([](const T &g, T &x) { x += g; }, g, x, axis, index);
}

/**
 * @brief Replace the elements of x that index selects along an axis
 */
template <typename T>
void index_copy_elements(const Elements<T> &x, const Elements<T> &y, const size_t axis, const Elements<size_t> &index) {
    for_each_selected([](const T &y, T &x) { x = y; }, y, x, axis, index);
}

/**
 * @brief The index of the largest element along an axis, and of the first one if there are several
 *
 * @param out Has the extents of x, but only one element along the axis
 */
template <typename T>
void argmax_elements(const Elements<size_t> &out, const Elements<T> &x, const size_t axis) {
    const Layout firsts = or_throw(x.layout.select(axis, 0, KeepDim::True));
    const ssize_t stride = x.layout.strides(axis);
    const size_t n = x.layout.extents(axis);
    for_each_element(
        [n, stride](size_t &max, const T &first) {
            const Row x{&first, stride};
            max = 0;
            for (size_t i = 1; i < n; ++i) {
                if (lofi::is_new_max(x[i], x[max])) {
                    max = i;
                }
            }
        },
        out, Elements<T>{x.data, firsts});
}
