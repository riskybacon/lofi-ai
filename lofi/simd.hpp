/**
 * @brief Several numbers that the CPU computes at once
 */
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <utility>

#include <lofi/shared/functions.hpp>

/**
 * @brief N neighboring numbers, which can be used like a single one in the formulas of lofi/shared/row_functions.hpp
 *
 * Each operation is a loop with a fixed size, which the compiler turns into vector instructions. It has the same
 * size and alignment as an array, so that at() can use elements of a tensor without copying them.
 */
template <typename T, size_t N>
struct Simd {
    std::array<T, N> values;

    Simd() = default;

    /**
     * @brief N times the same number
     */
    constexpr Simd(const T &x) { values.fill(x); }

    static Simd &at(T *data) { return *reinterpret_cast<Simd *>(data); }

    /**
     * @brief func(x[i], ...) for each number
     */
    template <typename Func, typename... Others>
    static constexpr Simd map(const Func &func, const Others &...x) {
        Simd out;
        for (size_t i = 0; i < N; ++i) {
            out.values[i] = func(x.values[i]...);
        }
        return out;
    }

    /**
     * @brief The same for functions that the compiler can't turn into vector instructions, like std::exp
     *
     * Without a loop, because the CPU often doesn't predict the end of such a short one correctly. That made softmax
     * about 5% slower.
     */
    template <typename Func>
    static Simd call(const Func &func, const Simd &x) {
        return [&]<size_t... I>(std::index_sequence<I...>) {
            Simd out;
            ((out.values[I] = func(x.values[I])), ...);
            return out;
        }(std::make_index_sequence<N>{});
    }

    friend constexpr Simd operator+(const Simd &x, const Simd &y) {
        return map([](const T x, const T y) { return x + y; }, x, y);
    }
    friend constexpr Simd operator-(const Simd &x, const Simd &y) {
        return map([](const T x, const T y) { return x - y; }, x, y);
    }
    friend constexpr Simd operator*(const Simd &x, const Simd &y) {
        return map([](const T x, const T y) { return x * y; }, x, y);
    }
    friend constexpr Simd operator/(const Simd &x, const Simd &y) {
        return map([](const T x, const T y) { return x / y; }, x, y);
    }
    constexpr Simd &operator+=(const Simd &x) { return *this = *this + x; }
    constexpr Simd &operator/=(const Simd &x) { return *this = *this / x; }

    friend Simd exp(const Simd &x) {
        return call([](const T x) { return std::exp(x); }, x);
    }
    friend Simd log(const Simd &x) {
        return call([](const T x) { return std::log(x); }, x);
    }
    friend Simd sqrt(const Simd &x) {
        return map([](const T x) { return std::sqrt(x); }, x);
    }
    friend constexpr Simd larger(const Simd &x, const Simd &max) {
        return map([](const T x, const T max) { return lofi::is_new_max(x, max) ? x : max; }, x, max);
    }
};
