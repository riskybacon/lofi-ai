/**
 * @brief Several numbers that the CPU computes at once
 */
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <type_traits>
#include <utility>

#include <lofi/shared/functions.hpp>

/**
 * @brief The same as std::exp(x), but the compiler can turn it into vector instructions
 *
 * With x = n * ln(2) + r, where n is an integer, exp(x) is 2^n * exp(r). A floating point number stores n in its
 * bits. Because |r| is at most ln(2) / 2, the Taylor series 1 + r + r^2 / 2! + r^3 / 3! + ... is exact enough after
 * r^7 / 7!: the next term is less than a tenth of the distance between two floats.
 *
 * The result is at most 0.94 such distances away from the exact one, measured with all floats. It is 1.23 if the
 * compiler can't use one instruction for x * y + z, like on x86 by default. std::exp has 0.51. All other results are
 * the same: exp(0) is 1, large ones become infinity, small ones become subnormal and then 0, and NaN stays NaN.
 */
constexpr float fast_exp(const float x) {
    // exp(x) is 0 below min and infinity above max. NaN stays NaN. The limits are variables, because the compiler
    // made branches for literals, and then no vector instructions.
    constexpr float min = -104;
    constexpr float max = 89;
    const float clamped = std::min(std::max(x, min), max);

    // Floats of this size have no digits after the point, so adding it rounds, and n is in the last bits of the sum
    constexpr float shift = 3 << 22;
    const float shifted = clamped * std::numbers::log2e_v<float> + shift;
    const float n = shifted - shift;

    // ln(2) as the sum of two floats. The first one has so few digits that n * ln2_high is exact.
    constexpr float ln2_high = 0x1.62e4p-1f;
    constexpr float ln2_low = 0x1.7f7d1cp-20f;
    const float r = clamped - n * ln2_high - n * ln2_low;

    constexpr std::array inverse_factorials = {1.0f,      1.0f,       1 / 2.0f,   1 / 6.0f,
                                               1 / 24.0f, 1 / 120.0f, 1 / 720.0f, 1 / 5040.0f};
    float exp_r = inverse_factorials[7];
    for (size_t k = 7; k-- > 0;) {
        exp_r = exp_r * r + inverse_factorials[k];
    }

    // 2^i has the bits (i + 127) << 23. This multiplies twice, because 2^n can be too large or too small for a float.
    const uint32_t exponents = std::bit_cast<uint32_t>(shifted) - std::bit_cast<uint32_t>(shift) + 2 * 127;
    const uint32_t half = exponents / 2;
    return exp_r * std::bit_cast<float>(half << 23) * std::bit_cast<float>((exponents - half) << 23);
}

/**
 * @brief N neighboring numbers, which can be used like a single one in the formulas of lofi/shared/row_functions.hpp
 *
 * Each operation is a loop with a fixed size, which the compiler turns into vector instructions. It has the same
 * size and alignment as an array, so that at() can use elements of a tensor without copying them.
 */
template <typename T, size_t N>
struct Simd {
    using value_type = T;
    static constexpr size_t size = N;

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
     * @brief The same for functions that the compiler can't turn into vector instructions, like std::log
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

    /**
     * @brief For double, fast_exp() would need so many terms that it was slower than std::exp
     */
    friend Simd exp(const Simd &x) {
        if constexpr (std::is_same_v<T, float>) {
            return map(fast_exp, x);
        } else {
            return call([](const T x) { return std::exp(x); }, x);
        }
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
