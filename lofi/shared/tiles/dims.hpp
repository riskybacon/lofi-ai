#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <ranges>

#include <sys/types.h>

namespace lofi {

/**
 * @brief The largest number of dimensions that a layout can have
 */
inline constexpr size_t MAX_RANK = 5;

/**
 * @brief One value for each dimension of a layout, such as its extents or strides
 *
 * Works like a std::vector with a capacity of MAX_RANK, but keeps its values inside of the object.
 * Copying it never allocates memory, so layouts can be copied freely, also to the GPU.
 *
 * Values that don't fit are left out, and too_long() is then true. All functions that make a layout
 * from it return an error in that case.
 */
template <typename T>
class Dims {
    std::array<T, MAX_RANK> values_{};
    unsigned size_ = 0;
    bool too_long_ = false;

  public:
    using value_type = T;

    constexpr Dims() = default;

    constexpr explicit Dims(const size_t size) { resize(size); }

    constexpr Dims(const std::initializer_list<T> values) {
        for (const T &value : values) {
            push_back(value);
        }
    }

    /**
     * @brief From a std::vector, std::array, std::span and so on
     */
    template <std::ranges::input_range Range>
        requires std::convertible_to<std::ranges::range_value_t<Range>, T> && (!std::same_as<Range, Dims>)
    constexpr Dims(const Range &values) {
        for (const auto &value : values) {
            push_back(static_cast<T>(value));
        }
    }

    constexpr size_t size() const { return size_; }
    constexpr bool too_long() const { return too_long_; }

    constexpr void push_back(const T &value) {
        if (size_ == MAX_RANK) {
            too_long_ = true;
            return;
        }
        values_[size_++] = value;
    }

    /**
     * @brief Change the number of dimensions. New values are 0.
     */
    constexpr void resize(const size_t size) {
        while (size_ > size) {
            values_[--size_] = T{};
        }
        while (size_ < size && !too_long_) {
            push_back(T{});
        }
    }

    // These don't check i, so it has to be below size()
    constexpr T &operator[](const size_t i) { return values_[i]; }
    constexpr const T &operator[](const size_t i) const { return values_[i]; }
    constexpr T &back() { return values_[size_ - 1]; }

    constexpr T *begin() { return values_.data(); }
    constexpr T *end() { return values_.data() + size_; }
    constexpr const T *begin() const { return values_.data(); }
    constexpr const T *end() const { return values_.data() + size_; }

    constexpr bool operator==(const Dims &other) const {
        return too_long_ == other.too_long_ && std::equal(begin(), end(), other.begin(), other.end());
    }
};

using Extents = Dims<size_t>;
using Strides = Dims<ssize_t>;

/**
 * @brief The elements of a dimension from start up to stop, without stop
 */
struct Range {
    size_t start = 0;
    size_t stop = 0;

    constexpr bool operator==(const Range &) const = default;
};

} // namespace lofi
