#pragma once

#include <expected>

#include <lofi/shared/tiles/dims.hpp>

namespace lofi {

/**
 * @brief Why a layout can't be made, or an element can't be found
 *
 * Kernels can't throw exceptions, so functions that can fail return this instead. It only has
 * numbers. On the CPU, or_throw() in lofi/layout.hpp makes an exception with a message from it.
 */
struct LayoutError {
    enum class Kind {
        TooManyDimensions,
        TooManyElements,
        DifferentRanks,
        BelowZero,
        WrongAxis,
        WrongIndex,
        WrongRange,
        WrongNumberOfIndexes,
        CannotBroadcast,
        WrongSize,
        NeedsCopy,
        NotOneElement,
        WrongRank,
    };

    Kind kind;
    Extents extents{};     //< The extents of the layout
    Extents new_extents{}; //< The extents that it should have got
    size_t axis = 0;       //< The dimension with the mistake
    ssize_t value = 0;     //< The wrong index or number
    Range range{};         //< The wrong range

    constexpr bool operator==(const LayoutError &) const = default;
};

/**
 * @brief A value, or the reason why there is none. Check it before you use the value with `*`.
 */
template <typename T>
using Result = std::expected<T, LayoutError>;

} // namespace lofi
