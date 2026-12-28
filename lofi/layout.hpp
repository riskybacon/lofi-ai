/**
 * @brief Layouts on the CPU: exceptions instead of errors as return values, and printing
 *
 * The layouts themselves are in lofi/shared/tiles, which also works in CUDA kernels.
 */
#pragma once

#include <format>
#include <iomanip>
#include <ostream>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include <lofi/shared/tiles/layout.hpp>
#include <lofi/shared/tiles/tiles.hpp>
#include <lofi/util.hpp>

using std::ranges::views::zip;
using std::views::iota;
using std::views::join;
using std::views::transform;

using lofi::broadcast_extents;
using lofi::Dims;
using lofi::KeepDim;
using lofi::Layout;
using lofi::LayoutError;
using lofi::make_strides_row_major;
using lofi::MAX_RANK;
using lofi::num_elements;
using lofi::Range;
using lofi::TileBuffer;
using lofi::Tiles;
using lofi::unravel_index;
using lofi::View;

using extent_type = lofi::Extents;
using stride_type = lofi::Strides;

// In the namespace of the layouts, so that the compiler always finds them
namespace lofi {

template <typename T>
std::ostream &operator<<(std::ostream &out, const Dims<T> &dims) {
    out << "[";
    for (size_t i = 0; i < dims.size(); i++) {
        out << (i > 0 ? "," : "") << dims[i];
    }
    return out << "]";
}

inline std::ostream &operator<<(std::ostream &os, const Layout &t) {
    return os << "(extents=" << t.extents() << ", strides=" << t.strides() << ", offset=" << t.offset() << ")";
}

} // namespace lofi

/**
 * @brief Describe an error for the user
 */
inline std::string message(const LayoutError &error) {
    const auto text = [](const extent_type &extents) {
        std::ostringstream out;
        out << extents;
        return out.str();
    };
    const std::string extents = text(error.extents);
    const std::string new_extents = text(error.new_extents);

    switch (error.kind) {
        using enum LayoutError::Kind;
    case TooManyDimensions:
        return std::format("a layout can have at most {} dimensions", MAX_RANK);
    case TooManyElements:
        return std::format("extents `{}` have too many elements", extents);
    case DifferentRanks:
        return std::format("extents `{}` and their strides have different sizes", extents);
    case BelowZero:
        return std::format("the strides or the offset of extents `{}` go below index 0", extents);
    case WrongAxis:
        return std::format("axis {} is out of range for extents `{}`", error.axis, extents);
    case WrongIndex:
        return std::format("index {} is out of range for axis {} of extents `{}`", error.value, error.axis, extents);
    case WrongRange:
        return std::format("slice: {} to {} is not a range of axis {} of extents `{}`", error.range.start,
                           error.range.stop, error.axis, extents);
    case WrongNumberOfIndexes:
        return std::format("got {} indexes or ranges for extents `{}`", error.value, extents);
    case CannotBroadcast:
        return std::format("cannot broadcast from `{}` to `{}`", extents, new_extents);
    case WrongSize:
        return std::format("cannot view extents `{}` as `{}`, because they have different numbers of elements", extents,
                           new_extents);
    case NeedsCopy:
        return std::format("cannot view extents `{}` as `{}` without copying the elements", extents, new_extents);
    case NotOneElement:
        return std::format("item: expected 1 element, but extents `{}` have {}", extents, num_elements(error.extents));
    case WrongRank:
        return std::format("expected {} dimensions, but got extents `{}`", error.value, extents);
    }
    std::unreachable();
}

/**
 * @brief The value of a result, or an exception if there is none
 */
template <typename T>
T or_throw(const lofi::Result<T> &result) {
    if (result) {
        return *result;
    }
    if (result.error().kind == LayoutError::Kind::WrongIndex) {
        throw std::out_of_range(message(result.error()));
    }
    throw std::invalid_argument(message(result.error()));
}

inline void throw_unequal_extents(const extent_type &actual, const extent_type &expected, const char *file,
                                  const int line) {
    std::stringstream ss;
    ss << "[" << file << ":" << line << "]: Expected extents=" << expected << ", got " << actual;
    throw std::invalid_argument(ss.str());
}

inline void _assert_equal_extents(const extent_type &actual, const extent_type &expected, const char *file,
                                  const int line) {
    if (actual != expected) {
        throw_unequal_extents(actual, expected, file, line);
    }
}

#define assert_equal_extents(a, b) _assert_equal_extents(a, b, __FILE__, __LINE__)

inline void print_indexes(std::ostream &os, const Layout &t, const size_t indent, const size_t width) {
    const size_t n = t.extents(0);

    os << "[";
    if (t.rank() == 1) {
        for (const auto [i, t_i] : zip(iota(static_cast<size_t>(0), n), t)) {
            os << std::setw(width) << t_i;
            if (i < n - 1) {
                os << ", ";
            }
        }
        os << "]";
    } else {
        for (size_t i = 0; i < n; ++i) {
            print_indexes(os, or_throw(t.select(0, i)), indent + 1, width);
            if (i < n - 1) {
                os << ",\n" << std::string(indent + 1, ' ');
            }
        }
        os << "]";
    }
}

inline void print_indexes(std::ostream &os, const Layout &t) {
    size_t size = t.size();
    size_t width = 0;
    while (size > 0) {
        size /= 10;
        width++;
    }

    print_indexes(os, t, 0, width);
    os << "\n";
}
