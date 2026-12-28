/**
 * @brief Dividing arrays into tiles, for loops and kernels that have to be fast
 *
 * The number of dimensions and the shape of a tile are part of the type, so the compiler can turn an
 * index into the same few instructions as code written by hand. A Layout can't do that, because it
 * only knows its number of dimensions at run time. It is for the program around the loops.
 *
 * This isn't CUDA Tile (cuda::tiles). There, the compiler divides the work of a tile between threads.
 * Here, you do.
 */
#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

#include <lofi/shared/tiles/dims.hpp>
#include <lofi/shared/tiles/error.hpp>
#include <lofi/shared/tiles/layout.hpp>

namespace lofi {

/**
 * @brief A layout with a number of dimensions that is known at compile time
 *
 *     data[view[row, column]]
 */
template <size_t Rank>
class View {
    std::array<size_t, Rank> extents_{};
    std::array<ssize_t, Rank> strides_{};
    ssize_t offset_ = 0;

  public:
    static constexpr size_t rank = Rank;

    /**
     * @brief An error if the layout has another number of dimensions
     */
    static constexpr Result<View> create(const Layout &layout) {
        if (layout.rank() != Rank) {
            return std::unexpected(LayoutError{.kind = LayoutError::Kind::WrongRank,
                                               .extents = layout.extents(),
                                               .value = static_cast<ssize_t>(Rank)});
        }
        View out;
        out.offset_ = layout.offset();
        for (size_t axis = 0; axis < Rank; ++axis) {
            out.extents_[axis] = layout.extents(axis);
            out.strides_[axis] = layout.strides(axis);
        }
        return out;
    }

    constexpr size_t extents(const size_t axis) const { return extents_[axis]; }
    constexpr ssize_t strides(const size_t axis) const { return strides_[axis]; }

    /**
     * @brief Whether there is an element at this position
     */
    template <std::unsigned_integral... Position>
        requires(sizeof...(Position) == Rank)
    constexpr bool contains(const Position... position) const {
        return [&]<size_t... Axis>(std::index_sequence<Axis...>) {
            return ((position < extents_[Axis]) && ...);
        }(std::make_index_sequence<Rank>{});
    }

    /**
     * @brief The index of the element at a position. Doesn't check it, see contains().
     */
    template <std::integral... Position>
        requires(sizeof...(Position) == Rank)
    constexpr size_t operator[](const Position... position) const {
        return [&]<size_t... Axis>(std::index_sequence<Axis...>) {
            return static_cast<size_t>(offset_ + ((static_cast<ssize_t>(position) * strides_[Axis]) + ... + 0));
        }(std::make_index_sequence<Rank>{});
    }
};

/**
 * @brief Divides an array into tiles with the same shape
 *
 * An array with extents (4, 6) has 2 x 2 tiles with the shape (2, 4):
 *
 *     0 0 0 0 1 1         const auto tiles = Tiles<2, 4>::create(layout);
 *     0 0 0 0 1 1         const auto tile = (*tiles)[1, 0]; // The one with the number 2 here
 *     2 2 2 2 3 3         data[tile[0, 3]];                 // Its last element in the first row
 *     2 2 2 2 3 3
 *
 * Tiles at the end of a dimension can be smaller, and all others outside of the array are empty.
 */
template <size_t... Shape>
    requires((Shape > 0) && ...)
class Tiles {
    static constexpr size_t Rank = sizeof...(Shape);

    View<Rank> view_;

    // Not an array, because kernels would read it from memory. The compiler couldn't use it as a constant.
    static constexpr size_t shape(const size_t axis) {
        size_t out = 0;
        size_t i = 0;
        ((out = i++ == axis ? Shape : out), ...);
        return out;
    }

    constexpr explicit Tiles(const View<Rank> &view) : view_(view) {}

  public:
    static constexpr Result<Tiles> create(const Layout &layout) {
        return View<Rank>::create(layout).transform([](const View<Rank> &view) { return Tiles(view); });
    }

    constexpr const View<Rank> &view() const { return view_; }

    /**
     * @brief The number of tiles along an axis
     */
    constexpr size_t count(const size_t axis) const {
        return view_.extents(axis) / shape(axis) + (view_.extents(axis) % shape(axis) != 0);
    }

    /**
     * @brief Some of the elements of an array. Positions in a tile start at 0.
     */
    class Tile {
        View<Rank> view_;
        std::array<size_t, Rank> start_;

      public:
        constexpr Tile(const View<Rank> &view, const std::array<size_t, Rank> &start) : view_(view), start_(start) {}

        constexpr size_t extents(const size_t axis) const {
            const size_t all = view_.extents(axis);
            return start_[axis] < all ? std::min(shape(axis), all - start_[axis]) : 0;
        }

        /**
         * @brief Whether the array has an element at this position, which has to be inside of the shape
         */
        template <std::unsigned_integral... Position>
            requires(sizeof...(Position) == Rank)
        constexpr bool contains(const Position... position) const {
            return [&]<size_t... Axis>(std::index_sequence<Axis...>) {
                return view_.contains((start_[Axis] + position)...);
            }(std::make_index_sequence<Rank>{});
        }

        /**
         * @brief The index of the element at a position. Doesn't check it, see contains() and extents().
         */
        template <std::unsigned_integral... Position>
            requires(sizeof...(Position) == Rank)
        constexpr size_t operator[](const Position... position) const {
            return [&]<size_t... Axis>(std::index_sequence<Axis...>) {
                // With signed numbers, the compiler knows that the sum doesn't start again at 0. Otherwise it
                // couldn't use vector instructions for a loop over the positions.
                return view_[(static_cast<ssize_t>(start_[Axis]) + static_cast<ssize_t>(position))...];
            }(std::make_index_sequence<Rank>{});
        }

        /**
         * @brief Call func(position...) for each element, row by row
         */
        template <typename Func>
        constexpr void for_each(const Func &func) const {
            visit(func);
        }

      private:
        template <typename Func, std::same_as<size_t>... Position>
        constexpr void visit(const Func &func, const Position... position) const {
            constexpr size_t axis = sizeof...(Position);
            if constexpr (axis == Rank) {
                func(position...);
            } else {
                for (size_t i = 0, n = extents(axis); i < n; ++i) {
                    visit(func, position..., i);
                }
            }
        }
    };

    /**
     * @brief One of the tiles, for example tiles[row, column]. Empty if there is no such tile.
     */
    template <std::unsigned_integral... Index>
        requires(sizeof...(Index) == Rank)
    constexpr Tile operator[](const Index... index) const {
        return Tile(view_, {static_cast<size_t>(index) * Shape...});
    }
};

// So that they can be parameters of a kernel
static_assert(std::is_trivially_copyable_v<View<2>> && std::is_trivially_copyable_v<Tiles<2, 4>>);

} // namespace lofi
