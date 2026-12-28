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
#include <iterator>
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
     * @brief The elements from a position on, up to a number of them along each axis. Less at the end of the array.
     */
    constexpr View part(const std::array<size_t, Rank> &start, const std::array<size_t, Rank> &size) const {
        View out = *this;
        for (size_t axis = 0; axis < Rank; ++axis) {
            const size_t left = start[axis] < extents_[axis] ? extents_[axis] - start[axis] : 0;
            out.extents_[axis] = std::min(size[axis], left);
            out.offset_ += static_cast<ssize_t>(start[axis]) * strides_[axis];
        }
        return out;
    }

    /**
     * @brief Remove the first elements along an axis, or all of them if there are fewer
     */
    constexpr void remove_first(const size_t axis, const size_t count) {
        extents_[axis] -= std::min(count, extents_[axis]);
        offset_ += static_cast<ssize_t>(count) * strides_[axis];
    }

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

  public:
    constexpr explicit Tiles(const View<Rank> &view) : view_(view) {}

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
         * @brief How far the next element along an axis is
         */
        constexpr ssize_t strides(const size_t axis) const { return view_.strides(axis); }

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
         * @brief Divide this tile into smaller ones, for example the tile of a block into one for each warp
         *
         *     const auto part = tile.template divide<16, 16>()[row, column];
         */
        template <size_t... Smaller>
            requires(sizeof...(Smaller) == Rank)
        constexpr Tiles<Smaller...> divide() const {
            return Tiles<Smaller...>(view_.part(start_, {Shape...}));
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

    /**
     * @brief Goes from one tile to the next one along an axis. It ends after the last tile, so it never leaves the
     * array.
     *
     * tiles[row, column] calculates where a tile starts and how much of the array is left. This only adds the distance
     * between two tiles, and subtracts the size of a tile from what is left.
     *
     * @tparam Axis Not an argument, because the compiler needs it to keep the numbers in registers
     */
    template <size_t Axis>
        requires(Axis < Rank)
    class Iterator {
        View<Rank> rest_; //< Starts with the current tile

      public:
        using value_type = Tile;
        using difference_type = std::ptrdiff_t;

        constexpr Iterator() = default;
        constexpr explicit Iterator(const View<Rank> &rest) : rest_(rest) {}

        constexpr Tile operator*() const { return Tile(rest_, {}); }

        constexpr Iterator &operator++() {
            rest_.remove_first(Axis, shape(Axis));
            return *this;
        }
        constexpr Iterator operator++(int) {
            const Iterator old = *this;
            ++*this;
            return old;
        }

        constexpr bool operator==(std::default_sentinel_t) const { return rest_.extents(Axis) == 0; }
    };

    template <size_t Axis>
    struct Range {
        Iterator<Axis> first;

        constexpr Iterator<Axis> begin() const { return first; }
        constexpr std::default_sentinel_t end() const { return {}; }
    };

    /**
     * @brief The tiles along an axis, one after the other
     *
     *     for (const auto tile : tiles.along<1>(row)) // tiles[row, 0], tiles[row, 1] and so on
     *
     * @param index The index of the tiles along each of the other axes. If there are no such tiles, all are empty.
     */
    template <size_t Axis, std::unsigned_integral... Index>
        requires(Axis < Rank && sizeof...(Index) + 1 == Rank)
    constexpr Range<Axis> along(const Index... index) const {
        const std::array<size_t, Rank> others{static_cast<size_t>(index)...};
        return [&]<size_t... I>(std::index_sequence<I...>) {
            return Range<Axis>{Iterator<Axis>(view_.part({(I == Axis ? 0 : others[I - (I > Axis)] * shape(I))...},
                                                         {(I == Axis ? view_.extents(I) : shape(I))...}))};
        }(std::make_index_sequence<Rank>{});
    }
};

/**
 * @brief Memory for a copy of one tile of a matrix, where the elements of a row are next to each other
 *
 * Unlike in a View, the strides are known at compile time. A tile that doesn't have such strides, or isn't in fast
 * memory, can be copied to a buffer first. In a kernel, this can be a __shared__ variable.
 *
 * @tparam Padding Unused elements after each row. Shared memory has 32 banks with 4 bytes each, and can only read one
 *                 address of a bank at once. If rows are a multiple of 128 bytes apart, all of them start in the same
 *                 bank. This made loads for tensor cores 7 times slower than with 16 more bytes for each row.
 */
template <typename T, size_t Rows, size_t Columns, size_t Padding = 0>
    requires(Rows > 0 && Columns > 0)
struct TileBuffer {
    static constexpr size_t rows = Rows;
    static constexpr size_t columns = Columns;
    static constexpr size_t stride = Columns + Padding; //< From one row to the next

    // Tensor cores can only load from some addresses, for example multiples of 16 bytes
    alignas(32) T data[Rows * stride];

    constexpr T &operator[](const size_t row, const size_t column) { return data[row * stride + column]; }
};

// So that they can be parameters of a kernel
static_assert(std::is_trivially_copyable_v<View<2>> && std::is_trivially_copyable_v<Tiles<2, 4>>);
static_assert(std::input_iterator<Tiles<2, 4>::Iterator<1>>);

} // namespace lofi
