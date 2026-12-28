/**
 * @brief Which elements of a buffer belong to an array with several dimensions, and in which order
 *
 * The same code runs on the CPU and in CUDA kernels. It therefore doesn't throw or allocate, and
 * doesn't use anything outside of this folder.
 */
#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

#include <lofi/shared/tiles/dims.hpp>
#include <lofi/shared/tiles/error.hpp>

namespace lofi {

enum class KeepDim { True, False };

/**
 * @brief The extents that both can be broadcast to
 */
constexpr Result<Extents> broadcast_extents(const Extents &a, const Extents &b) {
    const LayoutError error{.kind = LayoutError::Kind::CannotBroadcast, .extents = a, .new_extents = b};
    if (a.too_long() || b.too_long()) {
        return std::unexpected(LayoutError{.kind = LayoutError::Kind::TooManyDimensions});
    }

    const size_t rank = std::max(a.size(), b.size());
    Extents out(rank);
    for (size_t i = 0; i < rank; ++i) {
        // The last dimensions belong together. Missing ones at the front count as 1.
        const size_t extent_a = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
        const size_t extent_b = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
        if (extent_a != extent_b && extent_a != 1 && extent_b != 1) {
            return std::unexpected(error);
        }
        // Not the larger of the two, because an empty dimension stays empty
        out[i] = extent_a == 1 ? extent_b : extent_a;
    }
    return out;
}

/**
 * @brief The position in each dimension of element i, if the elements are counted row by row
 */
constexpr Extents unravel_index(size_t i, const Extents &extents) {
    Extents index(extents.size());
    for (size_t axis = extents.size(); axis-- > 0;) {
        index[axis] = i % extents[axis];
        i /= extents[axis];
    }
    return index;
}

/**
 * @brief The strides of elements that are stored row by row, without gaps
 */
constexpr Strides make_strides_row_major(const Extents &extents) {
    Strides strides(extents.size());
    size_t next_stride = 1;
    for (size_t axis = extents.size(); axis-- > 0;) {
        if (extents[axis] != 1) {
            strides[axis] = static_cast<ssize_t>(next_stride);
            next_stride *= extents[axis];
        }
    }
    return strides;
}

constexpr size_t num_elements(const Extents &extents) {
    size_t size = 1;
    for (const size_t extent : extents) {
        size *= extent;
    }
    return size;
}

/**
 * @brief Describes which elements of a buffer a view contains, and in which order
 *
 * Every layout is checked when it is created, and a view of a layout can only contain elements that
 * the layout also contains. It is therefore enough to check once that a buffer has at least
 * required_size() elements. After that, no index from the layout or from any view of it is outside
 * of the buffer.
 */
class Layout {
    Extents extents_;
    Strides strides_;
    ssize_t offset_ = 0;
    size_t size_ = 1; // Without dimensions, there is one element

    // Doesn't check anything. create() does.
    constexpr Layout(const Extents &extents, const Strides &strides, const ssize_t offset)
        : extents_(extents), strides_(strides), offset_(offset), size_(num_elements(extents)) {}

    constexpr std::unexpected<LayoutError> fail(LayoutError error) const {
        error.extents = extents_;
        return std::unexpected(error);
    }

    /**
     * @brief The strides that visit the elements in the same order with other extents, if there are any
     *
     * Works from the last dimension to the first. Dimensions that are next to each other in memory
     * act as one block. A block can be divided into new dimensions, but a new dimension can't cover
     * parts of two blocks, because the step between its elements would have to change on the way.
     */
    constexpr Result<Strides> view_strides(const Extents &new_extents) const {
        if (size() == 0) {
            return make_strides_row_major(new_extents);
        }

        // Dimensions of size 1 have no effect on the order
        const Layout src = squeeze();
        size_t src_axis = src.rank();
        size_t dst_axis = new_extents.size();
        Strides new_strides(new_extents.size());

        while (src_axis > 0) {
            --src_axis;
            const ssize_t stride = src.strides_[src_axis];
            size_t block_size = src.extents_[src_axis];
            while (src_axis > 0 && src.strides_[src_axis - 1] == stride * static_cast<ssize_t>(block_size)) {
                --src_axis;
                block_size *= src.extents_[src_axis];
            }

            size_t covered = 1;
            while (covered < block_size) {
                --dst_axis;
                if (new_extents[dst_axis] != 1) {
                    new_strides[dst_axis] = stride * static_cast<ssize_t>(covered);
                    covered *= new_extents[dst_axis];
                }
            }

            if (covered != block_size) {
                return fail({.kind = LayoutError::Kind::NeedsCopy, .new_extents = new_extents});
            }
        }

        return new_strides;
    }

  public:
    /**
     * @brief One element at index 0, without dimensions
     */
    constexpr Layout() = default;

    /**
     * @brief A layout for elements that are stored row by row, without gaps
     */
    static constexpr Result<Layout> create(const Extents &extents) {
        return create(extents, make_strides_row_major(extents), 0);
    }

    static constexpr Result<Layout> create(const Extents &extents, const Strides &strides, const ssize_t offset) {
        using Kind = LayoutError::Kind;
        const auto error = [&](const Kind kind) {
            return std::unexpected(LayoutError{.kind = kind, .extents = extents});
        };
        if (extents.too_long() || strides.too_long()) {
            return error(Kind::TooManyDimensions);
        }
        if (extents.size() != strides.size()) {
            return error(Kind::DifferentRanks);
        }

        constexpr auto max = static_cast<size_t>(std::numeric_limits<ssize_t>::max());
        const Layout out(extents, strides, offset);
        if (std::ranges::contains(extents, 0u)) {
            return out;
        }

        // The number of elements, and the first and last index, must not overflow
        size_t size = 1;
        ssize_t first = offset;
        ssize_t last = offset;
        for (size_t axis = 0; axis < extents.size(); ++axis) {
            if (extents[axis] > max / size) {
                return error(Kind::TooManyElements);
            }
            size *= extents[axis];

            const auto steps = static_cast<ssize_t>(extents[axis] - 1);
            const ssize_t stride = strides[axis];
            if (steps == 0 || stride == 0) {
                continue;
            }
            const ssize_t limit = static_cast<ssize_t>(max) / steps;
            if (stride > limit || stride < -limit) {
                return error(Kind::TooManyElements);
            }
            const ssize_t distance = steps * stride;
            if (distance > 0 && last > static_cast<ssize_t>(max) - distance) {
                return error(Kind::TooManyElements);
            }
            (distance > 0 ? last : first) += distance;
            if (first < 0) {
                return error(Kind::BelowZero);
            }
        }
        if (first < 0) {
            return error(Kind::BelowZero);
        }
        return out;
    }

    constexpr size_t rank() const { return extents_.size(); }
    constexpr size_t size() const { return size_; }
    constexpr ssize_t offset() const { return offset_; }
    constexpr const Extents &extents() const { return extents_; }
    constexpr const Strides &strides() const { return strides_; }

    // For one dimension. They don't check the axis, so it has to be below rank().
    constexpr size_t extents(const size_t axis) const { return extents_[axis]; }
    constexpr ssize_t strides(const size_t axis) const { return strides_[axis]; }

    /**
     * @brief The number of elements that a buffer needs, so that every index of this layout is inside of it
     *
     * Broadcast elements are shared, and a slice can skip elements, so this isn't the same as size().
     */
    constexpr size_t required_size() const {
        if (size_ == 0) {
            return 0;
        }
        ssize_t last = offset_;
        for (size_t axis = 0; axis < rank(); ++axis) {
            last += std::max<ssize_t>(0, strides_[axis] * static_cast<ssize_t>(extents_[axis] - 1));
        }
        return static_cast<size_t>(last) + 1;
    }

    /**
     * @brief Whether an element is repeated, because of a broadcast
     */
    constexpr bool has_repeats() const {
        if (size() == 0) {
            return false; // The strides of an empty layout can also be 0 without a broadcast
        }
        for (size_t axis = 0; axis < rank(); ++axis) {
            if (strides_[axis] == 0 && extents_[axis] > 1) {
                return true;
            }
        }
        return false;
    }

    /**
     * @brief Whether the elements are stored row by row, without gaps. Then they can be visited in one simple loop.
     */
    constexpr bool is_compact() const {
        size_t next_stride = 1;
        for (size_t axis = rank(); axis-- > 0;) {
            if (extents_[axis] != 1 && strides_[axis] != static_cast<ssize_t>(next_stride)) {
                return size() == 0;
            }
            next_stride *= extents_[axis];
        }
        return true;
    }

    constexpr bool operator==(const Layout &) const = default;

    /**
     * @brief A layout with the same extents for elements that are stored row by row, without gaps
     */
    constexpr Layout compact() const { return Layout(extents_, make_strides_row_major(extents_), 0); }

    /**
     * @brief Repeat dimensions of size 1, and add new ones at the front, to get the given extents
     */
    constexpr Result<Layout> broadcast(const Extents &new_extents) const {
        // If the common extents are different, then new_extents has a 1 where this layout has more
        // elements, and some of them would be lost.
        const auto common = broadcast_extents(extents_, new_extents);
        if (!common) {
            return std::unexpected(common.error());
        }
        if (*common != new_extents) {
            return fail({.kind = LayoutError::Kind::CannotBroadcast, .new_extents = new_extents});
        }

        // Repeated dimensions keep a stride of 0. A dimension of size 1 can have another stride, for
        // example if it is a slice, so the stride must not be copied.
        const size_t num_new = new_extents.size() - rank();
        Strides new_strides(new_extents.size());
        for (size_t axis = 0; axis < rank(); ++axis) {
            new_strides[num_new + axis] = extents_[axis] == new_extents[num_new + axis] ? strides_[axis] : 0;
        }
        return create(new_extents, new_strides, offset_);
    }

    /**
     * @brief Select a range of each dimension
     *
     * Unlike in PyTorch, a range that ends outside of the layout is an error. It is not shortened.
     *
     * @param ranges One for each dimension. Dimensions that are left out at the end are kept whole.
     */
    constexpr Result<Layout> slice(const Dims<Range> &ranges) const {
        if (ranges.too_long() || ranges.size() > rank()) {
            return fail({.kind = LayoutError::Kind::WrongNumberOfIndexes,
                         .value = static_cast<ssize_t>(ranges.size() + ranges.too_long())});
        }

        Extents new_extents = extents_;
        ssize_t new_offset = offset_;
        for (size_t axis = 0; axis < ranges.size(); ++axis) {
            const Range range = ranges[axis];
            if (range.stop < range.start || range.stop > extents_[axis]) {
                return fail({.kind = LayoutError::Kind::WrongRange, .axis = axis, .range = range});
            }
            new_extents[axis] = range.stop - range.start;
            new_offset += static_cast<ssize_t>(range.start) * strides_[axis];
        }
        return Layout(new_extents, strides_, new_offset);
    }

    /**
     * @brief One index of an axis, for example one row (axis 0) or column (axis 1)
     */
    constexpr Result<Layout> select(const size_t axis, const size_t index,
                                    const KeepDim keepdim = KeepDim::False) const {
        if (axis >= rank()) {
            return fail({.kind = LayoutError::Kind::WrongAxis, .axis = axis});
        }
        if (index >= extents_[axis]) {
            return fail({.kind = LayoutError::Kind::WrongIndex, .axis = axis, .value = static_cast<ssize_t>(index)});
        }

        Layout out = *this;
        out.extents_[axis] = 1;
        out.offset_ += static_cast<ssize_t>(index) * strides_[axis];
        out.size_ = num_elements(out.extents_);
        return keepdim == KeepDim::True ? out : out.squeeze({axis});
    }

    /**
     * @brief View the same elements, in the same order, with other extents
     *
     * This never copies. It is an error if there are no strides that visit the elements in the right
     * order, for example when flattening some of the columns of a matrix. The elements then have to be
     * copied first.
     */
    constexpr Result<Layout> view(const Extents &new_extents) const {
        // Also checks the extents, whose number of elements could overflow
        const auto checked = create(new_extents);
        if (!checked) {
            return checked;
        }
        if (checked->size() != size()) {
            return fail({.kind = LayoutError::Kind::WrongSize, .new_extents = new_extents});
        }
        return view_strides(new_extents).transform([&](const Strides &new_strides) {
            return Layout(new_extents, new_strides, offset_);
        });
    }

    /**
     * @brief Swap two dimensions
     */
    constexpr Result<Layout> transpose(const size_t axis0, const size_t axis1) const {
        if (axis0 >= rank() || axis1 >= rank()) {
            return fail({.kind = LayoutError::Kind::WrongAxis, .axis = std::max(axis0, axis1)});
        }
        Layout out = *this;
        std::swap(out.extents_[axis0], out.extents_[axis1]);
        std::swap(out.strides_[axis0], out.strides_[axis1]);
        return out;
    }

    /**
     * @brief Remove all dimensions of size 1
     */
    constexpr Layout squeeze() const {
        Extents new_extents;
        Strides new_strides;
        for (size_t axis = 0; axis < rank(); ++axis) {
            if (extents_[axis] != 1) {
                new_extents.push_back(extents_[axis]);
                new_strides.push_back(strides_[axis]);
            }
        }
        return Layout(new_extents, new_strides, offset_);
    }

    /**
     * @brief Remove the given dimensions if they have size 1
     *
     * Like in PyTorch, a dimension of another size is kept.
     */
    constexpr Result<Layout> squeeze(const Dims<size_t> &axes) const {
        for (const size_t axis : axes) {
            if (axis >= rank()) {
                return fail({.kind = LayoutError::Kind::WrongAxis, .axis = axis});
            }
        }

        Extents new_extents;
        Strides new_strides;
        for (size_t axis = 0; axis < rank(); ++axis) {
            if (extents_[axis] != 1 || !std::ranges::contains(axes, axis)) {
                new_extents.push_back(extents_[axis]);
                new_strides.push_back(strides_[axis]);
            }
        }
        return Layout(new_extents, new_strides, offset_);
    }

    /**
     * @brief The index of one element, for example at(row, col)
     *
     * Always checked, so it is safe to use with positions from outside of the program. To visit all
     * elements, iterate over the layout, which needs no checks.
     */
    template <std::integral... Idx>
    constexpr Result<size_t> at(const Idx... idx) const {
        if (sizeof...(idx) != rank()) {
            return fail({.kind = LayoutError::Kind::WrongNumberOfIndexes, .value = sizeof...(idx)});
        }

        ssize_t index = offset_;
        size_t axis = 0;
        ssize_t wrong = 0;
        // Stops at the first wrong index
        const auto add = [&](const auto i) {
            if (std::cmp_less(i, 0) || std::cmp_greater_equal(i, extents_[axis])) {
                wrong = static_cast<ssize_t>(i);
                return false;
            }
            index += static_cast<ssize_t>(i) * strides_[axis];
            ++axis;
            return true;
        };
        if (!(add(idx) && ...)) {
            return fail({.kind = LayoutError::Kind::WrongIndex, .axis = axis, .value = wrong});
        }
        return static_cast<size_t>(index);
    }

    /**
     * @brief The index of the only element
     */
    constexpr Result<size_t> item() const {
        if (size() != 1) {
            return fail({.kind = LayoutError::Kind::NotOneElement});
        }
        return static_cast<size_t>(offset_);
    }

    /**
     * @brief Visits the index of each element. Only valid as long as its layout.
     */
    class Iterator {
        size_t pos_ = 0;
        const Layout *layout_ = nullptr;
        ssize_t offset_ = 0;
        Extents index_;

      public:
        using difference_type = ssize_t;
        using value_type = size_t;

        constexpr Iterator() = default;

        // pos must be 0 or the size of the layout
        constexpr Iterator(const Layout &layout, const size_t pos)
            : pos_(pos), layout_(&layout), offset_(layout.offset_), index_(layout.rank()) {}

        constexpr bool operator==(const Iterator &other) const { return pos_ == other.pos_; }

        constexpr value_type operator*() const { return static_cast<size_t>(offset_); }

        constexpr Iterator &operator++() {
            ++pos_;
            for (size_t axis = index_.size(); axis-- > 0;) {
                if (++index_[axis] < layout_->extents_[axis]) {
                    offset_ += layout_->strides_[axis];
                    break;
                }
                // At the end of a dimension, go back to its start, and move in the one before it
                index_[axis] = 0;
                offset_ -= layout_->strides_[axis] * static_cast<ssize_t>(layout_->extents_[axis] - 1);
            }
            return *this;
        }

        constexpr Iterator operator++(int) {
            const Iterator before = *this;
            ++*this;
            return before;
        }
    };

    constexpr Iterator begin() const { return Iterator(*this, 0); }
    constexpr Iterator end() const { return Iterator(*this, size()); }
};

// Layouts are passed around by value, also to threads and to CUDA kernels
static_assert(std::is_trivially_copyable_v<Layout>);

} // namespace lofi
