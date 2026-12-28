#pragma once
#include <concepts>
#include <iomanip>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>

#include <lofi/dims.hpp>
#include <lofi/util.hpp>

using std::ranges::views::zip;
using std::views::iota;
using std::views::join;
using std::views::transform;

using extent_type = Dims<size_t>;
using stride_type = Dims<ssize_t>;

enum class KeepDim { True, False };

// Broadcast two shapes
inline extent_type broadcast_extents(const extent_type &extent_a, const extent_type &extent_b) {
    size_t n = std::max(extent_a.size(), extent_b.size());
    extent_type bcast_exts(n);

    for (size_t i = 0; i < n; ++i) {
        size_t dim_a = (i < n - extent_a.size()) ? 1 : extent_a[i - (n - extent_a.size())];
        size_t dim_b = (i < n - extent_b.size()) ? 1 : extent_b[i - (n - extent_b.size())];
        if (dim_a != dim_b && dim_a != 1 && dim_b != 1) {
            std::stringstream ss;
            ss << "extents " << extent_a << " and " << extent_b << " cannot be broadcast together.";
            throw std::invalid_argument(ss.str());
        }
        // Not the larger of the two, because an empty dimension stays empty
        bcast_exts[i] = dim_a == 1 ? dim_b : dim_a;
    }

    return bcast_exts;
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

inline extent_type unravel_index(size_t flat_idx, const extent_type &extents) {
    extent_type idx(extents.size());
    for (size_t i = 0; i < extents.size(); ++i) {
        size_t stride = 1;
        for (size_t j = i + 1; j < extents.size(); ++j) {
            stride *= extents[j];
        }
        idx[i] = (flat_idx / stride) % extents[i];
    }
    return idx;
}

inline stride_type make_strides_row_major(const extent_type &extents) {
    const size_t n = extents.size();
    stride_type strides(n);
    size_t next_stride = 1;
    for (size_t j = 0; j < n; ++j) {
        const size_t i = n - 1 - j;
        if (extents[i] == 1) {
            strides[i] = 0;
        } else {
            strides[i] = next_stride;
            next_stride *= extents[i];
        }
    }

    return strides;
}

inline size_t num_elements(const extent_type &extents) {
    return std::accumulate(std::cbegin(extents), std::cend(extents), size_t{1}, std::multiplies<>());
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
    extent_type extents_;
    stride_type strides_;
    ssize_t offset_ = 0;
    size_t size_ = 1; // Without dimensions, there is one element

    /**
     * @brief The strides that visit the elements in the same order with other extents, if there are any
     *
     * Works from the last dimension to the first. Dimensions that are next to each other in memory
     * act as one block. A block can be divided into new dimensions, but a new dimension can't cover
     * parts of two blocks, because the step between its elements would have to change on the way.
     */
    std::optional<stride_type> view_strides(const extent_type &new_extents) const {
        if (size() == 0) {
            return make_strides_row_major(new_extents);
        }

        // Dimensions of size 1 have no effect on the order
        const Layout src = squeeze();
        size_t src_axis = src.rank();
        size_t dst_axis = new_extents.size();
        stride_type new_strides(new_extents.size());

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
                return std::nullopt;
            }
        }

        return new_strides;
    }

  public:
    Layout() = default;

    Layout(const extent_type &extents) : Layout(extents, make_strides_row_major(extents), 0) {}

    Layout(const extent_type &extents, const stride_type &strides, const ssize_t offset)
        : extents_(extents), strides_(strides), offset_(offset), size_(num_elements(extents)) {
        if (extents.size() != strides.size()) {
            std::stringstream ss;
            ss << "extents `" << extents << "` and strides `" << strides << "` have different sizes";
            throw std::invalid_argument(ss.str());
        }

        ssize_t first = offset_;
        for (size_t i = 0; i < rank(); ++i) {
            first += std::min<ssize_t>(0, strides_[i] * (static_cast<ssize_t>(extents_[i]) - 1));
        }
        if (size_ > 0 && first < 0) {
            std::stringstream ss;
            ss << "strides `" << strides << "` with offset " << offset << " go below index 0";
            throw std::invalid_argument(ss.str());
        }
    }

    size_t rank() const { return extents_.size(); }
    size_t size() const { return size_; }
    size_t extents(const size_t axis) const { return extents_.at(axis); }
    ssize_t strides(const size_t axis) const { return strides_.at(axis); }
    ssize_t offset() const { return offset_; }

    /**
     * @brief The number of elements that a buffer needs, so that every index of this layout is inside of it
     *
     * Broadcast elements are shared, and a slice can skip elements, so this isn't the same as size().
     */
    size_t required_size() const {
        if (size_ == 0) {
            return 0;
        }
        ssize_t last = offset_;
        for (size_t i = 0; i < rank(); ++i) {
            last += std::max<ssize_t>(0, strides_[i] * (static_cast<ssize_t>(extents_[i]) - 1));
        }
        return static_cast<size_t>(last) + 1;
    }

    /**
     * @brief Whether an element is repeated, because of a broadcast
     */
    bool has_repeats() const {
        if (size() == 0) {
            return false; // The strides of an empty layout can also be 0 without a broadcast
        }
        for (size_t i = 0; i < rank(); ++i) {
            if (strides_[i] == 0 && extents_[i] > 1) {
                return true;
            }
        }
        return false;
    }

    const extent_type &extents() const { return extents_; }
    const stride_type &strides() const { return strides_; }

    bool operator==(const Layout &other) const {
        return extents() == other.extents() && strides() == other.strides() && offset() == other.offset();
    }

    bool operator!=(const Layout &other) const { return !(*this == other); }

    /**
     * Broadcast this layout to the given extents. Indexes returned by the iterator will be repeated
     */
    auto broadcast(const extent_type &bcast_extents) const {
        const size_t src_size = extents().size();
        const size_t dst_size = bcast_extents.size();

        if (dst_size < src_size) {
            std::stringstream ss;
            ss << "cannot broadast from `" << extents() << "` to `" << bcast_extents << "`";
            throw std::invalid_argument(ss.str());
        }

        // Throws std::invalid_argument if the extents are incompatible. If the result is different, then
        // bcast_extents has a 1 where this layout has more elements, and some of them would be lost.
        if (broadcast_extents(extents(), bcast_extents) != bcast_extents) {
            std::stringstream ss;
            ss << "cannot broadcast from `" << extents() << "` to the smaller `" << bcast_extents << "`";
            throw std::invalid_argument(ss.str());
        }

        // Repeated dimensions keep a stride of 0. A dimension of size 1 can have another stride, for
        // example if it is a slice, so the stride must not be copied.
        stride_type bcast_strides(dst_size);
        for (size_t i = 0, j = dst_size - src_size; i < src_size; ++i, ++j) {
            bcast_strides[j] = extents_[i] == bcast_extents[j] ? strides_[i] : 0;
        }

        return Layout(bcast_extents, bcast_strides, offset());
    }

    /**
     * @brief Select a range of each dimension
     *
     * Unlike in PyTorch, a range that ends outside of the layout is an error. It is not shortened.
     *
     * @param params (start, stop) for each dimension, where stop is not included. Dimensions that
     *               are left out at the end are kept whole.
     */
    auto slice(const Dims<std::tuple<size_t, size_t>> &params) const {
        if (params.size() > extents_.size()) {
            std::stringstream ss;
            ss << "too many parameters for tensor of rank " << rank();
            throw std::invalid_argument(ss.str());
        }

        extent_type new_extents{extents()};
        stride_type new_strides{strides()};

        ssize_t new_offset = offset_;

        for (auto [param, extent, stride] : zip(params, new_extents, new_strides)) {
            const auto [start, stop] = param;

            if (stop < start) {
                std::stringstream ss;
                ss << "slice: stop index is less than start index, start=" << start << ", stop=" << stop;
                throw std::invalid_argument(ss.str());
            }

            if (stop > extent) {
                std::stringstream ss;
                ss << "slice: stop=" << stop << " is out of range for extents `" << extents() << "`";
                throw std::invalid_argument(ss.str());
            }

            extent = stop - start;
            new_offset += start * stride;
        }

        return Layout(new_extents, new_strides, new_offset);
    }

    /**
     * @brief One index of an axis, for example one row (axis 0) or column (axis 1)
     */
    Layout select(const size_t axis, const size_t index, KeepDim keepdim = KeepDim::False) const {
        if (axis >= rank()) {
            std::stringstream ss;
            ss << "axis `" << axis << "` out of bounds, rank=" << rank();
            throw std::invalid_argument(ss.str());
        }

        Dims<std::tuple<size_t, size_t>> params;
        for (size_t i = 0; i < axis; ++i) {
            params.push_back({0, extents(i)});
        }
        params.push_back({index, index + 1});

        const Layout out = slice(params);
        return keepdim == KeepDim::True ? out : out.squeeze({axis});
    }

    /**
     * @brief A layout for each index of an axis, for example each row (axis 0) or column (axis 1)
     */
    auto slices(const size_t axis, KeepDim keepdim = KeepDim::False) const {
        if (axis >= rank()) {
            std::stringstream ss;
            ss << "axis `" << axis << "` out of bounds, rank=" << rank();
            throw std::invalid_argument(ss.str());
        }

        Layout layout(*this);

        return iota(static_cast<size_t>(0), extents(axis)) |
               transform([axis, layout, keepdim](size_t i) { return layout.select(axis, i, keepdim); });
    }

    /**
     * @brief View the same elements, in the same order, with other extents
     *
     * This never copies. It throws std::invalid_argument if there are no strides that visit the
     * elements in the right order, for example when flattening some of the columns of a matrix. The
     * elements then have to be copied first.
     */
    auto view(const extent_type &new_extents) const {
        if (num_elements(new_extents) != size()) {
            std::stringstream ss;
            ss << "extents `" << new_extents << "` is invalid for input size " << size();
            throw std::invalid_argument(ss.str());
        }

        const auto new_strides = view_strides(new_extents);
        if (!new_strides) {
            std::stringstream ss;
            ss << "cannot view extents `" << extents() << "` with strides `" << strides() << "` as `" << new_extents
               << "` without copying the elements";
            throw std::invalid_argument(ss.str());
        }

        return Layout{new_extents, *new_strides, offset()};
    }

    /**
     * @brief Swap two dimensions
     */
    Layout transpose(const size_t axis0, const size_t axis1) const {
        if (axis0 >= rank() || axis1 >= rank()) {
            std::stringstream ss;
            ss << "cannot transpose axes " << axis0 << " and " << axis1 << " of extents `" << extents() << "`";
            throw std::invalid_argument(ss.str());
        }

        Layout out(*this);
        std::swap(out.extents_[axis0], out.extents_[axis1]);
        std::swap(out.strides_[axis0], out.strides_[axis1]);
        return out;
    }

    Layout squeeze() const {
        extent_type sq_extents;
        stride_type sq_strides;
        for (auto [extent, stride] : zip(extents(), strides())) {
            if (extent != 1) {
                sq_extents.push_back(extent);
                sq_strides.push_back(stride);
            }
        }

        return Layout(sq_extents, sq_strides, offset());
    }

    /**
     * @brief Remove the given dimensions if they have size 1
     *
     * Like in PyTorch, a dimension of another size is kept.
     */
    Layout squeeze(const std::unordered_set<size_t> &axes) const {
        for (const size_t axis : axes) {
            if (axis >= rank()) {
                std::stringstream ss;
                ss << "cannot squeeze axis " << axis << " of extents `" << extents() << "`";
                throw std::invalid_argument(ss.str());
            }
        }

        extent_type sq_extents;
        stride_type sq_strides;

        for (size_t axis = 0; axis < rank(); ++axis) {
            if (axes.contains(axis) && extents_[axis] == 1) {
                continue;
            }

            sq_extents.push_back(extents_[axis]);
            sq_strides.push_back(strides_[axis]);
        }

        return Layout(sq_extents, sq_strides, offset());
    }

    /**
     * @brief The index of one element, for example at(row, col)
     *
     * Always checked, so it is safe to use with positions from outside of the program. To visit all
     * elements, iterate over the layout, which needs no checks.
     */
    template <std::integral... Idx>
    size_t at(const Idx... idx) const {
        if (sizeof...(idx) != rank()) {
            std::stringstream ss;
            ss << "at: got " << sizeof...(idx) << " indexes for extents `" << extents() << "`";
            throw std::invalid_argument(ss.str());
        }

        ssize_t index = offset();
        size_t axis = 0;
        const auto add = [&](const auto i) {
            if (std::cmp_less(i, 0) || std::cmp_greater_equal(i, extents_[axis])) {
                std::stringstream ss;
                ss << "at: index " << i << " is out of range for axis " << axis << " of extents `" << extents() << "`";
                throw std::out_of_range(ss.str());
            }
            index += static_cast<ssize_t>(i) * strides_[axis];
            ++axis;
        };
        (add(idx), ...);
        return index;
    }

    size_t item() const {
        if (size() != 1) {
            std::stringstream ss;
            ss << "item() called on layout with `" << size() << "` elements, expected 1";
            throw std::invalid_argument(ss.str());
        }
        return offset();
    }

    class Iterator {
        size_t pos = 0;
        const extent_type *extents = nullptr;
        const stride_type *strides = nullptr;
        ssize_t offset = 0;
        extent_type idxs;

      public:
        using difference_type = int;
        using value_type = size_t;

        Iterator() = default;

        // pos must be 0 or the size of the layout
        Iterator(size_t pos, const extent_type *extents, const stride_type *strides, ssize_t offset)
            : pos{pos}, extents{extents}, strides{strides}, offset{offset}, idxs(extents->size()) {}

        bool operator==(Iterator const &other) const { return pos == other.pos; }

        bool operator!=(Iterator const &other) const { return !(*this == other); }

        Iterator &operator++() {
            inc();
            return *this;
        }

        Iterator operator++(int) {
            Iterator tmp = *this;
            inc();
            return tmp;
        }

        void inc() {
            ++pos;
            for (ssize_t i = idxs.size() - 1; i >= 0; i--) {
                size_t &idx = idxs[i];
                const size_t next_offset = offset + (*strides)[i];
                const size_t rewind_offset = offset - (*strides)[i] * ((*extents)[i] - 1);
                const size_t next_idx = idx + 1;
                const size_t rewind_idx = 0;
                const bool is_last = idx == (*extents)[i] - 1;

                idx = is_last ? rewind_idx : next_idx;
                offset = is_last ? rewind_offset : next_offset;

                if (!is_last) {
                    break;
                }

                // if (idxs[i] < (*extents)[i] - 1) {
                //     idxs[i]++;
                //     offset += (*strides)[i];
                //     break;
                // } else {
                //     idxs[i] = 0;
                //     offset -= (*strides)[i] * ((*extents)[i] - 1);
                // }
            }
        }

        value_type operator*() const { return offset; }
    };

    auto begin() const { return Iterator{0, &extents_, &strides_, offset_}; }
    auto end() const { return Iterator{size(), &extents_, &strides_, offset_}; }

    auto cbegin() const { return Iterator{0, &extents_, &strides_, offset_}; }
    auto cend() const { return Iterator{size(), &extents_, &strides_, offset_}; }
};

// Layouts are passed around by value, also to threads and later to CUDA kernels
static_assert(std::is_trivially_copyable_v<Layout>);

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
            const auto view_i = t.slice({{i, i + 1}}).squeeze({0});
            print_indexes(os, view_i, indent + 1, width);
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

inline std::ostream &operator<<(std::ostream &os, const Layout &t) {
    os << "(extents=" << t.extents() << ", strides=" << t.strides() << ", offset=" << t.offset() << ")";
    return os;
}