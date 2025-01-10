#pragma once

#include <random>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>
#include <lofi/impl/layout.hpp>

#ifdef BOUNDS_CHECK
constexpr bool _BOUNDS_CHECK = true;
#else
constexpr bool _BOUNDS_CHECK = false;
#endif

CALLABLE_ANY bool vector_bounds_check(size_t idx, size_t n) {
    if (idx >= n) {
#ifdef __CUDA_ARCH__
        printf("Vector access out of bounds: idx=%u >= %u\n", static_cast<unsigned int>(idx),
               static_cast<unsigned int>(n));
        assert(false);
#else
        std::stringstream ss;
        ss << "idx=" << idx << " >= " << n << std::endl;
        throw std::out_of_range(ss.str());
#endif
    }
    return true;
}

/**
 * @brief Non-owning vector-like container base class with a layout
 *
 * This is much like a Tensor, but without a gradient and without the syntatic
 * sugar of a Tensor.
 *
 * This is different from a std::vector or an mdspan in that it has a layout,
 * the iterator returns references to values in the data as specified by the
 * layout, and it belongs to a specific device.
 *
 * It has not been named `Tensor` to avoid confusion with the `Tensor` class,
 * which is a more full-featured class that includes a gradient and an operation.
 */
template <typename T, Device D>
    requires std::integral<T> || std::floating_point<T>
class Vector {
    using value_type = T;
    const Layout layout_;
    value_type *data_ = nullptr;
    const size_t size_;

  public:
    /**
     * @brief Construct a new Vector object
     *
     * @param layout the structure of the data
     * @param size  the total size of data, can be different from size of the layout
     * @param data the data
     */
    CALLABLE_ANY Vector(const Layout &layout, const size_t size, T *data)
        : layout_(layout), size_(size), data_(data) {};
    CALLABLE_ANY Vector(const Layout &layout, Vector &data) : layout_(layout), size_(data.size_), data_(data.data_) {};

    /**
     * @brief Create a Vector with same data but different layout
     */
    CALLABLE_ANY Vector with_layout(const Layout &layout) const { return Vector(layout, size_, data_); }

    // Vector(const Vector &) = delete;
    // Vector &operator=(const Vector &) = delete;

    CALLABLE_ANY value_type *data() const { return data_; }
    CALLABLE_ANY size_t size() const { return layout_.size(); }

    CALLABLE_ANY const Layout &layout() const { return layout_; }
    CALLABLE_ANY size_t rank() const { return layout_.rank(); }
    CALLABLE_ANY size_t extents(const size_t i) const { return layout_.extents(i); }
    CALLABLE_ANY auto extents() const { return layout_.extents(); }

    CALLABLE_ANY ~Vector() { data_ = nullptr; }

    CALLABLE_HOST Vector broadcast(const std::vector<size_t> &extents) const {
        return Vector(layout_.broadcast(extents), size_, data_);
    }

    CALLABLE_ANY Vector broadcast(span<const size_t> &extents) const {
        return Vector(layout_.broadcast(extents), size_, data_);
    }

    CALLABLE_ANY Vector broadcast(span<const size_t> &&extents) const { return broadcast(extents); }

    CALLABLE_HOST Vector view(const std::vector<size_t> &extents) const {
        return Vector(layout_.view(extents), size_, data_);
    }

    CALLABLE_ANY Vector view(span<const size_t> &extents) const { return Vector(layout_.view(extents), size_, data_); }

    CALLABLE_ANY Vector view(span<const size_t> &&extents) const { return Vector(layout_.view(extents), size_, data_); }

    CALLABLE_HOST auto slice(const std::vector<tuple<size_t, size_t>> &params) const {
        Layout layout = layout_.slice(params);
        return Vector(layout, size_, data_);
    }

    CALLABLE_ANY auto slice(std::initializer_list<tuple<size_t, size_t>> params) const {
        Layout layout = layout_.slice(params);
        return Vector(layout, size_, data_);
    }

    CALLABLE_ANY auto slice(span<const tuple<size_t, size_t>> &params) const {
        Layout layout = layout_.slice(params);
        return Vector(layout, size_, data_);
    }

    CALLABLE_ANY auto slice(span<tuple<size_t, size_t>> &params) const {
        Layout layout = layout_.slice(params);
        return Vector(layout, size_, data_);
    }

    // CALLABLE_ANY auto slice(const array<tuple<size_t, size_t>, MAX_RANK> &params, size_t num_params) const {
    //     Layout layout = layout_.slice(params);
    //     return Vector(layout, size_, data_);
    // }

    CALLABLE_ANY tuple<Vector, bool> slice(const size_t idx, const TileDescriptor &tile) const {
        auto [layout, in_bounds] = layout_.slice(idx, tile);
        Vector out(layout, size_, data_);
        return {out, in_bounds};
    }

    CALLABLE_ANY Vector squeeze_first() const { return Vector(layout_.squeeze_first(), size_, data_); }

    CALLABLE_ANY const value_type &operator[](const size_t idx) const {
        if constexpr (_BOUNDS_CHECK) {
            vector_bounds_check(idx, size());
        }
        return data_[idx];
    }

    CALLABLE_ANY value_type &operator[](const size_t idx) {
        if constexpr (_BOUNDS_CHECK) {
            vector_bounds_check(idx, size());
        }
        return data_[idx];
    }

    class Iterator {
      public:
        using reference = value_type &;
        using pointer = value_type *;
        using iterator_category = std::forward_iterator_tag;
        using difference_type = std::ptrdiff_t;

      private:
        value_type *data_;
        Layout::Iterator offsets_;
        const size_t size_;

      public:
        Iterator() = default;

        CALLABLE_ANY Iterator(value_type *data, Layout::Iterator offsets, const size_t size)
            : data_(data), offsets_(offsets), size_(size) {}

        CALLABLE_ANY bool operator==(Iterator const &other) const { return offsets_ == other.offsets_; }

        CALLABLE_ANY bool operator!=(Iterator const &other) const { return !(*this == other); }

        CALLABLE_ANY Iterator &operator++() {
            ++offsets_;
            return *this;
        }

        CALLABLE_ANY Iterator operator++(int) {
            Iterator tmp = *this;
            ++offsets_;
            return tmp;
        }

        CALLABLE_ANY value_type &operator*() const {
            const size_t offset = *offsets_;
            if constexpr (_BOUNDS_CHECK) {
                vector_bounds_check(offset, size_);
            }

            return data_[offset];
        }

        const auto coord() const {
            return offsets_.coord();
        }
    };

    CALLABLE_ANY auto begin() const { return Iterator{data_, layout_.begin(), size_}; }

    CALLABLE_ANY auto end() const { return Iterator{data_, layout_.end(), size_}; }

    CALLABLE_ANY auto cbegin() const { return Iterator{data_, layout_.begin(), size_}; }

    CALLABLE_ANY auto cend() const { return Iterator{data_, layout_.end(), size_}; }
};

#include <lofi/ops/cpu.hpp>
#include <lofi/ops/cuda.hpp>