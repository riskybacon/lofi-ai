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
 * @brief Non-owning vector-like container base class with a memory layout.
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
    // TODO: delete extents(i) and replace extents(i) with extent(i)
    CALLABLE_ANY size_t extents(const size_t i) const { return layout_.extents(i); }
    CALLABLE_ANY size_t extent(const size_t i) const { return layout_.extents(i); }
    CALLABLE_ANY auto extents() const { return layout_.extents(); }
    CALLABLE_ANY Layout const * layout_ptr() const { return &layout_; }

    CALLABLE_ANY ~Vector() { data_ = nullptr; }

    CALLABLE_ANY Vector to_rank(size_t new_rank) const {
        return Vector(layout_.to_rank(new_rank), size_, data_);
    }

    CALLABLE_ANY Vector flatten() const {
        return Vector(layout_.flatten(), size_, data_);
    }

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

        const auto coord() const { return offsets_.coord(); }
    };

    CALLABLE_ANY auto begin() const { return Iterator{data_, layout_.begin(), size_}; }

    CALLABLE_ANY auto end() const { return Iterator{data_, layout_.end(), size_}; }

    CALLABLE_ANY auto cbegin() const { return Iterator{data_, layout_.begin(), size_}; }

    CALLABLE_ANY auto cend() const { return Iterator{data_, layout_.end(), size_}; }

    auto id() const { return reinterpret_cast<std::uintptr_t>(data_); }
};

void throw_unequal_extents(span<const size_t> &actual, span<const size_t> &expected, const char *file, const int line) {
    std::stringstream ss;
    ss << "[" << file << ":" << line << "]: Expected extents=" << expected << ", got " << actual;
    throw std::invalid_argument(ss.str());
}

void _assert_equal_extents(span<const size_t> &&actual, span<const size_t> &&expected, const char *file,
                           const int line) {
    if (actual != expected) {
        throw_unequal_extents(actual, expected, file, line);
    }
}

#define assert_equal_extents(a, b) _assert_equal_extents(a, b, __FILE__, __LINE__)

template <typename T>
CALLABLE_ANY void sum_impl_kernel(T *y, const Layout *y_layout, const T *x, const Layout *x_layout, const size_t axis,
                                  const size_t size, const size_t chunk_size, const size_t tid) {
    const size_t s_pos = min(tid * chunk_size, size);
    const size_t e_pos = min(s_pos + chunk_size, size);

    Layout::Iterator start(s_pos, y_layout->extents(), y_layout->strides(), y_layout->offset(), y_layout->mod());
    Layout::Iterator end(e_pos, y_layout->extents(), y_layout->strides(), y_layout->offset(), y_layout->mod());

    tuple<size_t, size_t> x_slice_data[MAX_RANK];
    span<tuple<size_t, size_t>> x_slice_params(x_slice_data, x_layout->rank());

    // For each element in the output tensor
    for (auto y_itr = start; y_itr != end; ++y_itr) {
        // Slice the source tensor along axis, using the coordinate of the
        // output tensor element as the slice coordinate
        auto y_coord = y_itr.coord();

        for (size_t i = 0; i < y_layout->rank(); ++i) {
            x_slice_params[i] = {y_coord[i], y_coord[i] + 1};
        }

        x_slice_params[axis] = {0, x_layout->extents(axis)};

        auto x_slice = x_layout->slice(x_slice_params);

        // Sum along the 1-D slice
        T sum = 0;
        for (auto x_i : x_slice) {
            sum += x[x_i];
        }

        // Store the sum in the output tensor
        const size_t offset = *y_itr;
        y[offset] = sum;
    }
}

#include <lofi/ops/cpu.hpp>
#include <lofi/ops/cuda.hpp>

template <typename T, Device D> void sum(Vector<T, D> &y, const Vector<T, D> &x, const size_t axis) {
    if (y.rank() != x.rank()) {
        throw std::invalid_argument("y.rank() != x.rank()");
    }

    std::vector<size_t> expected_y_extents(x.rank());
    for (size_t i = 0; i < x.rank(); ++i) {
        expected_y_extents[i] = i == axis ? 1 : x.extents(i);
    }

    assert_equal_extents(y.extents(), expected_y_extents);

    sum_impl(y, x, axis);
}

// TODO: Can this be reduced to lhs->grad += out->grad?
template <typename T, Device D> void sum_bwd(Vector<T, D> &dw, const Vector<T, D> &dy) {
    // https://youtu.be/q8SA3rM6ckI?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ&t=1746
    // lhs->grad += ones_like(lhs->data) * out->grad
    Vector<T, D> tmp(dw.extents());
    fill_value(tmp, 1);
    multiply(tmp, tmp, dy);
    add(dw, dw, tmp);
}

template <typename T, Device D> void matmul_ref(Vector<T, D> &out, const Vector<T, D> &lhs, const Vector<T, D> &rhs) {
    if (out.rank() < 2) {
        throw std::invalid_argument("out must have rank >= 2");
    }

    if (lhs.rank() < 2) {
        throw std::invalid_argument("lhs must have rank >= 2");
    }

    if (rhs.rank() < 2) {
        throw std::invalid_argument("rhs must have rank >= 2");
    }

    auto out3 = out.to_rank(3);
    const auto lhs3 = lhs.to_rank(3);
    const auto rhs3 = rhs.to_rank(3);

    const auto out3_e0 = out3.extents(0);
    const auto lhs3_e0 = lhs3.extents(0);
    const auto rhs3_e0 = rhs3.extents(0);

    const auto bcast_e0 = std::max({out3_e0, lhs3_e0, rhs3_e0});

    if (out3_e0 != bcast_e0) {
        throw std::invalid_argument("out3_e0 != bcast_e0");
    }

    const auto lhs3_bcast = lhs3.broadcast({bcast_e0, lhs3.extents(1), lhs3.extents(2)});
    const auto rhs3_bcast = rhs3.broadcast({bcast_e0, rhs3.extents(1), rhs3.extents(2)});

    for (size_t i = 0; i < bcast_e0; ++i) {
        auto out3_i = out3.slice({i, i + 1});
        const auto lhs3_i = lhs3_bcast.slice({i, i + 1});
        const auto rhs3_i = rhs3_bcast.slice({i, i + 1});

        matmul_inner(out3_i, lhs3_i, rhs3_i);
    }
}