#pragma once
#include <iostream>
#include <unordered_set>

#include <lofi/allocator.hpp>
#include <lofi/layout.hpp>
#include <lofi/util.hpp>

template <typename T, Device Device> struct TensorOps {
    static_assert(false, "TensorOps is not defined for the specified Device.");
};

template <typename T, Device Device> class Tensor {
    Layout layout_;
    std::shared_ptr<T[]> data_;

  public:
    Tensor() {}
    Tensor(const std::vector<size_t> &extents)
        : layout_(extents), data_(Allocator<T, Device>::allocate(layout_.size())) {}
    Tensor(const Layout &layout) : layout_(layout), data_(Allocator<T, Device>::allocate(layout.size())) {}
    Tensor(const Layout &layout, std::shared_ptr<T[]> data) : layout_(layout), data_(data) {}

    static Tensor zeros(const std::vector<size_t> &extents) {
        Tensor t(extents);
        t.fill_value(static_cast<T>(0));
        return t;
    }

    static Tensor zeros_like(const Tensor &other) { return zeros(other.extents()); }

    static Tensor ones(const std::vector<size_t> &extents) {
        Tensor t(extents);
        t.fill_value(static_cast<T>(1));
        return t;
    }

    T* ptr() { return data_.get(); }

    static Tensor ones_like(const Tensor &other) { return ones(other.extents()); }

    static Tensor empty_like(const Tensor &t) { return Tensor(t.extents()); }

    void fill_value(const T &value) { std::fill(data_.get(), data_.get() + size(), value); }

    Tensor &operator=(const T &value) {
        fill_value(value);
        return *this;
    }

    size_t rank() const { return layout_.rank(); }
    size_t size() const { return layout_.size(); }

    const std::vector<size_t> &extents() const { return layout_.extents(); }
    const std::vector<ssize_t> &strides() const { return layout_.strides(); }
    const Layout &layout() const { return layout_; }

    size_t extents(size_t axis) const { return layout_.extents(axis); }

    auto broadcast(const std::vector<size_t> &extents) const { return Tensor(layout_.broadcast(extents), data_); }

    auto slice(const std::vector<std::tuple<size_t, size_t>> &params) const {
        return Tensor(layout_.slice(params), data_);
    }

    // auto slices(const size_t axis, KeepDim keepdim = KeepDim::False) const {
    //     if (axis >= rank()) {
    //         std::stringstream ss;
    //         ss << "axis `" << axis << "` out of bounds, rank=" << rank();
    //         throw std::invalid_argument(ss.str());
    //     }

    //     Layout layout(layout_);
    //     auto data = data_;

    //     return layout.slices(axis, keepdim) |
    //         transform([this, layout, data](const Layout &l) { return Tensor(l, data); });
    // }

    // auto slices(KeepDim keepdim = KeepDim::False) const {
    //     return slices(0u, keepdim);
    // }

    auto view(const std::vector<size_t> &extents) const { return Tensor(layout_.view(extents), data_); }

    auto squeeze() const { return Tensor(layout_.squeeze(), data_); }

    auto squeeze(const std::unordered_set<size_t> &axes) const { return Tensor(layout_.squeeze(axes), data_); }

    class Iterator {
        std::shared_ptr<T[]> data;
        Layout::Iterator offsets;

      public:
        using difference_type = int;
        using value_type = T;

        Iterator() = default;

        Iterator(const std::shared_ptr<T[]> &data, Layout::Iterator offsets) : data(data), offsets(offsets) {}

        bool operator==(Iterator const &other) const { return offsets == other.offsets; }

        bool operator!=(Iterator const &other) const { return !(*this == other); }

        Iterator &operator++() {
            ++offsets;
            return *this;
        }

        Iterator operator++(int) {
            Iterator tmp = *this;
            ++offsets;
            return tmp;
        }

        value_type &operator*() const { return data[*offsets]; }
    };

    auto begin() const { return Iterator{data_, layout_.begin()}; }

    auto end() const { return Iterator{data_, layout_.end()}; }

    auto cbegin() const { return Iterator{data_, layout_.begin()}; }

    auto cend() const { return Iterator{data_, layout_.end()}; }

    const T& item() const {
        if (size() != 1) {
            throw std::runtime_error("item() requires a single element tensor");
        }

        return data_[layout().item()];
    }

    T& item() {
        if (size() != 1) {
            throw std::runtime_error("item() requires a single element tensor");
        }

        return data_[layout().item()];
    }

    Tensor operator+(const Tensor &other) const {
        Tensor out(layout_.broadcast(other.extents()));
        add(out, *this, other);
        return out;
    }
};

#include <lofi/ops/cpu.hpp>

#ifdef __CUDACC__
#include <lofi/ops/cuda.hpp>
#endif