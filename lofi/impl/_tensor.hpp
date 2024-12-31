#pragma once

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>
#include <lofi/impl/layout.hpp>

template <typename T, Device device_type> class _Tensor {
    using value_type = T;
    const Layout &layout_;
    value_type *data_;

  public:
    CALLABLE_ANY _Tensor(const Layout &layout, value_type *data) : layout_(layout), data_(data) {}

    CALLABLE_ANY const Layout &layout() const { return layout_; }
    CALLABLE_ANY value_type *data() const { return data_; }

    CALLABLE_ANY auto extents() const { return layout_.extents(); }

    CALLABLE_ANY size_t rank() const { return layout_.rank(); }
    CALLABLE_ANY size_t size() const { return layout_.size(); }

    // CALLABLE_HOST auto broadcast(const std::vector<size_t> &extents) const { return _Tensor(layout_.broadcast(extents), data_); }
    // CALLABLE_ANY auto broadcast(span<const size_t> &extents) const { return _Tensor(layout_.broadcast(extents), data_); }
    // CALLABLE_ANY auto broadcast(span<const size_t> &&extents) const { 
    //     printf("_tensor bcast\n");
    //     for (size_t i = 0; i < extents.size(); ++i) {
    //         printf("%llu ", extents[i]);
    //     }
    //     printf("\n");
    //     return _Tensor(layout_.broadcast(extents), data_); 
    // }

    CALLABLE_HOST auto slice(const std::vector<tuple<size_t, size_t>> &params) const {
        return _Tensor(layout_.slice(params), data_);
    }
    auto view(const std::vector<size_t> &extents) const { return _Tensor(layout_.view(extents), data_); }

    auto squeeze_first() const { return _Tensor(layout_.squeeze_first(), data_); }

    auto squeeze() const { return _Tensor(layout_.squeeze(), data_); }

    class Iterator {
        value_type *data;
        Layout::Iterator offsets;

      public:
        using difference_type = int;
        using value_type = T;

        Iterator() = default;

        Iterator(value_type *data, Layout::Iterator offsets) : data(data), offsets(offsets) {}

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
};

#include <lofi/ops/cpu.hpp>
#include <lofi/ops/cuda.hpp>