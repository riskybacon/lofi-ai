#pragma once

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>
#include <lofi/impl/layout.hpp>

template <typename T, Device device_type> class _Tensor {
    using value_type = T;
    const Layout &layout_;
    value_type *data_;

  public:
    _Tensor(const Layout &layout, value_type *data) : layout_(layout), data_(data) {}

    CALLABLE_ANY const Layout &layout() const { return layout_; }
    CALLABLE_ANY value_type *data() const { return data_; }

    CALLABLE_ANY size_t rank() const { return layout_.rank(); }
    CALLABLE_ANY size_t size() const { return layout_.size(); }
};
