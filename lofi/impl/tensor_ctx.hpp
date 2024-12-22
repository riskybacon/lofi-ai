#pragma once
#include <memory>

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>
#include <lofi/impl/span.hpp>
#include <lofi/impl/_tensor.hpp>

template <typename T, Device device_type> struct TensorCtx {
    using value_type = T;
    using tensor_type = _Tensor<value_type, device_type>;
    using layout_type = Layout<device_type>;

    std::shared_ptr<uint8_t[]> buffer_;

    const layout_type layout_;
    tensor_type *data_ = nullptr;
    tensor_type *grad_ = nullptr;

    CALLABLE_HOST TensorCtx(const extent_type &extents) : layout_(extents) {
        const size_t tensor_bytes = layout_.size() * sizeof(value_type);
        const size_t n_bytes = tensor_bytes * 2;

        if (device_type == Device::CPU) {
            buffer_ = std::shared_ptr<uint8_t[]>(new uint8_t[n_bytes], std::default_delete<uint8_t[]>{});
#ifdef __CUDACC__
        } else if (device_type == Device::CUDA) {
            uint8_t *ptr;
            CUDA_CALL(cudaMalloc(&ptr, n_bytes));
            buffer_ = std::shared_ptr<uint8_t[]>(ptr, [](uint8_t *p) { CUDA_CALL(cudaFree(p)); });
#endif
        }

        value_type *data_ptr = reinterpret_cast<value_type *>(buffer_.get());
        value_type *grad_ptr = reinterpret_cast<value_type *>(buffer_.get() + tensor_bytes);

        data_ = new tensor_type(layout_, data_ptr);
        grad_ = new tensor_type(layout_, grad_ptr);
    }

    CALLABLE_ANY size_t rank() const { return layout_.rank(); }
    CALLABLE_ANY size_t size() const { return layout_.size(); }
    CALLABLE_ANY size_t mod() const { return layout_.mod(); }
    CALLABLE_ANY size_t offset() const { return layout_.offset(); }
    CALLABLE_ANY size_t extents(const size_t axis) const { return layout_.extents(axis); }
    CALLABLE_ANY span<const size_t> extents() const { return layout_.extents(); }
    CALLABLE_ANY span<const ssize_t> strides() const { return layout_.strides(); }
};