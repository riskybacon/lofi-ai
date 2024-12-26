#pragma once
#include <memory>

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>
#include <lofi/impl/span.hpp>
#include <lofi/impl/_tensor.hpp>

template <typename T, Device D> std::shared_ptr<T[]> make_buffer(const size_t size) {

    if constexpr (D == Device::CPU) {
        return std::shared_ptr<T[]>(new T[size], std::default_delete<T[]>{});
#ifdef __CUDACC__
    } else if constexpr (D == Device::CUDA) {
        T *ptr;
        CUDA_CALL(cudaMalloc(&ptr, size * sizeof(T)));
        return  std::shared_ptr<T[]>(ptr, [](T *p) { CUDA_CALL(cudaFree(p)); });
#endif
    } else {
        throw std::invalid_argument("unsupported device type");
    }
}

template <typename T, Device D> struct TensorCtx {
    using value_type = T;
    using tensor_type = _Tensor<value_type, D>;

    const Layout layout_;
    std::shared_ptr<T[]> buffer_;

    tensor_type *data_ = nullptr;
    tensor_type *grad_ = nullptr;

    CALLABLE_HOST TensorCtx(const std::vector<size_t> &extents) : layout_(extents), buffer_(make_buffer<T,D>(layout_.size() * 2)) {
        value_type *data_ptr = buffer_.get();
        value_type *grad_ptr = buffer_.get() + layout_.size();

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