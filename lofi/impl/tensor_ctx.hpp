#pragma once
#include <memory>

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>
#include <lofi/vector.hpp>

static size_t ref_count = 0;
static bool no_grad_ = false;

struct no_grad {
    bool prev_no_grad;
    no_grad() : prev_no_grad(no_grad_) { no_grad_ = true; }
    ~no_grad() { no_grad_ = prev_no_grad; }
};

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
    using vector_type = Vector<value_type, D>;

    const Layout layout;
    std::shared_ptr<T[]> buffer;

    vector_type data;
    vector_type grad;

    CALLABLE_HOST TensorCtx(const std::vector<size_t> &extents)
    : layout(extents)
    , buffer(make_buffer<T, D>(layout.size() * 2))
    , data(layout, layout.size(), buffer.get())
    , grad(layout, layout.size(), buffer.get() + layout.size())
    {}

    CALLABLE_HOST TensorCtx(span<const size_t> &extents)
    : layout(extents)
    , buffer(make_buffer<T, D>(layout.size() * 2))
    , data(layout, layout.size(), buffer.get())
    , grad(layout, layout.size(), buffer.get() + layout.size())
    {}

    CALLABLE_ANY size_t rank() const { return layout.rank(); }
    CALLABLE_ANY size_t size() const { return layout.size(); }
    CALLABLE_ANY size_t mod() const { return layout.mod(); }
    CALLABLE_ANY size_t offset() const { return layout.offset(); }
    CALLABLE_ANY size_t extents(const size_t axis) const { return layout.extents(axis); }
    CALLABLE_ANY span<const size_t> extents() const { return layout.extents(); }
    CALLABLE_ANY span<const ssize_t> strides() const { return layout.strides(); }

    void zero_grad() {
        fill_value(grad, static_cast<T>(0));
    }
};

/**
 * @brief Convert a single shared pointer into a weak pointer
 */
template <typename T>
auto make_one_weak(const std::shared_ptr<T>& sp) {
    return std::weak_ptr<T>(sp);
}

/**
 * @brief Convert N shared pointers into N weak pointers
 */
template <typename... Args>
auto make_weak(Args... shared_ptrs) {
    return std::make_tuple(make_one_weak(shared_ptrs)...);
}

/**
 * @brief Convert a single weak pointer into a shared pointer
 */
template <typename T>
auto lock_one_weak(const std::weak_ptr<T>& wp) {
    if (auto sp = wp.lock()) {
        return sp;
    } else {
        throw std::runtime_error("weak_ptr is expired");
    }
}

/**
 * @brief Convert N weak pointers into N shared pointers
 */
template <typename... Ts>
auto lock_weak(const std::tuple<std::weak_ptr<Ts>...>& weak_tuple) {
    return std::apply([](const auto&... weak_ptrs) {
        return std::make_tuple(lock_one_weak(weak_ptrs)...);
    }, weak_tuple);
}

template<typename T, Device DST, Device SRC>
void copy(std::shared_ptr<TensorCtx<T, DST>> &dst, const std::shared_ptr<TensorCtx<T, SRC>> &src) {
    copy(dst->data, src->data);
    copy(dst->grad, src->grad);
}

/**
 * @brief element-wise addition of a tensor and a scalar
 */
template <typename T, Device D> void add(std::shared_ptr<TensorCtx<T, D>> &out, const std::shared_ptr<TensorCtx<T, D>> &lhs, const T &rhs) {
    add(out->data, lhs->data, rhs);

    // if (no_grad_) {
    //     return;
    // }

    // out->prev = {lhs};
    // lhs->degrees++;
    // out->op = "+";

    // out->backward = [&out, &lhs]() {
    //     add<T, D>(lhs.grad, lhs.grad, out.grad);
    // };
}

/**
 * @brief element-wise addition of two tensors
 */
template <typename T, Device D> void add(std::shared_ptr<TensorCtx<T, D>> &out, const std::shared_ptr<TensorCtx<T, D>> &lhs, const std::shared_ptr<TensorCtx<T, D>> &rhs) {
    add(out->data, lhs->data, rhs->data);
}

/**
 * @brief element-wise subtraction of a tensor and a scalar
 */
template <typename T, Device D> void subtract(std::shared_ptr<TensorCtx<T, D>> &out, const std::shared_ptr<TensorCtx<T, D>> &lhs, const T &rhs) {
    subtract(out->data, lhs->data, rhs);
}

/**
 * @brief element-wise multiplication of a tensor and a scalar
 */
template <typename T, Device D> void multiply(std::shared_ptr<TensorCtx<T, D>> &out, const std::shared_ptr<TensorCtx<T, D>> &lhs, const T& rhs) {
    multiply(out->data, lhs->data, rhs);
}

/**
 * @brief element-wise division of a tensor and a scalar
 */
template <typename T, Device D> void divide(std::shared_ptr<TensorCtx<T, D>> &out, const std::shared_ptr<TensorCtx<T, D>> &lhs, const T& rhs) {
    divide(out->data, lhs->data, rhs);
}

template <typename T, Device D> void sum(std::shared_ptr<TensorCtx<T, D>> &out, const std::shared_ptr<TensorCtx<T, D>> &lhs, const size_t axis) {
    sum(out->data, lhs->data, axis);
}