#pragma once
#include <iostream>
#include <memory>
#include <sstream>
#include <type_traits>
#include <unordered_set>

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>
#include <lofi/impl/layout.hpp>
#include <lofi/impl/tensor_ctx.hpp>
#include <lofi/util.hpp>

using extent_type = std::vector<size_t>;

template <typename T, Device D> class Tensor {
    using value_type = T;
    using context_type = TensorCtx<value_type, D>;
    using context_ptr_type = std::shared_ptr<context_type>;
    using tensor_data_type = Vector<value_type, D>;

    context_ptr_type ctx_;

  public:
    CALLABLE_HOST Tensor() {};
    CALLABLE_HOST Tensor(const std::vector<size_t> &extents) : ctx_(std::make_shared<context_type>(extents)) {}
    CALLABLE_HOST Tensor(span<const size_t> &&extents) : ctx_(std::make_shared<context_type>(extents)) {}

    // Tensor(const shape_type &shape, const std::string &label) : ctx_(std::make_shared<context_type>(shape, label)) {}
    // Tensor(context_ptr_type &&ctx) : ctx_(ctx) {}

    CALLABLE_HOST static Tensor empty_like(const Tensor &t) { 
        std::vector<size_t> extents(t.extents().begin(), t.extents().end());
        return Tensor(extents); 
    }

    template<typename T1, Device D1>
    CALLABLE_HOST static Tensor empty_like(const Tensor<T1, D1> &t) { 
        std::vector<size_t> extents(t.extents().begin(), t.extents().end());
        return Tensor(extents); 
    }

    template <typename T1, Device D1> CALLABLE_HOST static Tensor ones_like(const Tensor<T1, D1> &t) {
        std::vector<size_t> extents(t.extents().begin(), t.extents().end());
        Tensor out(extents);
        fill_value(out.ctx_->data, value_type(1));
        return out;
    }

    CALLABLE_HOST static Tensor zeros(const std::vector<size_t> &extents) {
        Tensor out(extents);
        fill_value(out.ctx_->data, value_type(0));
        return out;
    }

    CALLABLE_HOST const Layout& layout() const { return ctx_->layout; }
    CALLABLE_HOST size_t rank() const { return ctx_->rank(); }
    CALLABLE_HOST size_t size() const { return ctx_->size(); }
    CALLABLE_HOST size_t mod() const { return ctx_->mod(); }
    CALLABLE_HOST size_t offset() const { return ctx_->offset(); }
    CALLABLE_HOST size_t extents(const size_t axis) const { return ctx_->extents(axis); }
    CALLABLE_HOST span<const size_t> extents() const { return ctx_->extents(); }
    CALLABLE_HOST span<const ssize_t> strides() const { return ctx_->strides(); }

    CALLABLE_HOST const context_ptr_type ctx() const { return ctx_; }

    CALLABLE_HOST tensor_data_type &data() { return ctx_->data; }
    CALLABLE_HOST const tensor_data_type &data() const { return ctx_->data; }
    CALLABLE_HOST tensor_data_type &grad() { return ctx_->grad; }
    CALLABLE_HOST const tensor_data_type &grad() const { return ctx_->grad; }

    template <typename U>
        requires std::integral<U> || std::floating_point<U>
    CALLABLE_HOST Tensor &operator=(const U &value) {
        fill_value(ctx_->data, static_cast<T>(value));
        return *this;
    }

    CALLABLE_HOST Tensor broadcast(const std::vector<size_t> &extents) const {
        return Tensor(ctx_->layout.broadcast(extents));
    }
    // CALLABLE_HOST fill(value_type value) {
    //     ctx_->fill_value(value);
    // }

    // static Tensor zeros(const extent_type &extents) {
    //     Tensor t(extents);
    //     t.ctx_->fill_value(value_type(0));
    //     return t;
    // }

    CALLABLE_HOST auto begin() const { return ctx_->data.begin(); }

    CALLABLE_HOST auto end() const { return ctx_->data.end(); }

    CALLABLE_HOST auto cbegin() const { return ctx_->data.cbegin(); }

    CALLABLE_HOST auto cend() const { return ctx_->data.cend(); }

    CALLABLE_HOST Tensor operator+(const T &scalar) {
        Tensor out(ctx_->extents());
        add(out.ctx_, ctx_, scalar);
        return out;
    }

    CALLABLE_HOST Tensor operator+(const Tensor &rhs) {
        auto bcast_extents = broadcast_extents(extents(), rhs.extents());
        Tensor out(bcast_extents);
        add(out.ctx_, ctx_, rhs.ctx_);
        return out;
    }

    CALLABLE_HOST Tensor operator-(const T &scalar) {
        Tensor out(extents());
        subtract(out.ctx_, ctx_, scalar);
        return out;
    }

    CALLABLE_HOST Tensor operator*(const T &scalar) {
        Tensor out(extents());
        multiply(out.ctx_, ctx_, scalar);
        return out;
    }

    CALLABLE_HOST Tensor operator/(const T &scalar) {
        Tensor out(extents());
        divide(out.ctx_, ctx_, scalar);
        return out;
    }

    void sum(Tensor &out, const size_t axis) const {
        sum(out.ctx_, ctx_, axis);
    }

    Tensor sum(const size_t axis) const {
        Layout out_layout(ctx_->extents());
        out_layout.extents(axis) = 1;
        Tensor out(out_layout);
        sum(out.ctx_, ctx_, axis);
        return out;
    }
};

template <typename T, Device DST, Device SRC>
void copy(Tensor<T, DST> &dst, Tensor<T, SRC> &src) {
    copy(dst.data(), src.data());
    copy(dst.grad(), src.grad());
}