#pragma once
#include <iostream>
#include <memory>
#include <sstream>
#include <type_traits>
#include <unordered_set>

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>
#include <lofi/impl/layout.hpp>
#include <lofi/impl/span.hpp>
#include <lofi/device.hpp>
#include <lofi/impl/tensor.hpp>
#include <lofi/impl/tensor_ctx.hpp>
#include <lofi/util.hpp>


using extent_type = std::vector<size_t>;

// template <typename T, Device Device> struct TensorStorage {};

// template <typename T> struct TensorStorage<T, Device::CPU> {
//     using pointer = std::shared_ptr<T[]>;

//     CALLABLE_HOST static pointer allocate(size_t n) {
//         std::cout << "cpu malloc" << std::endl;
//         return std::shared_ptr<T[]>(new T[n], std::default_delete<T[]>());
//     }
// };

// #ifdef __CUDACC__
// template <typename T> struct TensorStorage<T, Device::CUDA> {
//     using pointer = std::shared_ptr<T[]>;

//     CALLABLE_HOST static pointer allocate(size_t n) {
//         std::cout << "cudaMalloc" << std::endl;
//         const size_t n_bytes = sizeof(T) * n;
//         T *ptr;
//         CUDA_CALL(cudaMalloc(&ptr, n_bytes));
//         return std::shared_ptr<T[]>(ptr, [](T *p) { CUDA_CALL(cudaFree(p)); });
//     }
// };
// #endif

// template <typename T, Device Device> class _Tensor {
//     LayoutStorage<Device>::pointer layout_;
//     TensorStorage<T, Device>::pointer data_;

//   public:
//     _Tensor() {}

//     CALLABLE_HOST _Tensor(const std::vector<size_t> &extents) {
//         layout_ = LayoutStorage<Device>::allocate();
//         for (auto e : extents) {
//             std::cout << e << " ";
//         }
//         std::cout << std::endl;
//         std::cout << "layout_ ptr=" << layout_ << std::endl;
//         layout_->initialize(extents);
//         data_ = _TensorStorage<T, Device>::allocate(layout_->size());
//     }

//     // _Tensor(const Layout &layout) : layout_(layout), data_(Allocator<T, Device>::allocate(layout.size())) {}
//     // _Tensor(const Layout &layout, std::shared_ptr<T[]> data) : layout_(layout), data_(data) {}

// #if defined(__CUDACC__) && defined(__CUDA_ARCH__)
//     CALLABLE_DEVICE static void wrap_pointers(Layout *layout, T *data) { return _Tensor{layout, data}; }
// #endif

//     CALLABLE_ANY LayoutStorage<Device>::pointer layout() { return layout_; }
//     CALLABLE_ANY _TensorStorage<T, Device>::pointer data() { return data_; }

//     CALLABLE_ANY size_t rank() const { return layout_->rank(); }
//     CALLABLE_ANY size_t size() const { return layout_->size(); }

// static _Tensor zeros(const std::vector<size_t> &extents) {
//     _Tensor t{extents};
//     t.fill_value(static_cast<T>(0));
//     return t;
// }

// static _Tensor zeros_like(const _Tensor &other) { return zeros(other.extents()); }

// static _Tensor ones(const std::vector<size_t> &extents) {
//     _Tensor t(extents);
//     t.fill_value(static_cast<T>(1));
//     return t;
// }

// T* ptr() { return data_.get(); }

// static _Tensor ones_like(const _Tensor &other) { return ones(other.extents()); }

// static _Tensor empty_like(const _Tensor &t) { return _Tensor(t.extents()); }

// void fill_value(const T &value) { std::fill(data_.get(), data_.get() + size(), value); }

// _Tensor &operator=(const T &value) {
//     fill_value(value);
//     return *this;
// }

// size_t rank() const { return layout_.rank(); }
// size_t size() const { return layout_.size(); }

// const std::vector<size_t> &extents() const { return layout_.extents(); }
// const std::vector<ssize_t> &strides() const { return layout_.strides(); }
// const Layout &layout() const { return layout_; }

// size_t extents(size_t axis) const { return layout_.extents(axis); }

// auto broadcast(const std::vector<size_t> &extents) const { return _Tensor(layout_.broadcast(extents), data_); }

// auto slice(const std::vector<std::tuple<size_t, size_t>> &params) const {
//     return _Tensor(layout_.slice(params), data_);
// }

// // auto slices(const size_t axis, KeepDim keepdim = KeepDim::False) const {
// //     if (axis >= rank()) {
// //         std::stringstream ss;
// //         ss << "axis `" << axis << "` out of bounds, rank=" << rank();
// //         throw std::invalid_argument(ss.str());
// //     }

// //     Layout layout(layout_);
// //     auto data = data_;

// //     return layout.slices(axis, keepdim) |
// //         transform([this, layout, data](const Layout &l) { return _Tensor(l, data); });
// // }

// // auto slices(KeepDim keepdim = KeepDim::False) const {
// //     return slices(0u, keepdim);
// // }

// auto view(const std::vector<size_t> &extents) const { return _Tensor(layout_.view(extents), data_); }

// auto squeeze() const { return _Tensor(layout_.squeeze(), data_); }

// auto squeeze(const std::unordered_set<size_t> &axes) const { return _Tensor(layout_.squeeze(axes), data_); }

// class Iterator {
//     std::shared_ptr<T[]> data;
//     Layout::Iterator offsets;

//   public:
//     using difference_type = int;
//     using value_type = T;

//     Iterator() = default;

//     Iterator(const std::shared_ptr<T[]> &data, Layout::Iterator offsets) : data(data), offsets(offsets) {}

//     bool operator==(Iterator const &other) const { return offsets == other.offsets; }

//     bool operator!=(Iterator const &other) const { return !(*this == other); }

//     Iterator &operator++() {
//         ++offsets;
//         return *this;
//     }

//     Iterator operator++(int) {
//         Iterator tmp = *this;
//         ++offsets;
//         return tmp;
//     }

//     value_type &operator*() const { return data[*offsets]; }
// };

// auto begin() const { return Iterator{data_, layout_.begin()}; }

// auto end() const { return Iterator{data_, layout_.end()}; }

// auto cbegin() const { return Iterator{data_, layout_.begin()}; }

// auto cend() const { return Iterator{data_, layout_.end()}; }

// const T& item() const {
//     if (size() != 1) {
//         throw std::runtime_error("item() requires a single element _tensor");
//     }

//     return data_[layout().item()];
// }

// T& item() {
//     if (size() != 1) {
//         throw std::runtime_error("item() requires a single element _tensor");
//     }

//     return data_[layout().item()];
// }

// _Tensor operator+(const _Tensor &other) const {
//     _Tensor out(layout_.broadcast(other.extents()));
//     add(out, *this, other);
//     return out;
// }
// };

// #include <lofi/ops/cpu.hpp>

// #ifdef __CUDACC__
// #include <lofi/ops/cuda.hpp>
// #endif

template <typename T, Device D> class Tensor {
    using value_type = T;
    using context_type = TensorCtx<value_type, D>;
    using context_ptr_type = std::shared_ptr<context_type>;
    using tensor_data_type = _Tensor<value_type, D>;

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

    CALLABLE_HOST T* data_ptr() { return ctx_->data.data();}
    CALLABLE_HOST T* grad_ptr() { return ctx_->grad.data();}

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

    CALLABLE_HOST Tensor operator-(const T &scalar) {
        Tensor out(ctx_->extents());
        subtract(out.ctx_, ctx_, scalar);
        return out;
    }
};

template <typename T, Device DST, Device SRC>
void copy(Tensor<T, DST> &dst, Tensor<T, SRC> &src) {
    copy(dst.data(), src.data());
    copy(dst.grad(), src.grad());
}