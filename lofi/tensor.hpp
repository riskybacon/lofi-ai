#pragma once
#include <iostream>
#include <memory>
#include <sstream>
#include <unordered_set>

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>
// #include <lofi/layout.hpp>
#include <lofi/util.hpp>

#ifdef __CUDACC__
#include <cuda/std/span>
using cuda::std::span;
#else
#include <span>
using std::span;
#endif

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

CALLABLE_ANY void make_strides_row_major(ssize_t *strides, size_t *extents, const size_t n) {
    size_t next_stride = 1;
    for (size_t j = 0; j < n; ++j) {
        const size_t i = n - 1 - j;
        if (extents[i] == 1) {
            strides[i] = 0;
        } else {
            strides[i] = next_stride;
            next_stride *= extents[i];
        }
    }
}

CALLABLE_ANY size_t num_elements(size_t const *const extents, const size_t n) {
    size_t size = 1;
    for (size_t i = 0; i < n; ++i) {
        size *= extents[i];
    }
    return size;
}


template <Device D> struct Layout {
    constexpr static size_t MAX_RANK = 5;
    size_t rank_ = 0;
    size_t extents_[MAX_RANK];
    ssize_t strides_[MAX_RANK];
    ssize_t offset_ = 0;
    size_t size_ = 0;
    size_t mod_ = 0;

  public:
    Layout() = default;

    CALLABLE_HOST Layout(const extent_type &extents) {
        if (extents.size() > MAX_RANK) {
            std::stringstream ss;
            ss << "Layout: extents.size() must be <= 5, got " << extents.size();
            throw std::invalid_argument(ss.str());
        }

        for (size_t i = 0; i < extents.size(); ++i) {
            extents_[i] = extents[i];
        }

        rank_ = extents.size();
        make_strides_row_major(strides_, extents_, rank_);

        offset_ = 0;
        size_ = num_elements(extents.data(), extents.size());
        mod_ = size_;
    }

#ifdef __CUDACC__
    CALLABLE_HOST static void initialize_cuda(Layout *layout, const extent_type &extents) {
        Layout layout_tmp(extents);
        initialize_cpu(&layout_tmp, extents);
        CUDA_CALL(cudaMemcpy(layout, &layout_tmp, sizeof(Layout), cudaMemcpyHostToDevice));
    }
#endif

    CALLABLE_ANY size_t rank() const { return rank_; }
    CALLABLE_ANY size_t size() const { return size_; }
    CALLABLE_ANY size_t mod() const { return mod_; }
    CALLABLE_ANY size_t offset() const { return offset_; }

    CALLABLE_ANY auto extents() const { return span<const size_t>(extents_, rank_); }
    CALLABLE_ANY auto strides() const { return span<const ssize_t>(strides_); }
};

template <typename T, Device device_type> class _Tensor {
    using value_type = T;
    using layout_type = Layout<device_type>;

    const layout_type &layout_;
    value_type *data_;

  public:
    _Tensor(const layout_type &layout, value_type *data) : layout_(layout), data_(data) {}

    CALLABLE_ANY layout_type &layout() const { return layout_; }
    CALLABLE_ANY value_type *data() const { return data_; }

    CALLABLE_ANY size_t rank() const { return layout_->rank(); }
    CALLABLE_ANY size_t size() const { return layout_->size(); }
};

#ifdef __CUDACC__
template <typename T> struct cuda_delete {
    void operator()(T ptr) const { CUDA_CALL(cudaFree(ptr)); }
};
#endif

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

template <typename T, Device device_type> class Tensor {
    using value_type = T;
    using context_type = TensorCtx<value_type, device_type>;

    context_type ctx_;

  public:
    CALLABLE_ANY Tensor() {};

    CALLABLE_HOST Tensor(const extent_type &extents) : ctx_(extents) {}

    // Tensor(const shape_type &shape, const std::string &label) : ctx_(std::make_shared<context_type>(shape, label)) {}
    // Tensor(context_ptr_type &&ctx) : ctx_(ctx) {}

    CALLABLE_ANY size_t rank() const { return ctx_.rank(); }
    CALLABLE_ANY size_t size() const { return ctx_.size(); }
    CALLABLE_ANY size_t mod() const { return ctx_.mod(); }
    CALLABLE_ANY size_t offset() const { return ctx_.offset(); }
    CALLABLE_ANY size_t extents(const size_t axis) const { return ctx_.extents(axis); }
    CALLABLE_ANY span<const size_t> extents() const { return ctx_.extents(); }
    CALLABLE_ANY span<const ssize_t> strides() const { return ctx_.strides(); }

    // CALLABLE_HOST fill(value_type value) {
    //     ctx_.fill_value(value);
    // }

    // static Tensor zeros(const extent_type &extents) {
    //     Tensor t(extents);
    //     t.ctx_->fill_value(value_type(0));
    //     return t;
    // }
};