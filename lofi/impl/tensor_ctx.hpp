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

    std::string label;
    std::string op;
    std::function<void()> backward = []() {};
    std::vector<std::shared_ptr<Context>> prev;
    ssize_t degrees = 0;

    // Used for backward pass for max()
    std::vector<size_t> indices;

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
 * @brief element-wise addition of two tensors
 */
template <typename T, Device D>
void add(std::shared_ptr<TensorCtx<T, D>> &out, const std::shared_ptr<TensorCtx<T, D>> &lhs,
         const std::shared_ptr<TensorCtx<T, D>> &rhs) {
    add(out->data, lhs->data, rhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs, rhs};
    lhs->degrees++;
    rhs->degrees++;
    out->op = "+";
    auto weak = make_weak(out, lhs, rhs);
    out->backward = [weak]() {
        auto [out, lhs, rhs] = lock_weak(weak);
        add(lhs->grad, lhs->grad, out->grad);
        add(rhs->grad, rhs->grad, out->grad);
    };
}

/**
 * @brief element-wise addition of a tensor and a scalar
 */
template <typename T, Device D> void add(std::shared_ptr<TensorCtx<T, D>> &out, const std::shared_ptr<TensorCtx<T, D>> &lhs, const T &rhs) {
    add(out->data, lhs->data, rhs);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    lhs->degrees++;
    out->op = "+";
    auto weak = make_weak(out, lhs);
    out->backward = [weak]() {
        auto [out, lhs] = lock_weak(weak);
        add(lhs->grad, lhs->grad, out->grad);
    };
}

/**
 * @brief element-wise subtraction of two matrices
 */
template <typename T, Device D>
void subtract(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs,
              std::shared_ptr<TensorCtx<T, D>> &rhs) {
    subtract(out->data, lhs->data, rhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs, rhs};
    lhs->degrees++;
    rhs->degrees++;
    out->op = "-";

    auto weak = make_weak(out, lhs, rhs);
    out->backward = [weak]() {
        auto [out, lhs, rhs] = lock_weak(weak);
        add(lhs->grad, lhs->grad, out->grad);
        subtract(rhs->grad, rhs->grad, out->grad);
    };
}

/**
 * @brief element-wise multiplication of two matrices
 */
template <typename T, Device D>
void multiply(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs,
              std::shared_ptr<TensorCtx<T, D>> &rhs) {
    multiply(out->data, lhs->data, rhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs, rhs};
    lhs->degrees++;
    rhs->degrees++;
    out->op = "*";
    auto weak = make_weak(out, lhs, rhs);
    out->backward = [weak]() {
        // (m x n) = (m x n) * (m x n)
        auto [out, lhs, rhs] = lock_weak(weak);
        multiply_bwd(lhs->grad, rhs->data, out->grad);
        multiply_bwd(rhs->grad, lhs->data, out->grad);
    };
}

/**
 * @brief element-wise multiplication of two matrices
 */
template <typename T, Device D>
void multiply(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs, const T rhs) {
    multiply(out->data, lhs->data, rhs);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    lhs->degrees++;
    out->op = "*";
    auto weak = make_weak(out, lhs);
    out->backward = [weak, rhs]() {
        auto [out, lhs] = lock_weak(weak);
        multiply_bwd(lhs->grad, rhs, out->grad);
    };
}

/**
 * @brief element-wise division of two matrices
 */
template <typename T, Device D>
void divide(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs,
            std::shared_ptr<TensorCtx<T, D>> &rhs) {
    divide(out->data, lhs->data, rhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs, rhs};
    lhs->degrees++;
    rhs->degrees++;
    out->op = "/";
    auto weak = make_weak(out, lhs, rhs);
    out->backward = [weak]() {
        // (m x n) = (m x n) * (m x n)
        auto [out, lhs, rhs] = lock_weak(weak);
        divide_bwd(lhs->grad, rhs->grad, lhs->data, rhs->data, out->grad);
    };
}

/**
 * @brief Matrix multiplication
 */
template <typename T, Device D>
void matmul(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs,
            std::shared_ptr<TensorCtx<T, D>> &rhs) {
    matmul(out->data, lhs->data, rhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs, rhs};
    lhs->degrees++;
    rhs->degrees++;
    out->op = "@";
    auto weak = make_weak(out, lhs, rhs);
    out->backward = [weak]() {
        auto [out, lhs, rhs] = lock_weak(weak);
        const T one(1);
        gemm(CblasNoTrans, CblasTrans, lhs->grad, out->grad, rhs->data, one, one);
        gemm(CblasTrans, CblasNoTrans, rhs->grad, lhs->data, out->grad, one, one);
    };
}

/**
 * @brief element-wise tanh of a matrix
 */
template <typename T, Device D>
void tanh(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs) {
    tanh(out->data, lhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    lhs->degrees++;
    out->op = "tanh";
    auto weak = make_weak(out, lhs);
    out->backward = [weak]() {
        auto [out, lhs] = lock_weak(weak);
        tanh_bwd(lhs->grad, out->data, out->grad);
    };
}

/**
 * @brief element-wise exp of a matrix
 */
template <typename T, Device D> void exp(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs) {
    exp(out->data, lhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    lhs->degrees++;
    out->op = "exp";
    auto weak = make_weak(out, lhs);
    out->backward = [weak]() {
        auto [out, lhs] = lock_weak(weak);
        exp_bwd(lhs->grad, out->data, out->grad);
    };
}

/**
 * @brief element-wise log base 2 of a matrix
 */
template <typename T, Device D> void log(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs) {
    log(out->data, lhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    lhs->degrees++;
    out->op = "log";
    auto weak = make_weak(out, lhs);
    out->backward = [weak]() {
        auto [out, lhs] = lock_weak(weak);
        log_bwd(lhs->grad, lhs->data, out->grad);
    };
}

/**
 * @brief element-wise pow (lhs ** rhs) of a matrix
 */
template <typename T, Device D>
void pow(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs, const T &rhs) {
    pow(out->data, lhs->data, rhs);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    lhs->degrees++;
    std::stringstream ss;
    ss << "pow(" << rhs << ")";
    out->op = ss.str();
    auto weak = make_weak(out, lhs);
    out->backward = [weak, rhs]() {
        auto [out, lhs] = lock_weak(weak);
        pow_bwd(lhs->grad, lhs->data, rhs, out->grad);
    };
}

// /**
//  * @brief select rows and columns from a matrix
//  */
// template <typename T, typename U, Device D>
// void select_rows_and_cols(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs,
//                           std::shared_ptr<TensorCtx<U, D>> &idx) {
//     select_rows_and_cols(out->data, lhs->data, idx->data);

//     if (no_grad_) {
//         return;
//     }

//     out->prev = {lhs};
//     lhs->degrees++;
//     out->op = "select";
//     auto weak = make_weak(out, lhs);
//     out->backward = [weak, idx]() {
//         auto [out, lhs] = lock_weak(weak);
//         select_rows_and_cols_bwd(lhs->grad, out->grad, idx->data);
//     };
// }

// template <typename T, typename U, Device D>
// void select_embeddings(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &emb,
//                        std::shared_ptr<TensorCtx<U, D>> &idx) {
//     select_embeddings(out->data, emb->data, idx->data);

//     if (no_grad_) {
//         return;
//     }

//     out->prev = {emb};
//     emb->degrees++;
//     out->op = "select";
//     auto weak = make_weak(out, emb);
//     out->backward = [weak, idx]() {
//         auto [out, emb] = lock_weak(weak);
//         select_embeddings_bwd(emb->grad, out->grad, idx->data);
//     };
// }

// /**
//  * @brief broads rows from one matrix to another matrix
//  */
// template <typename T, typename U, Device D>
// void broadcast_rows(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &src,
//                     std::shared_ptr<TensorCtx<U, D>> &idx) {
//     broadcast_rows(out->data, src->data, idx->data, assign_op<T>);

//     if (no_grad_) {
//         return;
//     }

//     out->prev = {src};
//     src->degrees++;
//     out->op = "broadcast";
//     auto weak = make_weak(out, src);
//     out->backward = [weak, idx]() {
//         auto [out, src] = lock_weak(weak);
//         broadcast_rows(src->grad, out->grad, idx->data, accumulate_op<T>);
//     };
// }

/**
 * @brief sum a matrix along an axis
 */
template <typename T, Device D>
void sum(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs, const size_t axis) {
    sum(out->data, lhs->data, axis);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    lhs->degrees++;
    std::stringstream ss;
    ss << "sum(" << axis << ")";
    out->op = ss.str();
    auto weak = make_weak(out, lhs);
    out->backward = [weak]() {
        auto [out, lhs] = lock_weak(weak);
        sum_bwd(lhs->grad, out->grad);
    };
}

template <typename T, Device D>
void mean(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs, const size_t axis) {
    mean(out->data, lhs->data, axis);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    lhs->degrees++;
    std::stringstream ss;
    ss << "mean(" << axis << ")";
    out->op = ss.str();
    auto weak = make_weak(out, lhs);
    out->backward = [weak, axis]() {
        auto [out, lhs] = lock_weak(weak);
        mean_bwd(lhs->grad, out->grad, axis);
    };
}

template <typename T, Device D>
void max(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs, const size_t axis) {
    max(out->data, out->indices, lhs->data, axis);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    lhs->degrees++;
    std::stringstream ss;
    ss << "max(axis=" << axis << ")";
    out->op = ss.str();
    auto weak = make_weak(out, lhs);
    out->backward = [weak]() {
        auto [out, lhs] = lock_weak(weak);
        max_bwd(lhs->grad, out->grad, out->indices);
    };
}

template <typename T, Device D>
void stddev(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &lhs, size_t axis,
            const T correction) {
    stddev(out->data, lhs->data, axis, correction);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    lhs->degrees++;
    out->op = "std";
    auto weak = make_weak(out, lhs);
    out->backward = [weak, axis]() {
        auto [out, lhs] = lock_weak(weak);
        stddev_bwd(lhs->grad, lhs->data, out->grad, out->data, axis);
    };
}

template <typename T, Device D>
void batchnorm_1d(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &mean_running,
                  std::shared_ptr<TensorCtx<T, D>> &std_running, const std::shared_ptr<TensorCtx<T, D>> &rhs,
                  const std::shared_ptr<TensorCtx<T, D>> &gamma, const std::shared_ptr<TensorCtx<T, D>> &beta,
                  const T momentum, const T eps) {
    batchnorm_1d(out->data, mean_running->data, std_running->data, rhs->data, gamma->data, beta->data, momentum, eps);

    if (no_grad_) {
        return;
    }

    out->prev = {rhs, gamma};
    rhs->degrees++;
    gamma->degrees++;
    out->op = "batchnorm_1d";

    auto weak = make_weak(out, rhs, gamma);
    out->backward = [weak, eps]() {
        auto [out, rhs, gamma] = lock_weak(weak);
        batchnorm_1d_bwd(rhs->grad, out->grad, rhs->data, gamma->data, eps);
    };
}

template <typename T, typename U, Device D>
void cross_entropy_loss(std::shared_ptr<TensorCtx<T, D>> &out, std::shared_ptr<TensorCtx<T, D>> &logits,
                        const std::shared_ptr<TensorCtx<U, D>> &labels, size_t axis) {
    cross_entropy_loss(out->data, logits->data, labels->data, axis);

    if (no_grad_) {
        return;
    }

    out->prev = {logits};
    logits->degrees++;
    out->op = "cross_entropy_loss";

    auto weak = make_one_weak(logits);
    out->backward = [weak, labels, axis]() {
        auto logits = lock_one_weak(weak);
        cross_entropy_loss_bwd(logits->grad, logits->data, labels->data, axis);
    };
}

template <typename T, Device D, typename Func> void bfs(std::shared_ptr<TensorCtx<T, D>> &root, Func func) {
    using ptr_t = std::shared_ptr<TensorCtx<T, D>>;
    std::unordered_set<ptr_t> visited;
    std::queue<ptr_t> q;

    root->degrees = 0;
    q.push(root);
    visited.insert(root);

    while (q.size() > 0) {
        auto ctx = q.front();
        q.pop();
        func(ctx);

        for (auto &child : ctx->prev) {
            if (!visited.contains(child)) {
                q.push(child);
                visited.insert(child);
            }
        }
    }
}

template <typename T, Device D, typename Func> void topo(std::shared_ptr<TensorCtx<T, D>> &root, Func func) {
    using ptr_t = std::shared_ptr<TensorCtx<T, D>>;
    std::unordered_set<ptr_t> visited;
    std::queue<ptr_t> q;

    root->degrees = 0;
    q.push(root);
    visited.insert(root);

    while (q.size() > 0) {
        auto ctx = q.front();
        q.pop();
        func(ctx);

        for (auto &child : ctx->prev) {
            child->degrees--;
            if (child->degrees == 0 && !visited.contains(child)) {
                q.push(child);
                visited.insert(child);
            }
        }
    }
}

template <typename T, Device D> void backward(std::shared_ptr<TensorCtx<T, D>> &root, bool first_grad_to_one = true) {
    if (first_grad_to_one) {
        root->grad = static_cast<T>(1);
    }
    topo(root, [](auto &ctx) { ctx->backward(); });
}

template <typename T, Device D> void zero_grad(std::shared_ptr<TensorCtx<T, D>> &root) {
    bfs(root, [](auto &ctx) { ctx->grad = static_cast<T>(0); });
}
