/**
 * @brief computational graph for automatic differentiation
 */
#pragma once

#include <functional>
#include <iostream>
#include <memory>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <lofi/storage.hpp>

static size_t ref_count = 0;
static bool no_grad_ = false;

struct no_grad {
    bool prev_no_grad;
    no_grad() : prev_no_grad(no_grad_) { no_grad_ = true; }
    ~no_grad() { no_grad_ = prev_no_grad; }
};

/**
 * @brief A node in a graph
 *
 * Holds the "context" for a node in the graph. The context contains the output
 * from the operation and the gradient from the backward pass.
 */
template <typename T>
struct Context {
    using value_type = T;
    using storage_type = MatrixStorage<T>;
    using shape_type = std::array<size_t, 2>;

    storage_type data;
    storage_type grad;

    std::string label;
    std::string op;
    std::function<void()> backward = []() {};
    std::vector<std::shared_ptr<Context>> prev;

    // Used for backward pass for max()
    std::vector<size_t> indices;

    Context() = delete;
    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;

    Context(const shape_type &shape) : data(shape), grad(shape) { ref_count++; }
    Context(const shape_type &shape, const std::string &label) : data(shape), grad(shape), label(label) { ref_count++; }
    const shape_type &shape() const { return data.shape; }
    ~Context() { ref_count--; }
};

/**
 * @brief Convert a single shared pointer into a weak pointer
 */
template <typename T>
auto make_one_weak(const std::shared_ptr<T> &sp) {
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
auto lock_one_weak(const std::weak_ptr<T> &wp) {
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
auto lock_weak(const std::tuple<std::weak_ptr<Ts>...> &weak_tuple) {
    return std::apply([](const auto &...weak_ptrs) { return std::make_tuple(lock_one_weak(weak_ptrs)...); },
                      weak_tuple);
}

/**
 * @brief element-wise addition of two matrices
 */
template <typename T>
void add(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs, std::shared_ptr<Context<T>> &rhs) {
    add(out->data, lhs->data, rhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs, rhs};
    out->op = "+";
    auto weak = make_weak(out, lhs, rhs);
    out->backward = [weak]() {
        auto [out, lhs, rhs] = lock_weak(weak);
        add_bwd(lhs->grad, out->grad);
        add_bwd(rhs->grad, out->grad);
    };
}

/**
 * @brief element-wise addition of two matrices
 */
template <typename T>
void add(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs, const T &rhs) {
    add(out->data, lhs->data, rhs);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    out->op = "+";
    auto weak = make_weak(out, lhs);
    out->backward = [weak]() {
        auto [out, lhs] = lock_weak(weak);
        add_bwd(lhs->grad, out->grad);
    };
}

/**
 * @brief element-wise subtraction of two matrices
 */
template <typename T>
void subtract(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs, std::shared_ptr<Context<T>> &rhs) {
    subtract(out->data, lhs->data, rhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs, rhs};
    out->op = "-";

    auto weak = make_weak(out, lhs, rhs);
    out->backward = [weak]() {
        auto [out, lhs, rhs] = lock_weak(weak);
        add_bwd(lhs->grad, out->grad);
        add_bwd(rhs->grad, out->grad, static_cast<T>(-1));
    };
}

/**
 * @brief element-wise multiplication of two matrices
 */
template <typename T>
void multiply(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs, std::shared_ptr<Context<T>> &rhs) {
    multiply(out->data, lhs->data, rhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs, rhs};
    out->op = "*";
    auto weak = make_weak(out, lhs, rhs);
    out->backward = [weak]() {
        // (m x n) = (m x n) * (m x n)
        auto [out, lhs, rhs] = lock_weak(weak);
        multiply_bwd(lhs->grad, rhs->grad, lhs->data, rhs->data, out->grad);
    };
}

/**
 * @brief element-wise multiplication of two matrices
 */
template <typename T>
void multiply(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs, const T rhs) {
    multiply(out->data, lhs->data, rhs);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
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
template <typename T>
void divide(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs, std::shared_ptr<Context<T>> &rhs) {
    divide(out->data, lhs->data, rhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs, rhs};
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
template <typename T>
void matmul(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs, std::shared_ptr<Context<T>> &rhs) {
    matmul(out->data, lhs->data, rhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs, rhs};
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
template <typename T>
void tanh(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs) {
    tanh(out->data, lhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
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
template <typename T>
void exp(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs) {
    exp(out->data, lhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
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
template <typename T>
void log(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs) {
    log(out->data, lhs->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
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
template <typename T>
void pow(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs, const T &rhs) {
    pow(out->data, lhs->data, rhs);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    std::stringstream ss;
    ss << "pow(" << rhs << ")";
    out->op = ss.str();
    auto weak = make_weak(out, lhs);
    out->backward = [weak, rhs]() {
        auto [out, lhs] = lock_weak(weak);
        pow_bwd(lhs->grad, lhs->data, rhs, out->grad);
    };
}

/**
 * @brief select rows and columns from a matrix
 */
template <typename T, typename U>
void select_rows_and_cols(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs,
                          std::shared_ptr<Context<U>> &idx) {
    select_rows_and_cols(out->data, lhs->data, idx->data);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    out->op = "select";
    auto weak = make_weak(out, lhs);
    out->backward = [weak, idx]() {
        auto [out, lhs] = lock_weak(weak);
        select_rows_and_cols_bwd(lhs->grad, out->grad, idx->data);
    };
}

template <typename T, typename U>
void select_embeddings(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &emb,
                       std::shared_ptr<Context<U>> &idx) {
    select_embeddings(out->data, emb->data, idx->data);

    if (no_grad_) {
        return;
    }

    out->prev = {emb};
    out->op = "select";
    auto weak = make_weak(out, emb);
    out->backward = [weak, idx]() {
        auto [out, emb] = lock_weak(weak);
        select_embeddings_bwd(emb->grad, out->grad, idx->data);
    };
}

/**
 * @brief broads rows from one matrix to another matrix
 */
template <typename T, typename U>
void broadcast_rows(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &src,
                    std::shared_ptr<Context<U>> &idx) {
    broadcast_rows(out->data, src->data, idx->data, assign_op<T>);

    if (no_grad_) {
        return;
    }

    out->prev = {src};
    out->op = "broadcast";
    auto weak = make_weak(out, src);
    out->backward = [weak, idx]() {
        auto [out, src] = lock_weak(weak);
        broadcast_rows_bwd(src->grad, out->grad, idx->data);
    };
}

/**
 * @brief sum a matrix along an axis
 */
template <typename T>
void sum(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs, const size_t axis) {
    sum(out->data, lhs->data, axis);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    std::stringstream ss;
    ss << "sum(" << axis << ")";
    out->op = ss.str();
    auto weak = make_weak(out, lhs);
    out->backward = [weak]() {
        auto [out, lhs] = lock_weak(weak);
        sum_bwd(lhs->grad, out->grad);
    };
}

template <typename T>
void mean(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs, const size_t axis) {
    mean(out->data, lhs->data, axis);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    std::stringstream ss;
    ss << "mean(" << axis << ")";
    out->op = ss.str();
    auto weak = make_weak(out, lhs);
    out->backward = [weak, axis]() {
        auto [out, lhs] = lock_weak(weak);
        mean_bwd(lhs->grad, out->grad, axis);
    };
}

template <typename T>
void max(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs, const size_t axis) {
    max(out->data, out->indices, lhs->data, axis);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    std::stringstream ss;
    ss << "max(axis=" << axis << ")";
    out->op = ss.str();
    auto weak = make_weak(out, lhs);
    out->backward = [weak, axis]() {
        auto [out, lhs] = lock_weak(weak);
        max_bwd(lhs->grad, out->grad, out->indices, axis);
    };
}

template <typename T>
void stddev(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &lhs, size_t axis, const T correction) {
    stddev(out->data, lhs->data, axis, correction);

    if (no_grad_) {
        return;
    }

    out->prev = {lhs};
    out->op = "std";
    auto weak = make_weak(out, lhs);
    out->backward = [weak, axis]() {
        auto [out, lhs] = lock_weak(weak);
        stddev_bwd(lhs->grad, lhs->data, out->grad, out->data, axis);
    };
}

template <typename T>
void batchnorm_1d(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &mean_running,
                  std::shared_ptr<Context<T>> &std_running, const std::shared_ptr<Context<T>> &rhs,
                  const std::shared_ptr<Context<T>> &gamma, const std::shared_ptr<Context<T>> &beta, const T momentum,
                  const T eps) {
    batchnorm_1d(out->data, mean_running->data, std_running->data, rhs->data, gamma->data, beta->data, momentum, eps);

    if (no_grad_) {
        return;
    }

    out->prev = {rhs, gamma, beta};
    out->op = "batchnorm_1d";

    auto weak = make_weak(out, rhs, gamma, beta);
    out->backward = [weak, eps]() {
        auto [out, rhs, gamma, beta] = lock_weak(weak);
        batchnorm_1d_bwd(rhs->grad, gamma->grad, beta->grad, out->grad, rhs->data, gamma->data, eps);
    };
}

template <typename T, typename U>
void cross_entropy_loss(std::shared_ptr<Context<T>> &out, std::shared_ptr<Context<T>> &logits,
                        const std::shared_ptr<Context<U>> &labels, size_t axis) {
    cross_entropy_loss(out->data, logits->data, labels->data, axis);

    if (no_grad_) {
        return;
    }

    out->prev = {logits};
    out->op = "cross_entropy_loss";

    auto weak = make_weak(out, logits);
    out->backward = [weak, labels, axis]() {
        auto [out, logits] = lock_weak(weak);
        cross_entropy_loss_bwd(logits->grad, out->grad, logits->data, labels->data, axis);
    };
}

/**
 * @brief Call func once for each node that root depends on, including root
 */
template <typename T, typename Func>
void bfs(std::shared_ptr<Context<T>> &root, Func func) {
    using ptr_t = std::shared_ptr<Context<T>>;
    std::unordered_set<ptr_t> visited;
    std::queue<ptr_t> q;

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

/**
 * @brief Call func once for each node that root depends on, including root. A node is visited only
 *        after every node that uses it, so that its gradient is complete.
 *
 * Uses are counted here, starting from root, and not when an operation is created. A node can also
 * be used by operations that root doesn't depend on. Those are never visited, so waiting for them
 * would mean that the node is never visited either.
 */
template <typename T, typename Func>
void topo(std::shared_ptr<Context<T>> &root, Func func) {
    using ptr_t = std::shared_ptr<Context<T>>;
    std::unordered_map<ptr_t, size_t> uses;
    std::queue<ptr_t> q;

    bfs(root, [&uses](const auto &ctx) {
        for (const auto &child : ctx->prev) {
            uses[child]++;
        }
    });

    q.push(root);

    while (q.size() > 0) {
        auto ctx = q.front();
        q.pop();
        func(ctx);

        for (const auto &child : ctx->prev) {
            if (--uses[child] == 0) {
                q.push(child);
            }
        }
    }
}

template <typename T>
void backward(std::shared_ptr<Context<T>> &root, bool first_grad_to_one = true) {
    if (first_grad_to_one) {
        root->grad = static_cast<T>(1);
    }
    topo(root, [](auto &ctx) { ctx->backward(); });
}

template <typename T>
void zero_grad(std::shared_ptr<Context<T>> &root) {
    bfs(root, [](auto &ctx) { ctx->grad = static_cast<T>(0); });
}

template <typename T>
std::tuple<bool, std::string> is_close(const std::shared_ptr<Context<T>> &a, const std::shared_ptr<Context<T>> &b) {
    const auto [data_close, data_close_str] = is_close(a->data, b->data);
    const auto [grad_close, grad_close_str] = is_close(a->grad, b->grad);

    if (!data_close || !grad_close) {
        std::stringstream ss;
        ss << "data: `" << data_close_str << "`, grad: `" << grad_close_str << "`";
        return {false, ss.str()};
    }

    return {true, ""};
}