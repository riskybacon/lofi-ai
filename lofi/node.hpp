/**
 * @brief The nodes that tensors are made of
 */
#pragma once

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <lofi/graph.hpp>
#include <lofi/layout.hpp>

/**
 * @brief The values of a tensor and all of its views
 */
template <typename T> class Buffer {
    std::shared_ptr<T[]> values_;
    size_t size_ = 0;
    size_t version_ = 0;

  public:
    explicit Buffer(const size_t size) : size_(size) {}
    Buffer(std::shared_ptr<T[]> values, const size_t size) : values_(values), size_(size) {}

    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;

    size_t size() const { return size_; }

    /**
     * @brief The values. They are allocated, and set to 0, when they are first used. Tensors that
     *        never get a gradient therefore don't need memory for one.
     */
    T *values() {
        if (!values_) {
            values_ = std::make_shared<T[]>(size_);
        }
        return values_.get();
    }

    void set_zero() {
        if (values_) {
            std::fill_n(values_.get(), size_, T{});
        }
    }

    /**
     * @brief Increases when values are changed in place, so that backward() can notice it
     */
    size_t version() const { return version_; }
    void mark_changed() { ++version_; }
};

/**
 * @brief A tensor in the graph: the result of an operation, a view of another node, or a tensor that
 *        was created directly
 *
 * The graph owns its nodes through prev, from the results to the inputs. Nothing points the other
 * way, so a graph is freed together with its last result.
 */
template <typename T> struct Node {
    std::shared_ptr<Buffer<T>> data;
    std::shared_ptr<Buffer<T>> grad;
    Layout layout;      //< Where the elements are in data
    Layout grad_layout; //< Where their gradients are in grad. Has the same extents as layout.

    std::string label;
    std::string op;
    std::vector<std::shared_ptr<Node>> prev;

    // Adds to the gradients of prev, given the gradient of this node. Empty if there is nothing to do.
    std::function<void(Node &out)> backward;

    // A view that uses the gradient of the node that it is a view of
    bool shares_grad = false;
    bool has_views = false;

    /**
     * @brief A node with a gradient of its own
     */
    Node(std::shared_ptr<Buffer<T>> data, const Layout &layout)
        : data(data), grad(std::make_shared<Buffer<T>>(layout.size())), layout(layout), grad_layout(layout.extents()) {}

    Node(const Node &) = delete;
    Node &operator=(const Node &) = delete;
};

/**
 * @brief What a backward function can access of its output or of one of its inputs
 */
template <typename T> class Operand {
    Node<T> &node_;
    size_t version_;

  public:
    Operand(Node<T> &node, const size_t version) : node_(node), version_(version) {}

    const Layout &layout() const { return node_.layout; }
    const Layout &grad_layout() const { return node_.grad_layout; }

    /**
     * @brief The values that the operation used. Throws if they were changed since then.
     */
    const T *data() const {
        if (node_.data->version() != version_) {
            throw std::runtime_error("backward: values that are needed for a gradient were changed in place");
        }
        return node_.data->values();
    }

    /**
     * @brief The gradient. For inputs, only add to it, because other operations do that as well.
     */
    T *grad() const { return node_.grad->values(); }
};

/**
 * @brief Add an operation to the graph
 *
 * @param out The result of the operation
 * @param op The name of the operation
 * @param backward Called as backward(out, inputs...) with an Operand for each. It must not capture
 *                 out, because out owns it, so neither of them would ever be freed.
 * @param inputs The nodes that the operation used
 */
template <typename T, typename Func, typename... Inputs>
void record(const std::shared_ptr<Node<T>> &out, const std::string &op, Func backward,
            const std::shared_ptr<Inputs> &...inputs) {
    if (no_grad_) {
        return;
    }

    const std::array versions = {out->data->version(), inputs->data->version()...};
    out->op = op;
    out->prev = {inputs...};
    out->backward = [backward, versions](Node<T> &out) {
        [&]<size_t... I>(std::index_sequence<I...>) {
            backward(Operand<T>(out, versions[0]), Operand<T>(*out.prev[I], versions[I + 1])...);
        }(std::index_sequence_for<Inputs...>{});
    };
}
