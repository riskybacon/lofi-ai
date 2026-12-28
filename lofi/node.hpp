/**
 * @brief The nodes that tensors are made of
 */
#pragma once

#include <algorithm>
#include <functional>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <lofi/layout.hpp>
#include <lofi/loops.hpp>

/**
 * @brief Memory for the values of a tensor and all of its views, or for their gradients
 */
template <typename T>
class Buffer {
    std::shared_ptr<T[]> values_;
    size_t size_ = 0;
    size_t version_ = 0;
    bool is_result_ = false;

  public:
    explicit Buffer(const size_t size) : size_(size) {}
    Buffer(std::shared_ptr<T[]> values, const size_t size) : values_(std::move(values)), size_(size) {}

    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;

    size_t size() const { return size_; }

    /**
     * @brief The values. They are allocated, and set to 0, when they are first used. Tensors that
     *        never get a gradient therefore don't need memory for one. Call mark_changed() after
     *        changing them.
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
            mark_changed();
        }
    }

    /**
     * @brief Add x to the elements that layout contains. If it repeats an element, this adds the sum of its copies.
     */
    void add(const Layout &layout, const Elements<T> &x) {
        for_each_element([](T &to, const T &from) { to += from; }, Elements<T>{values(), layout}, x);
        mark_changed();
    }

    /**
     * @brief Increases with every change, so that backward() can notice if values that it needs were changed
     */
    size_t version() const { return version_; }
    void mark_changed() { ++version_; }

    /**
     * @brief Throw if the values were changed since they had this version
     */
    void check_version(const size_t version) const {
        if (version != version_) {
            throw std::runtime_error("backward: values that are needed for a gradient were changed in place");
        }
    }

    /**
     * @brief Whether the values were computed by an operation in the graph
     */
    bool is_result() const { return is_result_; }
    void mark_result() { is_result_ = true; }
};

/**
 * @brief A tensor in the graph: the result of an operation, a view of another node, or a tensor that
 *        was created directly
 *
 * The graph owns its nodes through prev, from the results to the inputs. Nothing points the other
 * way, so a graph is freed together with its last result.
 */
template <typename T>
struct Node {
    std::shared_ptr<Buffer<T>> data;
    std::shared_ptr<Buffer<T>> grad;
    Layout layout;      //< Where the elements are in data
    Layout grad_layout; //< Where their gradients are in grad. Has the same extents as layout.

    std::string label;
    std::string op;
    std::vector<std::shared_ptr<Node>> prev;

    // Adds to the gradients of prev, given the gradient of this node. Empty if there is nothing to do.
    std::function<void(Node &out)> backward;

    bool shares_grad = false; //< This is a view that uses the gradient of prev[0]
    bool has_views = false;   //< Views of this node use its gradient

    /**
     * @brief A node with a gradient of its own
     */
    Node(std::shared_ptr<Buffer<T>> data, const Layout &layout)
        : data(std::move(data)), grad(std::make_shared<Buffer<T>>(layout.size())), layout(layout),
          grad_layout(layout.extents()) {}

    Node(const Node &) = delete;
    Node &operator=(const Node &) = delete;

    /**
     * @brief Frees the inputs in a loop. If each node freed its own, a long graph would overflow the stack.
     */
    ~Node() {
        auto unused = std::move(prev);
        while (!unused.empty()) {
            const auto node = std::move(unused.back());
            unused.pop_back();
            if (node.use_count() == 1) {
                std::ranges::move(node->prev, std::back_inserter(unused));
                node->prev.clear();
            }
        }
    }
};
