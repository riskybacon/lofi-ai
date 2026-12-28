/**
 * @brief The nodes that tensors are made of
 */
#pragma once

#include <algorithm>
#include <cassert>
#include <functional>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <lofi/device.hpp>
#include <lofi/layout.hpp>
#include <lofi/loops.hpp>

/**
 * @brief Memory for the values of a tensor and all of its views, or for their gradients
 *
 * Its type doesn't say what the elements are and on which device, so that nodes with different types
 * can be in one graph. Tensor<T, D> knows that, and only Tensor should use values<T, D>().
 */
class Buffer {
    using SetZero = void (*)(void *values, size_t num_bytes);

    std::shared_ptr<void> values_; // Also knows how to free the memory
    size_t size_;
    size_t element_size_;
    SetZero set_zero_;
    size_t version_ = 0;
    bool is_result_ = false;
    const Recording *created_in_ = current_recording.get();

    /**
     * @brief Whether a CudaGraph is recorded, and this buffer already existed before
     */
    bool is_from_outside() const { return current_recording && current_recording.get() != created_in_; }

  public:
    /**
     * @param values Existing memory, or nullptr to allocate it when it is first used
     * @param size The number of elements
     * @param set_zero How to set memory on this device to zero
     */
    Buffer(std::shared_ptr<void> values, const size_t size, const size_t element_size, const SetZero set_zero)
        : values_(std::move(values)), size_(size), element_size_(element_size), set_zero_(set_zero) {}

    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;

    /**
     * @brief A buffer for the same type of elements on the same device, without memory yet
     */
    std::shared_ptr<Buffer> empty_like(const size_t size) const {
        return std::make_shared<Buffer>(nullptr, size, element_size_, set_zero_);
    }

    size_t size() const { return size_; }

    /**
     * @brief The values. They are allocated, and set to 0, when they are first used. Tensors that
     *        never get a gradient therefore don't need memory for one. Call mark_changed() after
     *        changing them.
     */
    template <typename T, Device D>
    T *values() {
        static_assert(std::is_arithmetic_v<T>, "the elements must be numbers, because set_zero() sets all bytes to 0");
        assert(sizeof(T) == element_size_ && set_zero_ == Memory<D>::set_zero);
        if (!values_) {
            // A graph would set the values to 0 each time it runs. That is only right if it also creates them.
            const auto recording = is_from_outside() ? std::exchange(current_recording, nullptr) : nullptr;
            values_ = Memory<D>::template allocate<T>(size_);
            set_zero_(values_.get(), size_ * element_size_);
            if (recording) {
                current_recording = recording;
            }
        }
        return static_cast<T *>(values_.get());
    }

    void set_zero() {
        if (!values_ && is_from_outside()) {
            throw std::logic_error(
                "a CudaGraph can't set a gradient to 0 that doesn't exist yet. Call the function once "
                "before recording it.");
        }
        if (values_) {
            set_zero_(values_.get(), size_ * element_size_);
            mark_changed();
        }
    }

    /**
     * @brief Add x to the elements that layout contains, which have type T. If it repeats an element, this adds the
     *        sum of its copies.
     */
    template <typename T, typename From, Device D>
    void add(const Layout &layout, const Elements<From, D> &x) {
        add_elements(Elements<T, D>{values<T, D>(), layout}, x);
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
 *
 * A node doesn't have the element type and the device in its type, because the inputs of an operation can
 * have others than its result.
 */
struct Node {
    std::shared_ptr<Buffer> data;
    std::shared_ptr<Buffer> grad;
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
    Node(std::shared_ptr<Buffer> values, const Layout &layout)
        : data(std::move(values)), grad(data->empty_like(layout.size())), layout(layout),
          grad_layout(layout.compact()) {}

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
