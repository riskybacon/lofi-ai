/**
 * @brief The order of the operations in a graph. Works for every type of node that has a list `prev` with its inputs.
 */
#pragma once

#include <memory>
#include <unordered_map>
#include <vector>

// Each thread has its own flag, as in PyTorch
inline thread_local bool no_grad_ = false;

/**
 * @brief While an instance exists, operations are not added to the graph
 */
struct no_grad {
    const bool prev_no_grad = no_grad_;

    [[nodiscard]] no_grad() { no_grad_ = true; } // `no_grad();` without a name would end immediately
    no_grad(const no_grad &) = delete;
    ~no_grad() { no_grad_ = prev_no_grad; }
};

/**
 * @brief All nodes that root depends on, including root. A node comes after every node that uses it,
 *        so its gradient is complete when the nodes are visited in this order.
 *
 * Uses are counted here, starting from root, and not when an operation is created. A node can also
 * be used by operations that root doesn't depend on. Those are never visited, so waiting for them
 * would mean that the node is never visited either.
 */
template <typename Node>
std::vector<Node *> topological_order(const std::shared_ptr<Node> &root) {
    std::unordered_map<Node *, size_t> uses;
    std::vector<Node *> nodes = {root.get()};
    for (size_t i = 0; i < nodes.size(); ++i) { // nodes grows in this loop
        for (const auto &input : nodes[i]->prev) {
            if (uses[input.get()]++ == 0) {
                nodes.push_back(input.get());
            }
        }
    }

    std::vector<Node *> order = {root.get()};
    for (size_t i = 0; i < order.size(); ++i) {
        for (const auto &input : order[i]->prev) {
            if (--uses[input.get()] == 0) {
                order.push_back(input.get());
            }
        }
    }
    return order;
}
