/**
 * @brief Walks through a graph of operations. Works for every type of node that has a list `prev` with its inputs.
 */
#pragma once

#include <memory>
#include <queue>
#include <unordered_map>
#include <unordered_set>

static bool no_grad_ = false;

/**
 * @brief While an instance exists, operations are not added to the graph
 */
struct no_grad {
    bool prev_no_grad;
    no_grad() : prev_no_grad(no_grad_) { no_grad_ = true; }
    ~no_grad() { no_grad_ = prev_no_grad; }
};

/**
 * @brief Call func once for each node that root depends on, including root
 */
template <typename Node, typename Func> void bfs(const std::shared_ptr<Node> &root, Func func) {
    using ptr_t = std::shared_ptr<Node>;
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
template <typename Node, typename Func> void topo(const std::shared_ptr<Node> &root, Func func) {
    using ptr_t = std::shared_ptr<Node>;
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
