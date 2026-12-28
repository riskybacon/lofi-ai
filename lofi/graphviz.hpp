/**
 * @brief Draws the graph of a tensor with Graphviz
 */
#pragma once

#include <cstdlib>
#include <format>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>

#include <lofi/tensor.hpp>

/**
 * @brief The graph of all tensors that root depends on, in the DOT language
 *
 * Tensors are boxes with their label and their extents. The operations between them are ellipses.
 *
 * @param rankdir "LR" to draw it from left to right, "TB" from top to bottom
 */
template <typename T, Device D>
std::string to_dot(const Tensor<T, D> &root, const std::string &rankdir = "LR") {
    const auto nodes = topological_order(root.node());
    std::unordered_map<const Node *, size_t> ids;
    for (const auto *node : nodes) {
        ids.emplace(node, ids.size());
    }

    std::ostringstream out;
    out << "digraph G {\nrankdir=" << rankdir << ";\n";
    for (const auto *node : nodes) {
        const size_t id = ids.at(node);
        out << "t" << id << " [label=\"{" << node->label << " | " << node->layout.extents() << "}\", shape=record];\n";
        if (node->op.empty()) {
            continue;
        }
        out << "op" << id << " [label=\"" << node->op << "\"];\n"
            << "op" << id << " -> t" << id << ";\n";
        for (const auto &input : node->prev) {
            out << "t" << ids.at(input.get()) << " -> op" << id << ";\n";
        }
    }
    out << "}\n";
    return out.str();
}

/**
 * @brief Write the graph to NAME.dot, and also draw it as NAME.svg if Graphviz is installed
 */
template <typename T, Device D>
void draw_graph(const Tensor<T, D> &root, const std::string &name, const std::string &rankdir = "LR") {
    std::ofstream(name + ".dot") << to_dot(root, rankdir);
    if (std::system(std::format("dot -Tsvg {0}.dot -o {0}.svg", name).c_str()) == 0) {
        std::cout << std::format("The graph is in {}.svg", name) << std::endl;
    } else {
        std::cout << std::format("The graph is in {}.dot. Install Graphviz to draw it.", name) << std::endl;
    }
}
