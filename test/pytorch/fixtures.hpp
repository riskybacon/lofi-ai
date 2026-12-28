/**
 * @brief Compares tensors with files that PyTorch wrote
 */
#pragma once

#include <format>
#include <iostream>
#include <ranges>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <lofi/tensor.hpp>
#include <lofi/test_helper.hpp>

class Fixtures {
    std::string directory_;
    std::unordered_map<std::string, std::vector<size_t>> shapes_;

  public:
    Fixtures(std::string directory, std::unordered_map<std::string, std::vector<size_t>> shapes)
        : directory_(std::move(directory)), shapes_(std::move(shapes)) {}

    /**
     * @param suffix ".grad" for the gradient
     */
    template <typename T>
    Tensor<T> load(const std::string &name, const std::string &suffix = "") const {
        return Tensor<T>(shapes_.at(name), read_numpy_array<T>(std::format("{}/{}{}.bin", directory_, name, suffix)));
    }

    /**
     * @brief Compare the values of all nodes, then call backward() on the last one, and compare all gradients
     */
    void check(std::vector<std::pair<Tensor<float>, std::string>> nodes) const {
        for (auto &[node, name] : nodes) {
            node.label() = name;
            std::cout << std::format("Checking {}", name) << std::endl;
            is_close(node, load<float>(name));
        }

        nodes.back().first.backward();
        for (const auto &[node, name] : std::views::reverse(nodes)) {
            std::cout << std::format("Checking the gradient of {}", name) << std::endl;
            is_close(node.grad(), load<float>(name, ".grad"));
        }
    }
};
