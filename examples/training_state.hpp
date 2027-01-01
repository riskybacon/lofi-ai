/**
 * @brief What a training needs to go on later as if it had never stopped
 */
#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <random>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <lofi/nn.hpp>

/**
 * @brief A model, its optimizer, the number of steps so far, and the random number generator
 *
 *     save(TrainingState(model, adam, num_steps, gen), path);
 *
 *     const TrainingState state(model, adam, 0, gen);
 *     load(state, path); // Also changes the model and the optimizer
 *     num_steps = state.num_steps.item();
 *     gen = state.generator();
 *
 * All of it is in one file, so that a power failure can't leave new weights with an old optimizer.
 */
template <std::derived_from<Module> Model, std::derived_from<Module> Optimizer>
struct TrainingState : Module {
    const Model &model;
    const Optimizer &optimizer;
    Tensor<size_t> num_steps;
    Tensor<size_t> random_numbers; //< What the generator consists of

    TrainingState(const Model &model, const Optimizer &optimizer, const size_t num_steps, const std::mt19937 &gen)
        : model(model), optimizer(optimizer), num_steps({}, {num_steps}), random_numbers(numbers_of(gen)) {}

    std::mt19937 generator() const {
        std::stringstream text;
        std::ranges::copy(random_numbers, std::ostream_iterator<size_t>(text, " "));
        std::mt19937 gen;
        if (!(text >> gen)) {
            throw std::runtime_error("TrainingState: these numbers aren't a random number generator");
        }
        return gen;
    }

    auto members(this auto &self) {
        return std::tuple{named("model", self.model), named("optimizer", self.optimizer),
                          not_trained("num_steps", self.num_steps), not_trained("random_numbers", self.random_numbers)};
    }

  private:
    // The standard library only gives them as text
    static Tensor<size_t> numbers_of(const std::mt19937 &gen) {
        std::stringstream text;
        text << gen;
        const std::vector<size_t> numbers(std::istream_iterator<size_t>(text), {});
        return Tensor<size_t>({numbers.size()}, numbers);
    }
};
