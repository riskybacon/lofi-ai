/**
 * @brief Trains the model of examples/digits.hpp with the start values and images that compare_digits.py writes to
 * stdin
 *
 * Prints the loss of each step, and then all elements of the parameters.
 */
#include <format>
#include <iostream>
#include <random>

#include <examples/digits.hpp>
#include <lofi/optim.hpp>
#include <test/pytorch/training.hpp>

int main() {
    if (is_gpu_missing()) {
        return 77; // Skips the test
    }
    const DigitsConfig config{.channels = read<size_t>(), .hidden = read<size_t>()};
    const auto num_steps = read<size_t>();
    const auto batch = read<size_t>();
    const auto learning_rate = read<double>();
    const auto momentum = read<double>();

    std::mt19937 gen;
    DigitsModel<double, device> model(config, gen);
    model.eval(); // Without dropout. compare_training.py tests it.
    const auto parameters = model.parameters();
    read_parameters(parameters);

    SGD<double, device> sgd(parameters, {.momentum = momentum});
    for (size_t step = 0; step < num_steps; ++step) {
        const auto images = read_tensor<double>({batch, 1, digit_size, digit_size});
        const auto labels = read_tensor<size_t>({batch});
        const auto loss = cross_entropy(model(images), labels);
        std::cout << std::format("{}\n", loss.item());
        loss.zero_grad();
        loss.backward();
        sgd.step(learning_rate);
    }
    print_parameters(parameters);
    return 0;
}
