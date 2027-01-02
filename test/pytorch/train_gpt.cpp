/**
 * @brief Trains a GPT with the start values and batches that compare_training.py writes to stdin
 *
 * Prints the loss of each step, and then all elements of the parameters.
 */
#include <format>
#include <iostream>
#include <random>

#include <examples/gpt.hpp>
#include <lofi/optim.hpp>
#include <test/pytorch/training.hpp>

int main() {
    if (is_gpu_missing()) {
        return 77; // Skips the test
    }
    const GptConfig config{.vocab_size = read<size_t>(),
                           .context_size = read<size_t>(),
                           .channels = read<size_t>(),
                           .heads = read<size_t>(),
                           .layers = read<size_t>(),
                           .dropout = read<double>()};
    const auto num_steps = read<size_t>();
    const auto batch = read<size_t>();
    const auto learning_rate = read<double>();
    const auto weight_decay = read<double>();
    const auto max_norm = read<double>();

    std::mt19937 gen;
    Gpt<double, device> model(config, gen);
    const auto parameters = model.parameters();
    read_parameters(parameters);

    Adam<double, device> adam(parameters, {.weight_decay = weight_decay});
    gen.seed(0); // PyTorch calculates the same random numbers for dropout
    for (size_t step = 0; step < num_steps; ++step) {
        model.train(step % 2 == 1); // Every second step has no dropout
        const auto tokens = read_tensor<size_t>({batch, config.context_size});
        const auto next_tokens = read_tensor<size_t>({batch, config.context_size});
        const auto loss = model.loss(tokens, next_tokens);
        std::cout << std::format("{}\n", loss.item());
        loss.zero_grad();
        loss.backward();
        clip_grad_norm(parameters, max_norm);
        adam.step(learning_rate);
    }
    print_parameters(parameters);
    return 0;
}
