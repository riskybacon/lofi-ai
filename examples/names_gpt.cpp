/**
 * @brief Makes up names with a small GPT
 *
 * Usage: names_gpt [number of steps] [seed]
 *
 * names_gpt_on_gpu does the same on the GPU.
 *
 * mlp sees the last 5 characters, but this model sees the whole name so far. Its loss is measured in
 * the same way, as the mean over all characters of the names, so the two can be compared.
 *
 * Larger models are only a little better. With 128 channels and 2 layers, the validation loss is 1.980
 * instead of 1.991, but writing a name takes 2.8 times as long.
 */
#include <algorithm>
#include <chrono>
#include <climits>
#include <format>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <examples/device.hpp>
#include <examples/gpt.hpp>
#include <examples/names.hpp>
#include <examples/predictor.hpp>
#include <lofi/optim.hpp>

constexpr size_t batch_size = 64;
constexpr size_t warmup_steps = 100;
constexpr float max_learning_rate = 3e-3;
constexpr float min_learning_rate = 1e-5;

/**
 * @brief One name per row. Shorter names are filled up with tokens that the loss leaves out.
 *
 * They don't change the predictions before them, because the GPT only looks back.
 */
struct Batch {
    Tensor<size_t, device> tokens;      //< (names, length of the longest name + 1), beginning with the start token
    Tensor<size_t, device> positions;   //< Where the real characters are, if the tokens are counted row by row
    Tensor<size_t, device> next_tokens; //< The right prediction for each of these positions
};

Batch make_batch(const std::span<const std::string> names) {
    const size_t length = std::ranges::max(names, {}, &std::string::size).size() + 1;
    Tensor<size_t> tokens({names.size(), length});
    std::vector<size_t> positions;
    std::vector<size_t> next_tokens;
    for (size_t row = 0; row < names.size(); ++row) {
        const std::string &name = names[row];
        for (size_t i = 0; i <= name.size(); ++i) {
            tokens.at(row, i) = i == 0 ? encode('.') : encode(name[i - 1]);
            positions.push_back(row * length + i);
            next_tokens.push_back(encode(i == name.size() ? '.' : name[i]));
        }
    }
    const size_t n = positions.size();
    return {tokens.to<device>(), Tensor<size_t>({n}, positions).to<device>(),
            Tensor<size_t>({n}, next_tokens).to<device>()};
}

Tensor<float, device> compute_loss(const Gpt<float, device, InProducts> &model, const Batch &batch) {
    const auto logits = model(batch.tokens).view({batch.tokens.size(), num_tokens});
    return cross_entropy(logits[batch.positions], batch.next_tokens);
}

/**
 * @brief The mean loss over all characters of the names
 */
float evaluate(const Gpt<float, device, InProducts> &model, const std::span<const std::string> names) {
    no_grad ng_;
    return compute_loss(model, make_batch(names)).item();
}

std::string write_name(Predictor<float, device, InProducts, InProducts> &predict, const size_t context_size,
                       std::mt19937 &gen) {
    std::string name;
    std::vector<size_t> tokens = {encode('.')};
    while (tokens.size() <= context_size) {
        const auto probabilities = predict(tokens);
        std::discrete_distribution<size_t> dist(probabilities.begin(), probabilities.end());
        tokens.push_back(dist(gen));
        if (tokens.back() == encode('.')) {
            break;
        }
        name += decode(tokens.back());
    }
    return name;
}

void run(const size_t num_steps, const unsigned seed) {
    std::mt19937 gen(seed);
    const auto names = split_names(gen);
    const size_t longest = std::ranges::max(read_names(), {}, &std::string::size).size();

    const Gpt<float, device, InProducts> model(
        {.vocab_size = num_tokens, .context_size = longest + 1, .channels = 96, .heads = 4, .layers = 1}, gen);
    const auto parameters = model.parameters();
    Adam<float, device> adam(parameters, {.beta2 = 0.99});

    size_t num_parameters = 0;
    for (const auto &parameter : parameters) {
        num_parameters += parameter.size();
    }
    std::cout << std::format("{} names for training, {} for validation, {} for the test, {} parameters",
                             names.training.size(), names.validation.size(), names.test.size(), num_parameters)
              << std::endl;

    const size_t steps_per_report = std::max<size_t>(1, num_steps / 10);
    std::uniform_int_distribution<size_t> random_name(0, names.training.size() - 1);
    std::vector<std::string> batch(batch_size);
    float loss_sum = 0;
    auto start = std::chrono::steady_clock::now();
    for (size_t step = 0; step < num_steps; ++step) {
        std::ranges::generate(batch, [&]() { return names.training[random_name(gen)]; });
        const auto loss = compute_loss(model, make_batch(batch));
        loss.zero_grad();
        loss.backward();
        adam.step(cosine_learning_rate(step, num_steps, warmup_steps, max_learning_rate, min_learning_rate));

        loss_sum += loss.item();
        if ((step + 1) % steps_per_report == 0) {
            const std::chrono::duration<double, std::milli> duration = std::chrono::steady_clock::now() - start;
            const auto n = static_cast<float>(steps_per_report);
            std::cout << std::format("step {}: training loss {:.4f}, validation loss {:.4f}, {:.1f} ms per step",
                                     step + 1, loss_sum / n, evaluate(model, names.validation), duration.count() / n)
                      << std::endl;
            loss_sum = 0;
            start = std::chrono::steady_clock::now();
        }
    }
    std::cout << std::format("test loss {:.4f}", evaluate(model, names.test)) << std::endl;

    // Writes text with weights in the type for matrix products, so that they aren't converted for each token
    std::mt19937 unused_gen;
    const Gpt<float, device, InProducts, InProducts> writer(model.config, unused_gen);
    writer.copy_parameters(model);
    Predictor<float, device, InProducts, InProducts> predict(writer);
    for (int i = 0; i < 20; ++i) {
        std::cout << write_name(predict, model.config.context_size, gen) << "\n";
    }
}

int main(int argc, char **argv) {
    run(argc > 1 ? std::stoul(argv[1]) : 6000, argc > 2 ? std::stoul(argv[2]) : INT_MAX);
    return 0;
}
