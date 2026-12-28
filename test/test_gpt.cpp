#include <algorithm>
#include <random>
#include <vector>

#include <examples/gpt.hpp>
#include <lofi/optim.hpp>
#include <lofi/test_helper.hpp>

const GptConfig tiny{.vocab_size = 5, .context_size = 4, .channels = 6, .heads = 2, .layers = 2};

Tensor<size_t> random_tokens(const extent_type &extents, std::mt19937 &gen) {
    const Tensor<size_t> out(extents);
    std::uniform_int_distribution<size_t> dist(0, tiny.vocab_size - 1);
    std::ranges::generate(out, [&]() { return dist(gen); });
    return out;
}

void test_gelu() {
    // From PyTorch
    is_close(
        gelu(Tensor<double>({5}, {-3, -1, 0, 0.5, 2})),
        Tensor<double>({5}, {-0.00404969409489031, -0.15865525393145702, 0, 0.34573123063700656, 1.9544997361036416}));
}

/**
 * @brief Compare the gradient of each parameter with a numerical one
 */
void test_gradients() {
    std::mt19937 gen(1);
    const Gpt<double> model(tiny, gen);
    const auto tokens = random_tokens({2, 3}, gen); // Fewer than context_size
    const auto next_tokens = random_tokens({2, 3}, gen);

    const auto loss = model.loss(tokens, next_tokens);
    loss.zero_grad();
    loss.backward();

    no_grad ng_;
    const double step = 1e-5;
    for (auto &parameter : model.parameters()) {
        Tensor<double> expected(parameter.extents());
        for (auto [x, expected_i] : zip(parameter, expected)) {
            const double saved = x;
            x = saved + step;
            const double loss_hi = model.loss(tokens, next_tokens).item();
            x = saved - step;
            const double loss_lo = model.loss(tokens, next_tokens).item();
            x = saved;
            expected_i = (loss_hi - loss_lo) / (2 * step);
        }
        is_close(parameter.grad(), expected);
    }
}

/**
 * @brief A prediction must only depend on the tokens before it, or the model could cheat in training
 */
void test_causal() {
    std::mt19937 gen(2);
    const Gpt<float> model(tiny, gen);
    auto tokens = random_tokens({1, 4}, gen);
    const auto before = model(tokens);

    tokens.at(0, 2) = (tokens.at(0, 2) + 1) % tiny.vocab_size;
    const auto after = model(tokens);
    is_equal(after.slice({{0, 1}, {0, 2}}), before.slice({{0, 1}, {0, 2}}));
    is_equal(after.at(0, 2, 0) != before.at(0, 2, 0), true);
    is_equal(after.at(0, 3, 0) != before.at(0, 3, 0), true);
}

/**
 * @brief The model and Adam together can learn a few sentences by heart
 */
void test_training() {
    std::mt19937 gen(3);
    const Gpt<float> model(tiny, gen);
    const Tensor<size_t> tokens({2, 4}, {0, 1, 2, 3, 4, 3, 2, 1});
    const Tensor<size_t> next_tokens({2, 4}, {1, 2, 3, 4, 3, 2, 1, 0});
    Adam<float> adam(model.parameters());

    is_equal(std::abs(model.loss(tokens, next_tokens).item() - std::log(5.f)) < 0.05f, true);
    for (int i = 0; i < 300; ++i) {
        const auto loss = model.loss(tokens, next_tokens);
        loss.zero_grad();
        loss.backward();
        adam.step(0.01);
    }
    is_equal(model.loss(tokens, next_tokens).item() < 0.01f, true);
    is_equal(model(tokens).argmax(2), next_tokens);
}

int main(int, char **argv) {
    test_gelu();
    test_gradients();
    test_causal();
    test_training();

    return report_results(argv[0]);
}
