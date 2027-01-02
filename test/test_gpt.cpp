#include <algorithm>
#include <concepts>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if __has_include(<stdfloat>)
#include <stdfloat>
#endif

#include <unistd.h>

#include <examples/gpt.hpp>
#include <examples/gpt_folder.hpp>
#include <examples/training_state.hpp>
#include <lofi/optim.hpp>
#include <lofi/safetensors.hpp>
#include <lofi/test_helper.hpp>

const GptConfig tiny{.vocab_size = 5, .context_size = 4, .channels = 6, .heads = 2, .layers = 2};

Tensor<size_t> random_tokens(const extent_type &extents, std::mt19937 &gen) {
    const Tensor<size_t> out(extents);
    std::uniform_int_distribution<size_t> dist(0, tiny.vocab_size - 1);
    std::ranges::generate(out, [&]() { return dist(gen); });
    return out;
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
 *
 * @tparam InProducts The element type of matrix products
 */
template <std::floating_point InProducts>
void test_training() {
    std::mt19937 gen(3);
    const Gpt<float, Device::CPU, InProducts> model(tiny, gen);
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

/**
 * @brief Weights in the type of the matrix products give the same predictions as weights that are converted
 */
#ifdef __STDCPP_BFLOAT16_T__
void test_weights_in_bf16() {
    using std::bfloat16_t;
    std::mt19937 gen(4);
    const Gpt<float, Device::CPU, bfloat16_t> model(tiny, gen);
    const Gpt<float, Device::CPU, bfloat16_t, bfloat16_t> writer(tiny, gen);
    const auto tokens = random_tokens({2, 4}, gen);
    is_equal((writer(tokens) - model(tokens)).pow(2).sum().item() > 0, true);
    writer.copy_parameters(model);
    is_equal(writer(tokens), model(tokens));
}
#endif

/**
 * @brief A folder that is deleted at the end
 */
struct TemporaryFolder {
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("lofi_gpt_" + std::to_string(getpid()));

    TemporaryFolder() { std::filesystem::create_directory(path); }
    ~TemporaryFolder() { std::filesystem::remove_all(path); }
};

/**
 * @brief A training that was stopped and continued ends with exactly the same weights as one that wasn't
 */
void test_continue() {
    GptConfig config = tiny;
    config.dropout = 0.1; // Uses the same random number generator as the batches
    const TemporaryFolder temporary;
    const GptFolder folder(temporary.path);
    const auto take_steps = [](const Gpt<float> &model, GptAdam<float> &adam, const int steps, std::mt19937 &gen) {
        for (int i = 0; i < steps; ++i) {
            const auto tokens = random_tokens({2, 4}, gen);
            const auto next_tokens = random_tokens({2, 4}, gen);
            const auto loss = model.loss(tokens, next_tokens);
            loss.zero_grad();
            loss.backward();
            adam.step(0.01);
        }
    };
    std::mt19937 gen(5);
    const Gpt<float> model(config, gen);
    GptAdam<float> adam(model.parameters(), {.weight_decay = 0.1});
    take_steps(model, adam, 10, gen);
    save(TrainingState(model, adam, 10, gen), folder.training());
    take_steps(model, adam, 10, gen);

    std::mt19937 other_gen(6);
    const Gpt<float> continued(config, other_gen);
    GptAdam<float> continued_adam(continued.parameters(), {.weight_decay = 0.1});
    const TrainingState state(continued, continued_adam, 0, other_gen);
    load(state, folder.training());
    is_equal(state.num_steps.item(), 10ul);
    other_gen = state.generator();
    take_steps(continued, continued_adam, 10, other_gen);

    is_equal(other_gen == gen, true);
    const auto expected = model.parameters();
    const auto actual = continued.parameters();
    for (size_t i = 0; i < expected.size(); ++i) {
        is_equal(actual[i].copy(), expected[i]);
    }
}

/**
 * @brief With dropout, each call in training has another loss. Predictions don't change, and need no random numbers.
 */
void test_dropout() {
    GptConfig config = tiny;
    config.dropout = 0.5;
    std::mt19937 gen(5);
    Gpt<float> model(config, gen);
    const auto tokens = random_tokens({2, 4}, gen);
    const auto loss = [&]() { return model.loss(tokens, tokens).item(); };
    is_equal(loss() == loss(), false);

    model.eval();
    const auto before = gen;
    is_equal(loss() == loss(), true);
    is_equal(gen == before, true);
}

/**
 * @brief The weight decay changes matrices, but not biases and layer norms
 */
void test_weight_decay() {
    std::mt19937 gen(5);
    const Gpt<float> model(tiny, gen);
    std::vector<Tensor<float>> before;
    for (const auto &parameter : model.parameters()) {
        before.push_back(parameter.copy());
    }
    GptAdam<float> adam(model.parameters(), {.weight_decay = 0.1});
    adam.step(0.5); // All gradients are still 0
    size_t i = 0;
    for (const auto &parameter : model.parameters()) {
        is_close(parameter, before[i] * (parameter.rank() > 1 ? 0.95f : 1.f));
        ++i;
    }
}

/**
 * @brief config.json has the sizes of a model and its vocabulary, also with bytes that aren't characters
 */
void test_config() {
    const TemporaryFolder temporary;
    const GptFolder folder(temporary.path);
    std::string all_bytes;
    for (int i = 0; i < 256; ++i) {
        all_bytes += static_cast<char>(i);
    }
    for (const std::string &text : {std::string("To be,\nor \"not\" \\ to be"), all_bytes}) {
        const Vocabulary vocabulary(text);
        const GptConfig config{.vocab_size = vocabulary.size(),
                               .context_size = 7,
                               .channels = 8,
                               .heads = 2,
                               .layers = 3,
                               .dropout = 0.15};
        folder.write_config(config, vocabulary);
        const auto [saved_config, saved_vocabulary] = folder.read_config();
        is_equal(saved_config == config, true);
        is_equal(saved_vocabulary.characters() == vocabulary.characters(), true);
        is_equal(saved_vocabulary.encode(text) == vocabulary.encode(text), true);
    }

    std::ofstream(folder.config()) << R"({"vocab_size": 3, "context_size": 1, "channels": 1, "heads": 1, "layers": 1,)"
                                   << R"( "vocabulary": "ab"})";
    throws_exception(std::runtime_error, folder.read_config());
    throws_exception(std::runtime_error, GptFolder("/does/not/exist").read_config());
}

int main(int, char **argv) {
    test_gradients();
    test_causal();
    test_training<float>();
#ifdef __STDCPP_BFLOAT16_T__
    test_training<std::bfloat16_t>();
    test_weights_in_bf16();
#endif
    test_continue();
    test_dropout();
    test_weight_decay();
    test_config();

    return report_results(argv[0]);
}
