/**
 * @brief Makes up names with a single layer, which predicts each character only from the one before it
 *
 * This is part 1 of makemore: https://www.youtube.com/watch?v=PaCmpygFfXo
 */
#include <climits>
#include <concepts>
#include <format>
#include <iostream>
#include <random>
#include <tuple>

#include <examples/names.hpp>
#include <lofi/nn.hpp>

template <std::floating_point T>
struct OneLayer : Module {
    static constexpr size_t context_size = 1;

    Tensor<T> W;

    explicit OneLayer(std::mt19937 &gen) : W(Tensor<T>::randn({num_tokens, num_tokens}, gen)) {}

    auto members(this auto &self) { return std::tuple{named("W", self.W)}; }

    Tensor<T> operator()(const Tensor<size_t> &contexts) const {
        return matmul(one_hot<T>(contexts.view({contexts.size()}), num_tokens), W);
    }
};

int main() {
    std::mt19937 gen(INT_MAX);
    OneLayer<float> model(gen);
    auto &W = model.W;
    W.label() = "W";

    const auto data = make_dataset(read_names(), model.context_size);
    const size_t n = data.size();
    std::cout << std::format("{} examples", n) << std::endl;

    auto x = one_hot<float>(data.contexts.view({n}), num_tokens);
    x.label() = "x";

    const float learning_rate = 10;
    const size_t num_steps = 300;
    for (size_t step = 1; step <= num_steps; ++step) {
        // How likely each token is to come next: softmax, step by step
        auto logits = matmul(x, W);
        auto counts = logits.exp();
        auto probabilities = counts / counts.sum(1, KeepDim::True);

        // The mean of -log(probability) of the tokens that really came next
        auto loss = -probabilities.log().gather(1, data.next_tokens.view({n, 1})).mean();

        if (step == 1) {
            logits.label() = "logits";
            counts.label() = "counts";
            probabilities.label() = "probabilities";
            loss.label() = "loss";
            draw_graph(loss, "one_layer");
        }

        loss.zero_grad();
        loss.backward();
        {
            no_grad ng_;
            W -= learning_rate * W.grad();
        }

        if (step == 1 || step % 50 == 0) {
            std::cout << std::format("step {}: loss {:.4f}", step, loss.item()) << std::endl;
        }
    }

    write_names(model, 5, gen);
    return 0;
}
