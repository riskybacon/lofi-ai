/**
 * @brief Makes up names with a model that has one hidden layer, with batch norm
 *
 * This is part 3 of makemore: https://www.youtube.com/watch?v=P6sfmUTpUmc
 */
#include <climits>
#include <cmath>
#include <concepts>
#include <random>
#include <tuple>

#include <examples/names.hpp>
#include <lofi/nn.hpp>

template <std::floating_point T>
struct MlpWithBatchNorm : Module {
    static constexpr size_t context_size = 5;
    static constexpr size_t embedding_dim = 10;
    static constexpr size_t hidden = 200;
    static constexpr size_t inputs = context_size * embedding_dim;

    Embedding<T> embeddings;
    Sequential<Linear<T>, BatchNorm<T>, Tanh, Linear<T>> layers;

    // The first layer needs no bias, because batch norm has one
    explicit MlpWithBatchNorm(std::mt19937 &gen)
        : embeddings(num_tokens, embedding_dim, gen),
          layers{Linear<T>(inputs, hidden, gen, T(5) / 3 / std::sqrt(static_cast<T>(inputs)), Bias::False),
                 BatchNorm<T>(hidden), Tanh{},
                 Linear<T>(hidden, num_tokens, gen, T(5) / 3 / std::sqrt(static_cast<T>(hidden)))} {}

    auto members(this auto &self) {
        return std::tuple{named("embeddings", self.embeddings), named("layers", self.layers)};
    }

    Tensor<T> operator()(const Tensor<size_t> &contexts) {
        return layers(embeddings(contexts).view({contexts.extents(0), inputs}));
    }
};

int main() {
    std::mt19937 gen(INT_MAX);
    MlpWithBatchNorm<float> model(gen);
    train(model, "mlp_bn", gen);
    write_names(model, 20, gen);
    return 0;
}
