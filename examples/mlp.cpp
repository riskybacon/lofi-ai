/**
 * @brief Makes up names with a model that has one hidden layer
 *
 * This is part 2 of makemore: https://www.youtube.com/watch?v=TCH_1BHY58I
 */
#include <climits>
#include <cmath>
#include <concepts>
#include <random>
#include <tuple>

#include <examples/names.hpp>

template <std::floating_point T>
struct Mlp : Module {
    static constexpr size_t context_size = 5;
    static constexpr size_t embedding_dim = 10;
    static constexpr size_t hidden = 200;
    static constexpr size_t inputs = context_size * embedding_dim;

    Tensor<T> embeddings;
    Tensor<T> w1;
    Tensor<T> b1;
    Tensor<T> w2;
    Tensor<T> b2;

    // The scale keeps the inputs of tanh() in the range where its gradient isn't close to 0. See
    // https://arxiv.org/abs/1502.01852
    explicit Mlp(std::mt19937 &gen)
        : embeddings(Tensor<T>::randn({num_tokens, embedding_dim}, gen)),
          w1(Tensor<T>::randn({inputs, hidden}, gen, T(5) / 3 / std::sqrt(static_cast<T>(inputs)))),
          b1(Tensor<T>::randn({hidden}, gen, 0.01)),
          w2(Tensor<T>::randn({hidden, num_tokens}, gen, T(5) / 3 / std::sqrt(static_cast<T>(hidden)))),
          b2(Tensor<T>::zeros({num_tokens})) {}

    Tensor<T> operator()(const Tensor<size_t> &contexts) const {
        const auto x = embeddings[contexts].view({contexts.extents(0), inputs});
        const auto h = matmul_add(x, w1, b1).tanh();
        return matmul_add(h, w2, b2);
    }

    auto members(this auto &self) {
        return std::tuple{named("embeddings", self.embeddings), named("w1", self.w1), named("b1", self.b1),
                          named("w2", self.w2), named("b2", self.b2)};
    }
};

int main() {
    std::mt19937 gen(INT_MAX);
    Mlp<float> model(gen);
    train(model, "mlp", gen);
    write_names(model, 20, gen);
    return 0;
}
