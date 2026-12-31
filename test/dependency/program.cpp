/**
 * @brief Trains one layer for a step, in a project that uses this library
 */
#include <random>

#include <lofi/nn.hpp>
#include <lofi/optim.hpp>
#include <lofi/tensor.hpp>

int main() {
    std::mt19937 gen(42);
    const Linear<float> layer(4, 3, gen);
    Adam<float> adam(layer.parameters());
    const auto x = Tensor<float>::randn({8, 4}, gen);
    const auto loss = [&] { return (layer(x) - 1.f).pow(2).mean(); }; // It should learn to return 1
    const auto before = loss();
    before.backward();
    adam.step(0.1f);
    return loss().item() < before.item() ? 0 : 1;
}
