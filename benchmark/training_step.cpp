/**
 * @brief Measures a training step of the models in examples/, and its parts
 *
 * Usage: training_step [number of steps]
 *
 * The times are medians. Set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to use fewer cores.
 */
#include <algorithm>
#include <chrono>
#include <format>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <lofi/nn.hpp>
#include <lofi/tensor.hpp>

// The same sizes as in examples/
constexpr size_t batch_size = 64;
constexpr size_t context_size = 5;
constexpr size_t embedding_dim = 10;
constexpr size_t hidden = 200;
constexpr size_t num_tokens = 27;
constexpr float learning_rate = 0.01;

using Indexes = Tensor<size_t>;
using Floats = Tensor<float>;

static std::mt19937 gen(42);

Floats randn(const extent_type &extents, const float scale = 1) { return Floats::randn(extents, gen, scale); }

Indexes random_tokens(const extent_type &extents) { return Indexes::randint(0, num_tokens, extents, gen); }

double median(std::vector<double> values) {
    std::ranges::nth_element(values, values.begin() + values.size() / 2);
    return values[values.size() / 2];
}

/**
 * @brief Print the time that a function needs, in microseconds
 */
template <typename Func>
void measure(const std::string &name, const size_t num_calls, Func func) {
    const size_t num_rounds = 21;
    const size_t calls_per_round = std::max<size_t>(1, num_calls / num_rounds);

    std::vector<double> times;
    for (size_t round = 0; round < num_rounds; ++round) {
        const auto start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < calls_per_round; ++i) {
            func();
        }
        const std::chrono::duration<double, std::micro> duration = std::chrono::steady_clock::now() - start;
        times.push_back(duration.count() / static_cast<double>(calls_per_round));
    }
    std::cout << std::format("{:<28}{:>10.1f}", name, median(times)) << std::endl;
}

/**
 * @brief A training step like in examples/mlp.cpp, or in examples/mlp_bn.cpp with batch norm
 */
void measure_step(const bool batch_norm, const size_t num_steps) {
    const auto embeddings = randn({num_tokens, embedding_dim});
    const auto w1 = randn({context_size * embedding_dim, hidden}, 0.2);
    const auto b1 = randn({hidden});
    const auto w2 = randn({hidden, num_tokens}, 0.1);
    const auto b2 = randn({num_tokens});
    BatchNorm<float> norm(hidden);

    std::vector<Floats> parameters = {embeddings, w1, w2, b2};
    if (batch_norm) {
        parameters.insert(parameters.end(), {norm.weight, norm.bias});
    } else {
        parameters.push_back(b1);
    }

    const auto x = random_tokens({batch_size, context_size});
    const auto y = random_tokens({batch_size});
    measure(batch_norm ? "training step, batch norm" : "training step", num_steps, [&]() {
        const auto embedded = embeddings[x].view({batch_size, context_size * embedding_dim});
        const auto h = batch_norm ? norm(matmul(embedded, w1)) : matmul_add(embedded, w1, b1);
        const auto loss = cross_entropy(matmul_add(h.tanh(), w2, b2), y);
        loss.zero_grad();
        loss.backward();

        no_grad ng_;
        for (auto &p : parameters) {
            p -= learning_rate * p.grad();
        }
    });
}

/**
 * @brief The operations of a training step, each with its backward pass
 */
void measure_parts(const size_t num_calls) {
    const auto embeddings = randn({num_tokens, embedding_dim});
    const auto x = randn({batch_size, context_size * embedding_dim});
    auto w = randn({context_size * embedding_dim, hidden});
    const auto h = randn({batch_size, hidden});
    const auto bias = randn({hidden});
    const auto logits = randn({batch_size, num_tokens});
    const auto tokens = random_tokens({batch_size, context_size});
    const auto labels = random_tokens({batch_size});
    BatchNorm<float> norm(hidden);

    const auto backward = [](const Floats &y) { y.backward(Floats::ones(y.extents())); };

    measure("embeddings", num_calls, [&]() { backward(embeddings[tokens]); });
    measure("matmul", num_calls, [&]() { backward(matmul(x, w)); });
    measure("matmul with bias", num_calls, [&]() { backward(matmul_add(x, w, bias)); });
    measure("batch norm", num_calls, [&]() { backward(norm(h)); });
    measure("tanh", num_calls, [&]() { backward(h.tanh()); });
    measure("cross entropy", num_calls, [&]() { backward(cross_entropy(logits, labels)); });
    measure("weight update", num_calls, [&]() {
        no_grad ng_;
        w -= learning_rate * w.grad();
    });
}

int main(int argc, char **argv) {
    const size_t num_steps = argc > 1 ? std::stoul(argv[1]) : 20000;

    std::cout << "threads: " << omp_get_max_threads() << " for OpenMP, " << openblas_get_num_threads()
              << " for BLAS. Times in microseconds.\n";
    if (blas_has_own_threads()) {
        std::cout << "This OpenBLAS doesn't use the threads of OpenMP, which makes everything slower. See README.md.\n";
    }
    std::cout << std::endl;
    measure_step(false, num_steps);
    measure_step(true, num_steps);
    std::cout << std::endl;
    measure_parts(num_steps / 4);
    return 0;
}
