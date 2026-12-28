/**
 * @brief Compares the speed of Tensor and Matrix, for a training step of the models in examples/ and for its parts
 *
 * Usage: training_step [number of steps]
 *
 * Both do the same work with the same numbers, in turns, so that other programs slow down both. The
 * times are medians. Set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to use fewer cores.
 */
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <lofi/engine.hpp>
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

Floats randn(const extent_type &extents, const float scale = 1) {
    Floats out(extents);
    std::normal_distribution<float> dist(0, scale);
    for (auto &x : out) {
        x = dist(gen);
    }
    return out;
}

Indexes random_tokens(const extent_type &extents) {
    Indexes out(extents);
    std::uniform_int_distribution<size_t> dist(0, num_tokens - 1);
    for (auto &x : out) {
        x = dist(gen);
    }
    return out;
}

/**
 * @brief A Matrix with the same elements. A tensor with one dimension becomes a column.
 */
template <typename T>
Matrix<T> to_matrix(const Tensor<T> &x) {
    const size_t cols = x.rank() == 2 ? x.extents(1) : 1;
    Matrix<T> out({x.extents(0), cols});
    for (size_t i = 0; const T &value : x) {
        out.data()[{i / cols, i % cols}] = value;
        ++i;
    }
    return out;
}

double median(std::vector<double> values) {
    std::ranges::nth_element(values, values.begin() + values.size() / 2);
    return values[values.size() / 2];
}

/**
 * @brief Print the time that both functions need, in microseconds
 */
template <typename TensorFunc, typename MatrixFunc>
void compare(const std::string &name, const size_t num_calls, TensorFunc tensor_func, MatrixFunc matrix_func) {
    const size_t num_rounds = 21;
    const size_t calls_per_round = std::max<size_t>(1, num_calls / num_rounds);

    const auto measure = [calls_per_round](auto &func) {
        const auto start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < calls_per_round; ++i) {
            func();
        }
        const std::chrono::duration<double, std::micro> duration = std::chrono::steady_clock::now() - start;
        return duration.count() / static_cast<double>(calls_per_round);
    };

    std::vector<double> tensor_times;
    std::vector<double> matrix_times;
    for (size_t round = 0; round < num_rounds; ++round) {
        tensor_times.push_back(measure(tensor_func));
        matrix_times.push_back(measure(matrix_func));
    }

    const double tensor_time = median(tensor_times);
    const double matrix_time = median(matrix_times);
    std::cout << std::left << std::setw(28) << name << std::right << std::fixed << std::setprecision(1) << std::setw(10)
              << tensor_time << std::setw(10) << matrix_time << std::setprecision(2) << std::setw(10)
              << matrix_time / tensor_time << "x" << std::endl;
}

/**
 * @brief A training step like in examples/mlp.cpp, or in examples/mlp_bn.cpp with batch norm
 */
void compare_steps(const bool batch_norm, const size_t num_steps) {
    const float eps = 1e-5;
    auto embeddings = randn({num_tokens, embedding_dim});
    auto w1 = randn({context_size * embedding_dim, hidden}, 0.2);
    auto b1 = randn({1, hidden});
    auto w2 = randn({hidden, num_tokens}, 0.1);
    auto b2 = randn({1, num_tokens});
    auto gamma = Floats::ones({1, hidden});
    auto beta = Floats::zeros({1, hidden});

    auto m_embeddings = to_matrix(embeddings);
    auto m_w1 = to_matrix(w1);
    auto m_b1 = to_matrix(b1);
    auto m_w2 = to_matrix(w2);
    auto m_b2 = to_matrix(b2);
    BatchNorm1D<float> m_batch_norm(hidden);
    CrossEntropyLoss<float> m_cross_entropy;

    std::vector<Floats> parameters = {embeddings, w1, w2, b2};
    std::vector<Matrix<float>> m_parameters = {m_embeddings, m_w1, m_w2, m_b2};
    if (batch_norm) {
        parameters.insert(parameters.end(), {gamma, beta});
        m_parameters.insert(m_parameters.end(), {m_batch_norm.gamma, m_batch_norm.beta});
    } else {
        parameters.push_back(b1);
        m_parameters.push_back(m_b1);
    }

    const auto x = random_tokens({batch_size, context_size});
    const auto y = random_tokens({batch_size});
    auto m_x = to_matrix(x);
    auto m_y = to_matrix(y);

    float tensor_loss = 0;
    const auto tensor_step = [&]() {
        auto h = matmul(embeddings[x].view({batch_size, context_size * embedding_dim}), w1);
        h = batch_norm ? gamma * h.standardize(0, eps).values + beta : h + b1;
        const auto loss = cross_entropy(matmul(h.tanh(), w2) + b2, y);
        tensor_loss = loss.item();
        loss.zero_grad();
        loss.backward();

        no_grad ng_;
        for (auto &p : parameters) {
            p -= learning_rate * p.grad();
        }
    };

    float matrix_loss = 0;
    const auto matrix_step = [&]() {
        auto embedded = select_embeddings(m_embeddings, m_x);
        auto h = matmul(embedded, m_w1);
        h = batch_norm ? m_batch_norm.forward(h) : h + m_b1;
        auto activated = h.tanh();
        auto logits = matmul(activated, m_w2) + m_b2;
        auto loss = m_cross_entropy.forward(logits, m_y);
        matrix_loss = loss.data()[{0, 0}];
        loss.zero_grad();
        loss.backward();

        for (auto &p : m_parameters) {
            p.data() += -learning_rate * p.grad();
        }
    };

    const std::string name = batch_norm ? "training step, batch norm" : "training step";
    compare(name, num_steps, tensor_step, matrix_step);
    if (std::abs(tensor_loss - matrix_loss) > 1e-3) {
        std::cout << "  the losses are different: " << tensor_loss << " and " << matrix_loss << std::endl;
    }
}

/**
 * @brief The operations of a training step, each with its backward pass
 */
void compare_parts(const size_t num_calls) {
    auto embeddings = randn({num_tokens, embedding_dim});
    auto x = randn({batch_size, context_size * embedding_dim});
    auto w = randn({context_size * embedding_dim, hidden});
    auto h = randn({batch_size, hidden});
    auto bias = randn({1, hidden});
    auto logits = randn({batch_size, num_tokens});
    const auto tokens = random_tokens({batch_size, context_size});
    const auto labels = random_tokens({batch_size});

    auto m_embeddings = to_matrix(embeddings);
    auto m_x = to_matrix(x);
    auto m_w = to_matrix(w);
    auto m_h = to_matrix(h);
    auto m_bias = to_matrix(bias);
    auto m_logits = to_matrix(logits);
    auto m_tokens = to_matrix(tokens);
    auto m_labels = to_matrix(labels);
    BatchNorm1D<float> m_batch_norm(hidden);
    CrossEntropyLoss<float> m_cross_entropy;

    const auto backward = [](const Floats &y) { y.backward(Floats::ones(y.extents())); };

    compare(
        "embeddings", num_calls, [&]() { backward(embeddings[tokens]); },
        [&]() { select_embeddings(m_embeddings, m_tokens).backward(); });
    compare("matmul", num_calls, [&]() { backward(matmul(x, w)); }, [&]() { matmul(m_x, m_w).backward(); });
    compare("+ bias", num_calls, [&]() { backward(h + bias); }, [&]() { (m_h + m_bias).backward(); });
    compare(
        "batch norm", num_calls, [&]() { backward(h.standardize(0, 1e-5).values); },
        [&]() { m_batch_norm.forward(m_h).backward(); });
    compare("tanh", num_calls, [&]() { backward(h.tanh()); }, [&]() { m_h.tanh().backward(); });
    compare(
        "cross entropy", num_calls, [&]() { backward(cross_entropy(logits, labels)); },
        [&]() { m_cross_entropy.forward(m_logits, m_labels).backward(); });
    compare(
        "weight update", num_calls,
        [&]() {
            no_grad ng_;
            w -= learning_rate * w.grad();
        },
        [&]() { m_w.data() += -learning_rate * m_w.grad(); });
}

int main(int argc, char **argv) {
    const size_t num_steps = argc > 1 ? std::stoul(argv[1]) : 20000;

    std::cout << "threads: " << omp_get_max_threads() << " for OpenMP, " << openblas_get_num_threads()
              << " for BLAS. Times in microseconds.\n";
    if (blas_has_own_threads()) {
        std::cout << "This OpenBLAS doesn't use the threads of OpenMP, which makes everything slower. See README.md.\n";
    }
    std::cout << "\n"
              << std::left << std::setw(28) << "" << std::right << std::setw(10) << "Tensor" << std::setw(10)
              << "Matrix" << std::setw(11) << "faster" << std::endl;
    compare_steps(false, num_steps);
    compare_steps(true, num_steps);
    std::cout << std::endl;
    compare_parts(num_steps / 4);
    return 0;
}
