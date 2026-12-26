/**
 * @brief Compares the gradient of each operation with a numerical estimate
 *
 * These tests need no expected values. They only need the forward pass to be right.
 */
#include <functional>
#include <random>
#include <source_location>
#include <vector>

#include <lofi/engine.hpp>
#include <lofi/nn.hpp>
#include <lofi/test_helper.hpp>

// Central differences are too noisy in single precision
using value_type = double;
using Mat = Matrix<value_type>;

static std::mt19937 gen(42);

Mat uniform(const shape_type &shape, value_type low, value_type high) {
    Mat out(shape);
    std::uniform_real_distribution<value_type> dist(low, high);
    for (auto &x : out.data().data) {
        x = dist(gen);
    }
    return out;
}

// Positive and away from zero, so that the values also work for log() and as divisors
Mat input(const shape_type &shape) { return uniform(shape, 0.5, 2.0); }

/**
 * @brief Check the gradients of loss = sum(weights * func()) with respect to params
 *
 * The weights are random, so that an operation which ignores the gradient of its output fails.
 * The gradients of params don't start at zero, so that an operation which overwrites a gradient
 * instead of adding to it also fails.
 *
 * @param params The matrices to check. func must use them, and must not modify them.
 * @param func   Runs the operation to test and returns the result
 */
void check_gradient(std::vector<Mat> params, const std::function<Mat()> &func,
                    const std::source_location loc = std::source_location::current()) {
    const value_type initial_grad = 0.5;
    const value_type step = 1e-5;

    auto out = func();
    const auto weights = uniform(out.shape(), -1.0, 1.0);

    const auto loss = [&]() {
        no_grad ng_;
        const auto y = func();
        value_type sum = 0;
        for (const auto [y_i, w_i] : zip(y.data().data, weights.data().data)) {
            sum += y_i * w_i;
        }
        return sum;
    };

    out.zero_grad();
    for (auto &param : params) {
        param.grad() = initial_grad;
    }
    out.grad() = weights.data().clone();
    out.backward(false);

    for (auto &param : params) {
        MatrixStorage<value_type> expected(param.shape());
        for (auto [x, expected_i] : zip(param.data().data, expected.data)) {
            const value_type saved = x;
            x = saved + step;
            const value_type loss_hi = loss();
            x = saved - step;
            const value_type loss_lo = loss();
            x = saved;
            expected_i = initial_grad + (loss_hi - loss_lo) / (2 * step);
        }
        is_close_helper(param.grad(), expected, loc.file_name(), loc.line());
    }
}

void test_unary() {
    auto a = input({4, 3});

    check_gradient({a}, [&]() { return a.exp(); });
    check_gradient({a}, [&]() { return a.log(); });
    check_gradient({a}, [&]() { return a.tanh(); });
    check_gradient({a}, [&]() { return a.pow(3.0); });
    check_gradient({a}, [&]() { return a.pow(-1.0); });
}

void test_scalar() {
    auto a = input({4, 3});

    check_gradient({a}, [&]() { return a + 3.0; });
    check_gradient({a}, [&]() { return a * 3.0; });
}

void test_binary() {
    auto a = input({4, 3});
    auto b = input({4, 3});

    check_gradient({a, b}, [&]() { return a + b; });
    check_gradient({a, b}, [&]() { return a - b; });
    check_gradient({a, b}, [&]() { return a * b; });
    check_gradient({a, b}, [&]() { return a / b; });

    // The same matrix on both sides
    check_gradient({a}, [&]() { return a + a; });
    check_gradient({a}, [&]() { return a * a; });
}

void test_broadcast() {
    auto a = input({4, 3});
    auto row = input({1, 3});
    auto col = input({4, 1});
    auto one = input({1, 1});

    for (auto b : {row, col, one}) {
        check_gradient({a, b}, [&]() { return a + b; });
        check_gradient({a, b}, [&]() { return a - b; });
        check_gradient({a, b}, [&]() { return a * b; });
        check_gradient({a, b}, [&]() { return a / b; });

        check_gradient({a, b}, [&]() { return b + a; });
        check_gradient({a, b}, [&]() { return b - a; });
        check_gradient({a, b}, [&]() { return b * a; });
        check_gradient({a, b}, [&]() { return b / a; });
    }

    // Broadcast more than once
    check_gradient({a, row}, [&]() { return (a + row) * row; });

    // Multiplies by a 1x1 matrix
    check_gradient({a}, [&]() { return -a; });
}

void test_matmul() {
    auto a = input({4, 3});
    auto b = input({3, 5});
    auto c = input({3, 3});

    check_gradient({a, b}, [&]() { return matmul(a, b); });
    check_gradient({c}, [&]() { return matmul(c, c); });
}

void test_reduce() {
    auto a = input({4, 3});

    check_gradient({a}, [&]() { return a.sum(0); });
    check_gradient({a}, [&]() { return a.sum(1); });
    check_gradient({a}, [&]() { return a.mean(0); });
    check_gradient({a}, [&]() { return a.mean(1); });
    check_gradient({a}, [&]() { return a.max(0); });
    check_gradient({a}, [&]() { return a.max(1); });
}

void test_select() {
    auto a = input({4, 3});

    // Rows out of order, one of them twice, and one not at all
    Matrix<size_t> rows({3, 1});
    rows.data()[{0, 0}] = 3;
    rows.data()[{1, 0}] = 1;
    rows.data()[{2, 0}] = 3;
    check_gradient({a}, [&]() { return a[rows]; });

    // One value from each row
    auto selector = Matrix<size_t>(range(4), std::vector<size_t>({2, 0, 1, 2}));
    check_gradient({a}, [&]() { return a[selector]; });

    // Contexts of two tokens
    Matrix<size_t> tokens({3, 2});
    const std::vector<size_t> token_ids = {3, 1, 0, 3, 2, 3};
    std::copy(begin(token_ids), end(token_ids), begin(tokens.data().data));
    check_gradient({a}, [&]() { return select_embeddings(a, tokens); });
}

void test_batchnorm() {
    // The error of using n - 1 in place of n is largest for a small batch
    auto x = input({4, 3});
    BatchNorm1D<value_type> bn(3);
    bn.gamma = input({1, 3});
    bn.beta = input({1, 3});

    check_gradient({x, bn.gamma, bn.beta}, [&]() { return bn.forward(x); });
}

void test_cross_entropy() {
    auto logits = input({4, 3});
    Matrix<size_t> labels({4, 1});
    for (size_t r = 0; r < labels.shape()[0]; r++) {
        labels.data()[{r, 0}] = r % logits.shape()[1];
    }
    CrossEntropyLoss<value_type> loss;

    check_gradient({logits}, [&]() { return loss.forward(logits, labels); });
    check_gradient({logits}, [&]() { return loss.forward(logits, labels) * 0.5 + logits.mean(0).mean(1); });
}

int main(int argc, char **argv) {
    test_unary();
    test_scalar();
    test_binary();
    test_broadcast();
    test_matmul();
    test_reduce();
    test_select();
    test_batchnorm();
    test_cross_entropy();

    return report_results(argv[0]);
}
