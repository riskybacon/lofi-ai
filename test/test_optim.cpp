#include <cmath>
#include <vector>

#include <lofi/optim.hpp>
#include <lofi/test_helper.hpp>

/**
 * @brief Compare a few steps with the formulas of the paper, for one element at a time
 */
template <typename T>
void test_adam() {
    const std::vector<T> start = {1, -2, 3, 0.5};
    const T learning_rate = 0.1;
    const AdamOptions<T> options{.beta1 = 0.8, .beta2 = 0.9, .eps = 1e-6};

    const Tensor<T> x({2, 2}, start);
    const Tensor<T> scale({2, 2}, {1, 10, -0.1, 0}); // The last element never has a gradient
    Adam<T> adam(std::vector{x}, options);

    std::vector<T> expected = start;
    std::vector<T> mean(4);
    std::vector<T> square(4);
    for (int step = 1; step <= 5; ++step) {
        const auto loss = (scale * x * x).sum();
        loss.zero_grad();
        loss.backward();
        adam.step(learning_rate);

        for (size_t i = 0; i < 4; ++i) {
            const T grad = 2 * scale.at(i / 2, i % 2) * expected[i];
            mean[i] = options.beta1 * mean[i] + (1 - options.beta1) * grad;
            square[i] = options.beta2 * square[i] + (1 - options.beta2) * grad * grad;
            const T mean_hat = mean[i] / (1 - std::pow(options.beta1, T(step)));
            const T square_hat = square[i] / (1 - std::pow(options.beta2, T(step)));
            expected[i] -= learning_rate * mean_hat / (std::sqrt(square_hat) + options.eps);
        }
        is_close(x, Tensor<T>({2, 2}, expected));
    }
    is_equal(x.at(1, 1), start[3]);
}

void test_cosine_learning_rate() {
    const auto rate = [](const size_t step) { return cosine_learning_rate<double>(step, 110, 10, 3, 1); };
    is_close(static_cast<float>(rate(0)), 0.3f);
    is_close(static_cast<float>(rate(9)), 3.f);
    is_close(static_cast<float>(rate(10)), 3.f);
    is_close(static_cast<float>(rate(60)), 2.f);
    is_close(static_cast<float>(rate(110)), 1.f);
}

int main(int, char **argv) {
    test_cosine_learning_rate();
    test_adam<float>();
    test_adam<double>();

    return report_results(argv[0]);
}
