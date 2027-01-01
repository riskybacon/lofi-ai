#include <cmath>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include <unistd.h>

#include <lofi/optim.hpp>
#include <lofi/safetensors.hpp>
#include <lofi/test_helper.hpp>

/**
 * @brief Compare a few steps with the formulas of the paper, for one element at a time
 */
template <typename T>
void test_adam(const T weight_decay) {
    const std::vector<T> start = {1, -2, 3, 0.5};
    const T learning_rate = 0.1;
    const AdamOptions<T> options{.beta1 = 0.8, .beta2 = 0.9, .eps = 1e-6, .weight_decay = weight_decay};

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
            expected[i] -= learning_rate * weight_decay * expected[i];
            expected[i] -= learning_rate * mean_hat / (std::sqrt(square_hat) + options.eps);
        }
        is_close(x, Tensor<T>({2, 2}, expected));
    }
    // Without a gradient, only the weight decay changes it
    is_close(x.at(1, 1), start[3] * std::pow(1 - learning_rate * weight_decay, T(5)));
}

/**
 * @brief Adam continues exactly like before if it gets its averages and its number of steps back
 */
void test_save_adam() {
    const auto path = std::filesystem::temp_directory_path() / ("lofi_adam_" + std::to_string(getpid()));
    const auto take_steps = [](Adam<float> &adam, const Tensor<float> &x, const int steps) {
        for (int i = 0; i < steps; ++i) {
            const auto loss = (x * x * x).sum();
            loss.zero_grad();
            loss.backward();
            adam.step(0.1);
        }
    };
    const Tensor<float> x({3}, {1, -2, 3});
    Adam<float> adam(std::vector{x});
    take_steps(adam, x, 5);
    save(adam, path);
    const Tensor<float> continued = x.copy();
    const Tensor<float> started_again = x.copy();
    take_steps(adam, x, 5);

    Adam<float> loaded(std::vector{continued});
    load(loaded, path);
    take_steps(loaded, continued, 5);
    is_equal(continued.copy(), x);

    Adam<float> fresh(std::vector{started_again});
    take_steps(fresh, started_again, 5);
    is_equal((started_again - x).pow(2).sum().item() > 0, true); // Without them, it goes another way
    std::filesystem::remove(path);
}

/**
 * @brief The gradients of all parameters together have a limited length, and keep their direction
 */
template <typename T>
void test_clip_grad_norm() {
    const Tensor<T> x({2}, {1, 2});
    const Tensor<T> y({1, 2}, {3, 4});
    const auto backward = [&](const T factor) {
        const auto loss =
            (x * Tensor<T>({2}, {1, -2})).sum() * factor + (y * Tensor<T>({1, 2}, {4, 10})).sum() * factor;
        loss.zero_grad();
        loss.backward();
    };
    backward(1);
    is_close(clip_grad_norm(std::vector{x, y}, 5.5), T(11)); // sqrt(1 + 4 + 16 + 100)
    is_close(x.grad(), Tensor<T>({2}, {0.5, -1}));
    is_close(y.grad(), Tensor<T>({1, 2}, {2, 5}));
    is_close(clip_grad_norm(std::vector{x, y}, 5.6), T(5.5)); // Short enough, so nothing changes
    is_close(x.grad(), Tensor<T>({2}, {0.5, -1}));

    backward(0);
    is_equal(clip_grad_norm(std::vector{x, y}, 1), T(0));
    is_equal(x.grad(), Tensor<T>({2}, {0, 0}));
    is_equal(clip_grad_norm(std::vector<Tensor<T>>{}, 1), T(0));

    backward(std::numeric_limits<T>::quiet_NaN());
    is_equal(std::isnan(clip_grad_norm(std::vector{x, y}, 1)), true);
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
    test_adam<float>(0);
    test_adam<double>(0);
    test_adam<float>(0.5);
    test_adam<double>(0.5);
    test_save_adam();
    test_clip_grad_norm<float>();
    test_clip_grad_norm<double>();

    return report_results(argv[0]);
}
