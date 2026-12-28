/**
 * @brief Measures the operations with a formula for a row or a whole tensor, on one core of the CPU
 *
 * Usage: row_operations [milliseconds for each number]
 *
 * These formulas are shared with the GPU. A change that makes them faster there must not make them slower here, so
 * compare the results before and after it. It depends a lot on how the elements are ordered in memory: along a row,
 * they are next to each other, but not along a column.
 *
 * The times are medians in microseconds, for the value alone, and with the gradient.
 */
#include <algorithm>
#include <chrono>
#include <format>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <lofi/optim.hpp>
#include <lofi/tensor.hpp>

using Floats = Tensor<float>;

static std::mt19937 gen(42);

template <typename Func>
double median_time(const std::chrono::milliseconds duration, Func func) {
    using clock = std::chrono::steady_clock;
    std::vector<double> times;
    const auto end = clock::now() + duration;
    while (times.size() < 5 || clock::now() < end) {
        const auto start = clock::now();
        func();
        times.push_back(std::chrono::duration<double, std::micro>(clock::now() - start).count());
    }
    std::ranges::nth_element(times, times.begin() + times.size() / 2);
    return times[times.size() / 2];
}

int main(int argc, char **argv) {
    const std::chrono::milliseconds duration(argc > 1 ? std::stoul(argv[1]) : 100);
    omp_set_num_threads(1);

    struct Case {
        std::string name;
        Floats x;
        size_t axis;
    };
    const auto randn = [](const extent_type &extents) { return Floats::randn(extents, gen); };
    const std::vector<Case> cases = {
        {"rows (64,27)", randn({64, 27}), 1},
        {"rows (12,64,128)", randn({12, 64, 128}), 2},
        {"rows (12,4,64,64)", randn({12, 4, 64, 64}), 3},
        {"columns (32,200)", randn({32, 200}), 0},
        {"columns (32,1024)", randn({32, 1024}), 0},
        {"columns (256,200)", randn({256, 200}), 0},
        {"columns (1024,512)", randn({1024, 512}), 0},
        {"columns (64,7)", randn({64, 7}), 0},
        {"columns (2000,1)", randn({2000, 1}), 0},
        {"middle (32,64,48)", randn({32, 64, 48}), 1},
        {"rows, transposed (200,256)", randn({256, 200}).mT(), 1},
        {"rows, transposed (512,1024)", randn({1024, 512}).mT(), 1},
        {"columns, transposed (256,200)", randn({200, 256}).mT(), 0},
        {"columns, transposed (1024,512)", randn({512, 1024}).mT(), 0},
        {"rows, every second (256,100)", randn({256, 100, 2}).select(2, 0), 1},
        {"columns, every second (256,100)", randn({256, 100, 2}).select(2, 0), 0},
    };

    std::cout << std::format("{:<34}{:>20}{:>20}{:>20}\n", "", "softmax", "log_softmax", "standardize");
    for (const auto &[name, x, axis] : cases) {
        std::cout << std::format("{:<34}", name);
        const auto weights = randn(x.extents());
        const auto measure = [&](auto func) {
            const double value = median_time(duration, [&]() {
                no_grad ng_;
                func();
            });
            const double both = median_time(duration, [&]() { func().backward(weights); });
            std::cout << std::format("{:>10.1f}{:>10.1f}", value, both) << std::flush;
        };
        measure([&]() { return x.softmax(axis); });
        measure([&]() { return x.log_softmax(axis); });
        measure([&]() { return x.standardize(axis, 1e-5f).values; });
        std::cout << "\n";
    }

    std::cout << "\n";
    for (const extent_type &extents : {extent_type{27}, extent_type{128, 512}, extent_type{1024, 1024}}) {
        const auto parameter = randn(extents);
        parameter.backward(randn(extents));
        const std::vector<Floats> parameters = {parameter};
        Adam<float> adam(parameters);
        std::cout << std::format("Adam, {:<28}{:>10.1f}\n", std::format("{} elements", parameter.size()),
                                 median_time(duration, [&]() { adam.step(1e-3f); }));
    }
    return 0;
}
