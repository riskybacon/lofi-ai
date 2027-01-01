/**
 * @brief Tests of lofi/fused.hpp on the GPU
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdfloat>
#include <type_traits>
#include <vector>

#include <lofi/cuda.hpp>
#include <lofi/cuda_graph.hpp>
#include <lofi/fused.hpp>
#include <lofi/tensor.hpp>
#include <lofi/test_helper.hpp>

constexpr Device CPU = Device::CPU;
constexpr Device CUDA = Device::CUDA;

static std::mt19937 gen(42);

/**
 * @brief The operations in lofi/fused.hpp have to compute the same as the separate ones, which the CPU uses
 */
template <typename T>
void test_fused() {
    no_grad ng_;
    using Bf16 = std::bfloat16_t;
    // func(x, y, cos, type) gets the same tensors on both devices, and returns a tensor with this type
    const auto check = [](const auto &func, const auto &...x) {
        const auto on_gpu = func(std::type_identity<T>{}, x.template to<CUDA>()...);
        is_close(on_gpu.template to<CPU>(), func(std::type_identity<T>{}, x...));
        // Only the end is rounded, so this is exactly the same as rounding the result
        const auto rounded = func(std::type_identity<Bf16>{}, x.template to<CUDA>()...);
        is_equal(rounded.template to<CPU>(), on_gpu.template to<Bf16>().template to<CPU>());
        is_equal(rounded.view({rounded.size()}).size(), rounded.size()); // Throws if there are gaps
    };
    const auto random = [](const extent_type &extents) { return Tensor<T>::randn(extents, gen); };
    for (const size_t n : {2, 8, 34, 128, 600}) {
        for (const size_t rows : {1, 3, 70}) {
            const auto x = random({2, rows, 4, n});
            const auto weight = random({n});
            check([]<typename To>(std::type_identity<To>, const auto &x) { return copy_to<To>(x.transpose(1, 2)); }, x);
            check([]<typename To>(std::type_identity<To>, const auto &x,
                                  const auto &weight) { return rms_norm_to<To>(x, weight, T(0.01)); },
                  x, weight);
            // Like in attention, with a rotation for each row, and gaps between the rows
            check(
                []<typename To>(std::type_identity<To>, const auto &x, const auto &weight, const auto &cos,
                                const auto &sin) {
                    return rms_norm_and_rotate_to<To>(x.transpose(1, 2), weight, T(0.01), cos, sin);
                },
                x, weight, random({rows, n / 2}), random({rows, n / 2}));
            const auto mask = random({rows, 1, n});
            mask.slice({{0, rows}, {0, 1}, {n / 2, n - 1}}) = -std::numeric_limits<T>::infinity();
            check([]<typename To>(std::type_identity<To>, const auto &x,
                                  const auto &mask) { return masked_softmax_to<To>(x * 5, T(3), mask); },
                  x, mask);
            check([]<typename To>(std::type_identity<To>, const auto &x,
                                  const auto &y) { return silu_multiply_to<To>(x, y); },
                  x, random({4, 1}));
            check([]<typename To>(std::type_identity<To>, const auto &x,
                                  const auto &y) { return sigmoid_multiply_to<To>(x, y.template to<To>()); },
                  x, random({4, 1}).template to<Bf16>().template to<T>()); // So that y is the same in both types
            // Rows that are columns in memory
            check(
                []<typename To>(std::type_identity<To>, const auto &x, const auto &mask) {
                    return masked_softmax_to<To>(x.view({x.size() / 4, 4}).mT(), T(2), mask);
                },
                x, random({x.size() / 4}));
            check(
                []<typename To>(std::type_identity<To>, const auto &x, const auto &weight) {
                    return rms_norm_to<To>(x.view({x.size() / 4, 4}).mT(), weight, T(1));
                },
                x, random({x.size() / 4}));
        }
    }

    const auto x = random({2, 4}).template to<CUDA>();
    const auto two = random({2}).template to<CUDA>();
    const auto three = random({3}).template to<CUDA>();
    const auto four = random({4}).template to<CUDA>();
    throws_exception(std::invalid_argument, rms_norm_to<T>(x, three, T(1)));
    throws_exception(std::invalid_argument, rms_norm_and_rotate_to<T>(x, three, T(1), two, two));
    throws_exception(std::invalid_argument, rms_norm_and_rotate_to<T>(x, four, T(1), four, two));
    throws_exception(std::invalid_argument,
                     rms_norm_and_rotate_to<T>(x.slice({{0, 2}, {0, 3}}), three, T(1), two, two));
    throws_exception(std::invalid_argument, masked_softmax_to<T>(x, T(1), three));
    throws_exception(std::invalid_argument, masked_softmax_to<T>(four, T(1), x));
    throws_exception(std::invalid_argument, silu_multiply_to<T>(x, three));
}

/**
 * @brief Products with one row have their own kernel, but only for some layouts and sizes. All others have to work too.
 *
 * The numbers are small multiples of 1/8, so all sums are exact, and their order doesn't matter.
 */
void test_products_with_vector() {
    no_grad ng_;
    using Bf16 = std::bfloat16_t;
    const auto eighths = [](const extent_type &extents) {
        return (Tensor<size_t>::randint(0, 9, extents, gen).to<float>() / 8 - 0.5f).to<Bf16>();
    };
    const auto check_products = [&](const Tensor<Bf16> &x, const Tensor<Bf16> &a, const Tensor<Bf16> &b,
                                    const Tensor<Bf16> &c) {
        const auto [xa, xb, xc] = matmul_each(x.to<CUDA>(), a.to<CUDA>().mT(), b.to<CUDA>().mT(), c.to<CUDA>().mT());
        is_equal(xa.to<CPU>(), matmul(x, a.mT()));
        is_equal(xb.to<CPU>(), matmul(x, b.mT()));
        is_equal(xc.to<CPU>(), matmul(x, c.mT()));
        // With an addition, also of something that has to be broadcast
        const auto z = eighths(xa.extents()).to<float>();
        const auto last = z.select(0, 0);
        is_equal(matmul_add(x.to<CUDA>(), a.to<CUDA>().mT(), z.to<CUDA>()).to<CPU>(), matmul_add(x, a.mT(), z));
        is_equal(matmul_add(x.to<CUDA>(), a.to<CUDA>().mT(), last.copy().to<CUDA>()).to<CPU>(),
                 matmul_add(x, a.mT(), last));
        const auto gated = [&]<typename To>(std::type_identity<To>) {
            return gated_matmul_to<To>(x.to<CUDA>(), a.to<CUDA>().mT(), c.to<CUDA>().mT());
        };
        const auto on_gpu = gated(std::type_identity<float>{});
        is_close(on_gpu.to<CPU>(), silu(matmul(x, a.mT())) * matmul(x, c.mT()));
        is_equal(gated(std::type_identity<Bf16>{}).to<CPU>(), on_gpu.to<Bf16>().to<CPU>());
    };
    for (const size_t n : {8, 63, 64, 72, 256, 264, 512, 1000, 1024, 2048, 3072}) {
        for (const size_t rows : {1, 2}) {
            check_products(eighths({1, rows, n}), eighths({40, n}), eighths({1, n}), eighths({40, n}));
            check_products(eighths({rows, n}), eighths({1100, n}), eighths({7, n}), eighths({1100, n}));
        }
        // With more than 1,024 elements, several warps share each result, but only if the matrices fill whole blocks
        check_products(eighths({1, n}), eighths({40, n}), eighths({8, n}), eighths({40, n}));
    }
    // Views of larger matrices: rows with a distance of 80 elements, and starts that are aligned or aren't
    const auto x = eighths({3, 80}).to<CUDA>();
    const auto w = eighths({50, 80}).to<CUDA>();
    for (const size_t first : {0, 8, 3}) {
        const auto part = [first](const Tensor<Bf16, CUDA> &x, const size_t row, const size_t rows) {
            return x.slice({{row, row + rows}, {first, first + 72}});
        };
        const auto a = part(w, 1, 20);
        const auto b = part(w, 30, 20);
        const auto row = part(x, 2, 1);
        const auto expected = [&](const Tensor<Bf16, CUDA> &weight) {
            return matmul(row.to<CPU>().copy(), weight.to<CPU>().copy().mT());
        };
        is_equal(matmul(row, a.mT()).to<CPU>(), expected(a));
        const auto [xa, xb] = matmul_each(row, a.mT(), b.mT());
        is_equal(xa.to<CPU>(), expected(a));
        is_equal(xb.to<CPU>(), expected(b));
        is_close(gated_matmul_to<float>(row, a.mT(), b.mT()).to<CPU>(), silu(expected(a)) * expected(b));
    }
    // A matrix that isn't transposed
    const auto [xw] = matmul_each(x.slice({{0, 1}, {0, 50}}), w);
    is_equal(xw.to<CPU>(), matmul(x.to<CPU>().slice({{0, 1}, {0, 50}}), w.to<CPU>()));
    throws_exception(std::invalid_argument, matmul_each(x, w));
    throws_exception(std::invalid_argument, gated_matmul_to<float>(x, w.mT(), w.slice({{0, 9}, {0, 80}}).mT()));
}

/**
 * @brief Two products and SiLU with many rows are one kernel, if the result is in BF16. It has to round only once.
 *
 * The numbers are small multiples of 1/8, so all sums are exact, and their order doesn't matter.
 */
void test_gated_matmul() {
    no_grad ng_;
    using Bf16 = std::bfloat16_t;
    const auto eighths = [](const extent_type &extents) {
        return (Tensor<size_t>::randint(0, 9, extents, gen).to<float>() / 8 - 0.5f).to<Bf16>().to<CUDA>();
    };
    const auto check = [](const auto &x, const auto &gate, const auto &weight) {
        const auto expected = silu_multiply_to<Bf16>(matmul(x, gate), matmul(x, weight));
        is_equal(gated_matmul_to<Bf16>(x, gate, weight).template to<CPU>(), expected.template to<CPU>());
    };
    // Both weights as the halves of one, for one row and for more, which have different kernels
    for (const size_t rows : {1, 2, 47, 48, 100, 300}) {
        for (const size_t columns : {8, 33, 1200}) {
            const auto joined = eighths({2 * columns, 512});
            const auto gate = joined.slice({{0, columns}, {0, 512}}).mT();
            const auto weight = joined.slice({{columns, 2 * columns}, {0, 512}}).mT();
            for (const auto &x : {eighths({rows, 512}), eighths({1, rows, 512})}) {
                const auto expected = silu_multiply_to<Bf16>(matmul(x, gate), matmul(x, weight));
                const auto result = gated_matmul_to<Bf16>(x, joined.mT());
                is_equal(result.to<CPU>(), expected.to<CPU>());
            }
        }
    }
    // Whole tiles, parts of them, and enough rows for small and large tiles
    for (const size_t rows : {2, 16, 63, 64, 65, 128, 200, 256, 513}) {
        for (const auto &[columns, k] :
             {std::pair<size_t, size_t>{8, 8}, {33, 64}, {64, 72}, {200, 100}, {3072, 256}}) {
            const auto gate = eighths({columns, k});
            const auto weight = eighths({columns, k});
            check(eighths({rows, k}), gate.mT(), weight.mT());
            check(eighths({1, rows, k}), gate.mT(), weight.mT());
        }
    }
    // Parts of larger matrices, with starts that are aligned or aren't, weights that aren't transposed, and a batch
    const auto numbers = eighths({300, 400});
    for (const size_t first : {0, 8, 3}) {
        const auto x = numbers.slice({{5, 205}, {first, first + 96}});
        const auto gate = numbers.slice({{10, 150}, {first, first + 96}});
        const auto weight = numbers.slice({{160, 300}, {first + 96, first + 192}});
        check(x, gate.mT(), weight.mT());
        check(x, numbers.slice({{0, 96}, {first, first + 80}}), numbers.slice({{96, 192}, {first, first + 80}}));
    }
    check(eighths({3, 70, 96}), eighths({40, 96}).mT(), eighths({40, 96}).mT());
}

/**
 * @brief A product, a bias and GELU are one kernel. It has to round only once.
 *
 * The numbers are small multiples of 1/8, so all sums are exact, and their order doesn't matter.
 */
void test_matmul_add_gelu() {
    no_grad ng_;
    using Bf16 = std::bfloat16_t;
    std::mt19937 gen(42); // Its own, so that the tests after this one get the same numbers as without it
    const auto eighths = [&gen](const extent_type &extents) {
        return (Tensor<size_t>::randint(0, 9, extents, gen).to<float>() / 8 - 0.5f).to<Bf16>().to<CUDA>();
    };
    const auto check = [](const auto &x, const auto &weight, const auto &bias) {
        const auto expected = gelu(matmul_add(x, weight, bias));
        is_equal(matmul_add_gelu_to<Bf16>(x, weight, bias).template to<CPU>(),
                 expected.template to<Bf16>().template to<CPU>());
        is_equal(matmul_add_gelu_to<float>(x, weight, bias).template to<CPU>(), expected.template to<CPU>());
    };
    // Whole tiles, parts of them, and enough rows for small and large tiles
    for (const size_t rows : {1, 2, 63, 64, 65, 200, 513}) {
        for (const auto &[k, columns] :
             {std::pair<size_t, size_t>{8, 8}, {64, 33}, {72, 64}, {100, 200}, {256, 3072}, {1024, 130}}) {
            const auto weight = eighths({k, columns});
            const auto bias = eighths({columns}).to<float>();
            check(eighths({rows, k}), weight, bias);
            check(eighths({1, rows, k}), weight, bias);
        }
    }
    // A batch, whose rows are joined
    check(eighths({3, 70, 96}), eighths({96, 200}), eighths({200}).to<float>());
    // Parts of larger matrices, with starts that are aligned or aren't, and a bias with gaps
    const auto numbers = eighths({300, 400});
    const auto more = eighths({300, 2}).to<float>();
    for (const size_t first : {0, 8, 3}) {
        const auto x = numbers.slice({{5, 205}, {first, first + 96}});
        const auto weight = numbers.slice({{200, 296}, {first + 96, first + 296}});
        check(x, weight, more.slice({{first, first + 200}}).select(1, 0));
        check(x, weight, more.view({600}).slice({{first, first + 200}}));
        check(x, numbers.slice({{0, 200}, {first, first + 96}}).mT(), more.view({600}).slice({{0, 200}}));
    }
    // A batch whose rows can't be joined, a bias that has to be broadcast, and nothing at all
    check(numbers.view({3, 100, 400}).slice({{0, 3}, {0, 50}}), eighths({400, 40}), eighths({40}).to<float>());
    check(numbers, eighths({400, 40}), eighths({1}).to<float>());
    check(eighths({5, 0}), eighths({0, 40}), eighths({40}).to<float>());
    check(eighths({0, 8}), eighths({8, 40}), eighths({40}).to<float>());
    throws_exception(std::invalid_argument, matmul_add_gelu_to<Bf16>(numbers, numbers, more.view({600})));
}

/**
 * @brief Products that normalize their row first give the same as a norm and then a product
 *
 * Only the rounding errors can be different, because the kernels don't add up all sums in the same order, and some
 * divide by the size of the row after the product.
 */
void test_normalized_products() {
    no_grad ng_;
    using Bf16 = std::bfloat16_t;
    const auto randn = [](const extent_type &extents) { return Tensor<float>::randn(extents, gen).to<CUDA>(); };
    const auto are_near = [](const auto &x, const auto &y, const float error) {
        return std::ranges::equal(
            x.template to<float>().template to<CPU>(), y.template to<float>().template to<CPU>(),
            [&](const float a, const float b) { return a == b || std::abs(a - b) <= error + std::abs(b) / 128; });
    };
    const auto check = [&](const RmsNormed<float, CUDA> &x, const Tensor<Bf16, CUDA> &a, const Tensor<Bf16, CUDA> &b) {
        const auto normed = x.to<Bf16>();
        // The sums are about as large as the root of their number of terms, and a gate multiplies two of them
        const auto n = static_cast<float>(x.extents(x.x.rank() - 1));
        const float error = 0.01f * std::sqrt(n);
        const auto [xa, xb, xc] = matmul_each(x, a, b, a);
        const auto [ya, yb, yc] = matmul_each(normed, a, b, a);
        is_equal(are_near(xa, ya, error), true);
        is_equal(are_near(xb, yb, error), true);
        is_equal(are_near(xc, yc, error), true);
        is_equal(are_near(matmul_each(x, a)[0], ya, error), true);
        is_equal(are_near(gated_matmul_to<Bf16>(x, a, a), gated_matmul_to<Bf16>(normed, a, a), 0.05f * n), true);
        is_equal(are_near(gated_matmul_to<float>(x, b, b), gated_matmul_to<float>(normed, b, b), 0.05f * n), true);
    };
    // Rows with more than 4,096 elements are too long for this kernel, and the last sizes aren't a multiple of 8
    for (const size_t n : {8, 64, 512, 1000, 1024, 1032, 2048, 2560, 4096, 4104, 8192, 63, 1020}) {
        const auto a = randn({41, n}).to<Bf16>().mT();
        const auto b = randn({7, n}).to<Bf16>().mT();
        for (const size_t rows : {1, 3}) {
            check({randn({1, rows, n}), randn({n}), 0.01f}, a, b);
        }
        check({randn({1, n}) * 0, randn({n}), 1e-6f}, a, b);
    }
    // Views that start at a multiple of 16 bytes or not, and the wrong number of weights
    const auto a = randn({41, 1024}).to<Bf16>().mT();
    const auto numbers = randn({3000});
    for (const size_t first : {4, 5}) {
        const auto part = numbers.slice({{first, first + 1024}});
        check({part.view({1, 1024}), randn({1024}), 0.01f}, a, a);
        check({randn({1, 1024}), part, 0.01f}, a, a);
    }
    const RmsNormed<float, CUDA> wrong{randn({1, 1024}), randn({512}), 0.01f};
    throws_exception(std::invalid_argument, matmul_each(wrong, a));
    throws_exception(std::invalid_argument, gated_matmul_to<Bf16>(wrong, a, a));
}

/**
 * @brief Products of several rows with something before or after them, which are one kernel for up to 16 rows
 *
 * All numbers in a row have the same size, a power of 2, so that nothing is rounded: not even a norm. The results must
 * be the same on each device, no matter how many warps share a sum.
 */
void test_products_of_rows() {
    no_grad ng_;
    using Bf16 = std::bfloat16_t;
    const auto randint = [](const size_t end, const extent_type &extents) {
        return Tensor<size_t>::randint(0, end, extents, gen).to<float>();
    };
    const auto eighths = [&](const extent_type &extents) { return randint(9, extents) / 8 - 0.5f; };
    const auto check = [&](const size_t rows, const size_t n, const size_t columns) {
        const auto signs = randint(2, {1, rows, n}) * 2 - 1;
        const auto r = randint(3, {rows, 1});
        const auto x = signs * (r * (r + 1) / 2 + 1); // 1, 2 or 4 times as large
        const auto norm_weight = eighths({n});
        const auto normed = (signs * norm_weight).to<Bf16>();
        const auto weight = eighths({2 * columns, n}).to<Bf16>();
        const auto before = eighths({1, rows, 2 * columns});
        const auto gpu_weight = weight.to<CUDA>().mT();
        const RmsNormed<float, CUDA> gpu_x{x.to<CUDA>(), norm_weight.to<CUDA>(), 0};
        const auto product = matmul(normed, weight.mT());

        is_equal(matmul_each(gpu_x, gpu_weight)[0].to<CPU>(), product);
        is_equal(matmul_add(normed.to<CUDA>(), gpu_weight, before.to<CUDA>()).to<CPU>(), product + before);
        const auto half = [&](const size_t i) {
            return product.slice({{0, 1}, {0, rows}, {i * columns, (i + 1) * columns}}).copy().to<CUDA>();
        };
        const auto gated = silu_multiply_to<Bf16>(half(0), half(1)).to<CPU>();
        is_equal(gated_matmul_to<Bf16>(gpu_x, gpu_weight).to<CPU>(), gated);
        is_equal(gated_matmul_to<Bf16>(normed.to<CUDA>(), gpu_weight).to<CPU>(), gated);
    };
    for (const size_t rows : {1, 2, 8, 9, 16, 17, 64, 65, 300}) {
        for (const size_t n : {8, 64, 72, 1024, 2048, 3000}) {
            check(rows, n, 20);
            check(rows, n, 33);
        }
        check(rows, 1024, 512);
        check(rows, 1024, 3072);
    }
    // A gate and a weight with different distances between their columns
    const auto rows = eighths({8, 64}).to<Bf16>();
    const auto gate = eighths({40, 64}).to<Bf16>();
    const auto wide = eighths({40, 80}).to<Bf16>();
    const auto part = [](const auto &x) { return x.slice({{0, 40}, {8, 72}}); };
    is_equal(gated_matmul_to<Bf16>(rows.to<CUDA>(), gate.to<CUDA>().mT(), part(wide.to<CUDA>()).mT()).to<CPU>(),
             silu_multiply_to<Bf16>(matmul(rows, gate.mT()).to<CUDA>(), matmul(rows, part(wide).copy().mT()).to<CUDA>())
                 .to<CPU>());
    // The same in a graph, several times
    const auto x = eighths({8, 1024}).to<Bf16>().to<CUDA>();
    const auto weight = eighths({128, 1024}).to<Bf16>().to<CUDA>().mT();
    const auto before = eighths({8, 128}).to<CUDA>();
    const auto expected = matmul_add(x, weight, before).to<CPU>();
    Tensor<float, CUDA> result({8, 128});
    CudaGraph graph([&] { result = matmul_add(x, weight, before); });
    for (int i = 0; i < 20; ++i) {
        graph.run();
        is_equal(result.to<CPU>(), expected);
    }
}

/**
 * @brief Whether a cache on the GPU has the expected numbers
 *
 * It has millions of them, and is compared after each call. Most rows don't change, so this compares their memory
 * first. is_equal() goes through all numbers with an iterator, and took most of the time of test_attend_with_cache().
 */
template <typename T>
bool has_numbers(const Tensor<T, CUDA> &cache, const Tensor<T> &expected, const float error, const float relative) {
    const auto copy = cache.template to<CPU>();
    if (copy.extents() != expected.extents() || !copy.layout().is_compact() || !expected.layout().is_compact()) {
        return false;
    }
    const auto is_near = [&](const float a, const float b) {
        return std::abs(a - b) <= error + relative * std::abs(b);
    };
    const size_t n = copy.extents(copy.rank() - 1);
    for (size_t first = 0; first < copy.size(); first += n) {
        const T *row = copy.elements().data + first;
        const T *expected_row = expected.elements().data + first;
        if (std::memcmp(row, expected_row, n * sizeof(T)) != 0 && !std::equal(row, row + n, expected_row, is_near)) {
            return false;
        }
    }
    return true;
}

/**
 * @brief New tokens of several texts, one or many for each, compared with the CPU
 */
template <typename To, size_t n>
void test_attend_with_cache() {
    no_grad ng_;
    constexpr size_t context = 600;
    size_t num_different = 0; // Rows with large scores in BF16, see below
    const auto randn = [](const extent_type &extents) { return Tensor<float>::randn(extents, gen); };
    for (const auto &[heads, shared, num_places] :
         {std::array<size_t, 3>{16, 8, 1}, {16, 8, 5}, {2, 1, 1}, {2, 1, 40}, {12, 3, 2}}) {
        const auto keys = randn({num_places, shared, context, n}).template to<To>();
        const auto values = randn(keys.extents()).template to<To>();
        const auto gpu_keys = keys.template to<CUDA>();
        const auto gpu_values = values.template to<CUDA>();
        const auto check = [&](const std::vector<size_t> &positions, const std::vector<size_t> &places,
                               const float scale, const size_t num_single, const std::vector<size_t> &parts) {
            const size_t texts = positions.size();
            const TokenHeads<float, CPU> token{.queries = randn({texts, heads, n}),
                                               .keys = randn({texts, shared, n}),
                                               .values = randn({texts, shared, n}),
                                               .query_weight = randn({n}) * scale,
                                               .key_weight = randn({n}),
                                               .eps = 0.01f,
                                               .cos = randn({texts, n / 2}),
                                               .sin = randn({texts, n / 2}),
                                               .position = Tensor<size_t>({texts}, positions),
                                               .place = Tensor<size_t>({texts}, places),
                                               .groups = TokenGroups<CPU>(num_single, parts)};
            const TokenHeads<float, CUDA> on_gpu{.queries = token.queries.to<CUDA>(),
                                                 .keys = token.keys.to<CUDA>(),
                                                 .values = token.values.to<CUDA>(),
                                                 .query_weight = token.query_weight.to<CUDA>(),
                                                 .key_weight = token.key_weight.to<CUDA>(),
                                                 .eps = token.eps,
                                                 .cos = token.cos.to<CUDA>(),
                                                 .sin = token.sin.to<CUDA>(),
                                                 .position = token.position.to<CUDA>(),
                                                 .place = token.place.to<CUDA>(),
                                                 .groups = TokenGroups<CUDA>(num_single, parts)};
            const auto result = attend_with_cache(on_gpu, gpu_keys, gpu_values).template to<CPU>();
            const auto expected = attend_with_cache(token, keys, values);
            const auto are_near = [](const Tensor<To> &x, const Tensor<To> &y, const float error,
                                     const float relative) {
                return std::ranges::equal(
                    x.template to<float>(), y.template to<float>(),
                    [&](const float a, const float b) { return std::abs(a - b) <= error + relative * std::abs(b); });
            };
            // With BF16, a number can be rounded in the other direction, which is a step of at most 1 / 128 of it. The
            // CPU also rounds the shares, so the results are a bit more different.
            constexpr bool is_float = std::same_as<To, float>;
            constexpr float step = is_float ? 0 : 1.f / 128;
            // In float, larger scores have larger rounding errors, on both devices.
            const float float_error = scale > 1 ? 3e-4f : 1e-4f;
            if (is_float || scale == 1) {
                is_equal(are_near(result, expected, is_float ? float_error : 0.02f, step), true);
            } else {
                // If a number of a query is almost exactly between two numbers of BF16, the CPU and the GPU can round
                // it differently. Large scores magnify this, so that the whole row is different.
                const extent_type rows = {texts * heads, n};
                for (size_t row = 0; row < rows[0]; ++row) {
                    num_different +=
                        !are_near(result.view(rows).select(0, row), expected.view(rows).select(0, row), 0.02f, step);
                }
            }
            is_equal(has_numbers(gpu_keys, keys, 1e-5, step), true);
            is_equal(has_numbers(gpu_values, values, 0, 0), true);

            // The same tokens again, but now the queries, keys and values of each token are next to each other
            const Tensor<float, CUDA> all({texts, heads + 2 * shared, n});
            const auto part = [&](const size_t first, const size_t count) {
                return all.slice({{0, texts}, {first, first + count}, {0, n}});
            };
            auto joined = on_gpu;
            joined.queries = part(0, heads);
            joined.keys = part(heads, shared);
            joined.values = part(heads + shared, shared);
            joined.queries += on_gpu.queries;
            joined.keys += on_gpu.keys;
            joined.values += on_gpu.values;
            is_equal(attend_with_cache(joined, gpu_keys, gpu_values).template to<CPU>(), result);
            is_equal(has_numbers(gpu_values, values, 0, 0), true);
        };
        const std::vector<size_t> interesting = {0, 1, 2, 7, 8, 9, 31, 63, 64, 65, 255, 256, 511, 598, 599};
        if (num_places == 1) {
            for (const size_t position : interesting) {
                check({position}, {0}, 1, 1, {});
                check({position}, {0}, 30, 1, {}); // One key gets almost everything
            }
            // A part of a prompt after some other tokens
            for (const auto &[before, count] : std::vector<std::array<size_t, 2>>{{0, 1},
                                                                                  {0, 2},
                                                                                  {0, 15},
                                                                                  {0, 16},
                                                                                  {0, 17},
                                                                                  {1, 63},
                                                                                  {47, 17},
                                                                                  {48, 16},
                                                                                  {63, 2},
                                                                                  {100, 200},
                                                                                  {0, 600},
                                                                                  {599, 1}}) {
                std::vector<size_t> positions(count);
                std::ranges::iota(positions, before);
                check(positions, std::vector<size_t>(count, 0), 1, 0, {count});
                check(positions, std::vector<size_t>(count, 0), 30, 0, {count});
            }
            continue;
        }
        // Two texts with one new token, and then parts of all others
        if (num_places > 2) {
            std::vector<size_t> positions = {37, 599};
            std::vector<size_t> places = {1, 0};
            std::vector<size_t> parts;
            for (size_t place = num_places - 1; place > 1; --place) {
                parts.push_back(1 + 23 * place % 50);
                for (size_t i = 0; i < parts.back(); ++i) {
                    positions.push_back(70 * (place % 7) + i);
                    places.push_back(place);
                }
            }
            check(positions, places, 1, 2, parts);
            check(positions, places, 30, 2, parts);
        }
        // Texts of different lengths, in places without any order
        std::vector<size_t> places(num_places);
        std::ranges::iota(places, 0);
        for (size_t texts = 1; texts <= num_places; texts = texts < 5 ? texts + 1 : 2 * texts) {
            std::ranges::shuffle(places, gen);
            std::vector<size_t> positions(texts);
            for (size_t &position : positions) {
                position = interesting[std::uniform_int_distribution<size_t>(0, interesting.size() - 1)(gen)];
            }
            const std::vector<size_t> used(places.begin(), places.begin() + static_cast<ssize_t>(texts));
            check(positions, used, 1, texts, {});
            check(positions, used, 30, texts, {});
        }
    }
    // So far, it was at most one row in a call of this function
    is_equal(num_different <= 3, true);
}

/**
 * @brief Everything that attend_with_cache() can't do is an error
 */
void test_attend_errors() {
    no_grad ng_;
    const auto attend = [](const size_t heads, const size_t shared, const size_t n, const std::vector<size_t> &position,
                           const std::vector<size_t> &place) {
        const auto zeros = [](const extent_type &extents) { return Tensor<float, CUDA>::zeros(extents); };
        const size_t texts = position.size();
        const TokenHeads<float, CUDA> token{.queries = zeros({texts, heads, n}),
                                            .keys = zeros({texts, shared, n}),
                                            .values = zeros({texts, shared, n}),
                                            .query_weight = zeros({n}),
                                            .key_weight = zeros({n}),
                                            .eps = 1,
                                            .cos = zeros({texts, n / 2}),
                                            .sin = zeros({texts, n / 2}),
                                            .position = Tensor<size_t>({texts}, position).to<CUDA>(),
                                            .place = Tensor<size_t>({place.size()}, place).to<CUDA>()};
        return attend_with_cache(token, zeros({3, shared, 20, n}), zeros({3, shared, 20, n})).to<CPU>();
    };
    is_equal(attend(4, 2, 128, {19}, {2}), Tensor<float>({1, 4, 128}));
    is_equal(attend(4, 2, 128, {19, 0}, {2, 1}), Tensor<float>({2, 4, 128}));
    throws_exception(std::out_of_range, attend(4, 2, 128, {20}, {0}));
    throws_exception(std::out_of_range, attend(4, 2, 128, {3, 20}, {0, 1}));
    throws_exception(std::out_of_range, attend(4, 2, 128, {0}, {3}));
    throws_exception(std::out_of_range, attend(4, 2, 128, {19, 19}, {1, SIZE_MAX}));
    throws_exception(std::invalid_argument, attend(4, 2, 128, {0, 0}, {0}));
    throws_exception(std::invalid_argument, attend(4, 2, 64, {0}, {0})); // No kernel for this size
    throws_exception(std::invalid_argument, attend(2, 2, 128, {0}, {0}));
    throws_exception(std::invalid_argument, attend(3, 2, 128, {0}, {0}));
}

/**
 * @brief A product, an addition and a norm, compared with separate kernels
 */
void test_matmul_add_normed() {
    no_grad ng_;
    using BF16 = std::bfloat16_t;
    for (const size_t rows : {1, 3, 20, 33}) {
        for (const size_t columns : {8, 12, 1024, 2560, 8192, 8196, 30}) {
            const auto randn = [](const extent_type &extents) { return Tensor<float>::randn(extents, gen); };
            const auto x = randn({1, rows, 64}).to<BF16>().to<CUDA>();
            const auto weight = randn({columns, 64}).to<BF16>().to<CUDA>().mT();
            const auto z = randn({1, rows, columns}).to<CUDA>();
            const auto norm_weight = randn({columns}).to<CUDA>();
            const auto normed = matmul_add_normed(x, weight, z, norm_weight, 0.01f);
            const auto sum = matmul_add(x, weight, z);
            const auto near = [](const auto &x, const auto &y, const float limit) {
                const auto difference =
                    x.template to<float>().template to<CPU>() - y.template to<float>().template to<CPU>();
                return (difference * difference).view({difference.size()}).max(0).values.item() < limit * limit;
            };
            is_equal(near(normed.x, sum, 1e-4f), true);
            is_equal(near(normed.to<BF16>(), rms_norm_to<BF16>(sum, norm_weight, 0.01f), 0.02f), true);
            const bool is_fused = rows > lofi::MAX_FEW_ROWS && columns % 4 == 0 && columns <= lofi::MAX_NORMALIZED_SUM;
            is_equal(normed.result.size() > 0, is_fused);
        }
    }
}

/**
 * @brief Linear attention for new tokens of several texts, compared with the CPU
 */
template <typename InProducts>
void test_linear_attention() {
    no_grad ng_;
    constexpr size_t n = lofi::LINEAR_HEAD_SIZE;
    constexpr size_t mixed_tokens = lofi::MIXED_TOKENS;
    constexpr size_t num_places = 5;
    const auto randn = [](const extent_type &extents) { return Tensor<float>::randn(extents, gen); };
    for (const auto &[key_heads, value_heads] : {std::array<size_t, 2>{2, 2}, {2, 6}, {1, 3}}) {
        const size_t channels = (2 * key_heads + value_heads) * n;
        const LinearMemory<float, CPU> memory(num_places, key_heads, value_heads, n, mixed_tokens);
        const LinearMemory<float, CUDA> gpu_memory(num_places, key_heads, value_heads, n, mixed_tokens);
        const auto mix = randn({channels, mixed_tokens});
        const auto rate = randn({value_heads}).exp();
        const auto rate_bias = randn({value_heads}) - 3.f;
        std::array<size_t, num_places> sizes{};
        // Each step reads some new tokens of each text. The first ones of all texts have a single one.
        const auto step = [&](const size_t num_single, const std::vector<size_t> &parts) {
            std::vector<size_t> positions;
            std::vector<size_t> places;
            for (size_t text = 0; text < num_single + parts.size(); ++text) {
                const size_t place = num_places - 1 - text;
                for (size_t i = 0; i < (text < num_single ? 1 : parts[text - num_single]); ++i) {
                    positions.push_back(sizes[place]++);
                    places.push_back(place);
                }
            }
            const size_t tokens = positions.size();
            // One product computes all of them
            const auto all = randn({tokens, channels + 2 * value_heads});
            const auto compute = [&]<Device D>(std::integral_constant<Device, D>,
                                               const LinearMemory<float, D> &memory) {
                const auto on_device = all.template to<D>();
                const auto part = [&](const size_t first, const size_t count) {
                    return on_device.slice({{0, tokens}, {first, first + count}});
                };
                return linear_attention<InProducts>(
                           LinearTokens<float, D>{.queries_keys_values = part(0, channels),
                                                  .key_heads = key_heads,
                                                  .head_size = n,
                                                  .mix = mix.template to<D>(),
                                                  .decay = part(channels, value_heads),
                                                  .step = part(channels + value_heads, value_heads),
                                                  .rate = rate.template to<D>(),
                                                  .rate_bias = rate_bias.template to<D>(),
                                                  .position = Tensor<size_t>({tokens}, positions).template to<D>(),
                                                  .place = Tensor<size_t>({tokens}, places).template to<D>(),
                                                  .groups = TokenGroups<D>(num_single, parts)},
                           memory)
                    .template to<CPU>();
            };
            const auto near = [](const Tensor<float> &x, const Tensor<float> &y) {
                if constexpr (std::is_same_v<InProducts, float>) {
                    return std::ranges::equal(x, y,
                                              [](const float a, const float b) { return std::abs(a - b) < 2e-5f; });
                } else { // The inputs of products are rounded
                    const auto difference = x - y;
                    return (difference * difference).sum().item() < 1e-4f * (y * y).sum().item();
                }
            };
            const auto expected = compute(std::integral_constant<Device, CPU>{}, memory);
            is_equal(near(compute(std::integral_constant<Device, CUDA>{}, gpu_memory), expected), true);
            is_equal(near(gpu_memory.matrices.to<CPU>(), memory.matrices), true);
            is_equal(gpu_memory.recent.to<CPU>(), memory.recent);
        };
        step(5, {});
        step(5, {});
        step(1, {2, 3});
        step(0, {1, 4, 5, 17});
        step(0, {16, 32});
        step(5, {});
        step(2, {100});
        sizes[4] = 0; // Another text in the same place
        step(3, {7});
        step(1, {});
    }
    // An index that is out of range is an error, and doesn't write anywhere
    const LinearMemory<float, CUDA> memory(2, 1, 1, n, mixed_tokens);
    const auto attend = [&](const size_t place) {
        const auto zeros = [](const extent_type &extents) { return Tensor<float, CUDA>::zeros(extents); };
        return linear_attention(LinearTokens<float, CUDA>{.queries_keys_values = zeros({1, 3 * n}),
                                                          .key_heads = 1,
                                                          .head_size = n,
                                                          .mix = zeros({3 * n, mixed_tokens}),
                                                          .decay = zeros({1, 1}),
                                                          .step = zeros({1, 1}),
                                                          .rate = zeros({1}),
                                                          .rate_bias = zeros({1}),
                                                          .position = Tensor<size_t, CUDA>({1}),
                                                          .place = Tensor<size_t>({1}, {place}).to<CUDA>()},
                                memory)
            .to<CPU>();
    };
    is_equal(attend(1), Tensor<float>({1, 1, n}));
    throws_exception(std::out_of_range, attend(2));
}

int main(int, char **argv) {
    int num_gpus = 0;
    if (cudaGetDeviceCount(&num_gpus) != cudaSuccess || num_gpus == 0) {
        std::cout << "There is no GPU" << std::endl;
        return 77;
    }

    test_fused<float>();
    test_fused<double>();
    test_products_with_vector();
    test_gated_matmul();
    test_matmul_add_gelu();
    test_normalized_products();
    test_products_of_rows();
    test_attend_with_cache<float, 128>();
    test_attend_with_cache<float, 256>();
    test_attend_with_cache<std::bfloat16_t, 128>();
    test_attend_with_cache<std::bfloat16_t, 256>();
    test_attend_errors();
    test_matmul_add_normed();
    test_linear_attention<float>();
    test_linear_attention<std::bfloat16_t>();

    return report_results(argv[0]);
}
