/**
 * @brief Tests of the layers, and of the functions around them. test_gpt also tests the layers of a GPT.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdfloat>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <lofi/graphviz.hpp>
#include <lofi/nn.hpp>
#include <lofi/test_helper.hpp>

void test_random() {
    std::mt19937 gen(42);
    const auto x = Tensor<double>::randn({100, 100}, gen, 3);
    is_equal(std::abs(x.mean().item()) < 0.1, true);
    is_equal(std::abs(std::sqrt((x * x).mean().item()) - 3) < 0.1, true);

    const auto numbers = Tensor<size_t>::randint(2, 5, {1000}, gen);
    std::vector<size_t> counts(6);
    for (const size_t i : numbers) {
        ++counts.at(i);
    }
    is_equal(counts[0] + counts[1] + counts[5], size_t{0});
    is_equal(counts[2] > 250 && counts[3] > 250 && counts[4] > 250, true);
    throws_exception(std::invalid_argument, Tensor<size_t>::randint(3, 3, {1}, gen));
}

#ifdef __STDCPP_FLOAT16_T__
/**
 * @brief std::normal_distribution can return NaN for this type, so randn() must not use it directly
 */
void test_random_16_bit() {
    std::mt19937 gen(42);
    const auto x = Tensor<std::float16_t>::randn({1000}, gen);
    is_equal(std::ranges::all_of(x, [](const auto x_i) { return std::abs(static_cast<float>(x_i)) < 6; }), true);
}
#endif

/**
 * @brief The values that its authors published: https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors
 */
void test_philox() {
    struct Example {
        std::array<uint32_t, 4> counter;
        uint64_t key;
        std::array<uint32_t, 4> expected;
    };
    for (const auto &[counter, key, expected] :
         std::vector<Example>{{{0, 0, 0, 0}, 0, {0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8}},
                              {{~0u, ~0u, ~0u, ~0u}, ~uint64_t{0}, {0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd}},
                              {{0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344},
                               0x299f31d0a4093822,
                               {0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1}}}) {
        is_equal(lofi::philox(counter, key) == expected, true);
    }
}

void test_dropout() {
    std::mt19937 gen(1);
    const auto x = Tensor<double>::randn({101, 99}, gen).pow(2) + 1; // Never 0
    const auto y = dropout(x, 0.2, gen);
    size_t dropped = 0;
    for (const auto [x_i, y_i] : zip(x, y)) {
        if (y_i == 0) {
            ++dropped;
        } else {
            is_close(y_i, x_i * 1.25);
        }
    }
    is_equal(dropped > 1900 && dropped < 2100, true); // 2,000 are expected, and the standard deviation is 40

    // Each call drops others, but the same gen drops the same ones
    std::mt19937 same_gen = gen;
    const auto z = dropout(x, 0.2, gen);
    is_equal(z, dropout(x, 0.2, same_gen));
    is_equal(gen == same_gen, true);
    is_equal(std::ranges::equal(y, z), false);

    is_equal(dropout(x, 1, gen), Tensor<double>::zeros({101, 99}));
    is_equal(dropout(x, 0, gen).node() == x.node(), true);
    is_equal(dropout(Tensor<float>({0, 3}), 0.5, gen).size(), size_t{0});
    throws_exception(std::invalid_argument, dropout(x, -0.1, gen));
    throws_exception(std::invalid_argument, dropout(x, 1.1, gen));
    throws_exception(std::invalid_argument, dropout(x, std::nan(""), gen));

    // The layer does nothing after training, also as a part of another one
    Sequential model{Linear<double>(99, 2, gen), Dropout(0.5, gen)};
    is_equal(std::ranges::contains(model(x), 0.0), true);
    model.eval();
    is_equal(std::ranges::contains(model(x), 0.0), false);
}

void test_one_hot() {
    const Tensor<size_t> index({2, 2}, {2, 0, 1, 1});
    is_equal(one_hot<float>(index, 3), Tensor<float>({2, 2, 3}, {0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0}));
    is_equal(one_hot<float>(index.transpose(0, 1), 3), Tensor<float>({2, 2, 3}, {0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0}));
    throws_exception(std::out_of_range, one_hot<float>(index, 2));
}

void test_batch_norm() {
    BatchNorm<double> norm(2, 0.1, 0);
    norm.weight = Tensor<double>({2}, {1, 10});
    norm.bias = Tensor<double>({2}, {0, 5});

    // Means 2 and 10, and variances 1 and 4, or 2 and 8 with the correction for few samples
    const Tensor<double> x({2, 2}, {1, 8, 3, 12});
    is_close(norm(x), Tensor<double>({2, 2}, {-1, -5, 1, 15}));
    is_close(norm.running_mean, Tensor<double>({2}, {0.2, 1}));
    is_close(norm.running_variance, Tensor<double>({2}, {1.1, 1.7}));

    // Afterwards, a row has the same result in every batch, and changes nothing
    norm.eval();
    const auto row = x.slice({{0, 1}});
    is_close(norm(row), norm(x).slice({{0, 1}}));
    is_close(norm(row), Tensor<double>({1, 2}, {0.8 / std::sqrt(1.1), 70 / std::sqrt(1.7) + 5}));
    is_close(norm.running_mean, Tensor<double>({2}, {0.2, 1}));

    norm.train();
    throws_exception(std::invalid_argument, norm(row));
    throws_exception(std::invalid_argument, norm(Tensor<double>({4, 3})));
}

void test_batch_norm_gradient() {
    std::mt19937 gen(1);
    BatchNorm<double> norm(3);
    const auto x = Tensor<double>::randn({4, 3}, gen);
    const auto scale = Tensor<double>::randn({4, 3}, gen); // Otherwise the sum doesn't depend on x
    for (const bool training : {true, false}) {
        const auto loss = [&]() {
            norm.train(training);
            return (norm(x) * scale).sum();
        };
        // The averages change with each call, so use the same ones for all calls
        const auto mean = norm.running_mean.copy();
        const auto variance = norm.running_variance.copy();
        const auto reset = [&]() {
            norm.running_mean = mean.copy();
            norm.running_variance = variance.copy();
        };

        const auto root = loss();
        root.zero_grad();
        root.backward();

        for (auto &parameter : std::vector{x, norm.weight, norm.bias}) {
            no_grad ng_;
            const double step = 1e-5;
            Tensor<double> expected(parameter.extents());
            for (auto [p, expected_i] : zip(parameter, expected)) {
                const double saved = p;
                p = saved + step;
                reset();
                const double loss_hi = loss().item();
                p = saved - step;
                reset();
                const double loss_lo = loss().item();
                p = saved;
                expected_i = (loss_hi - loss_lo) / (2 * step);
            }
            is_close(parameter.grad(), expected);
        }
    }
}

struct Everything : Module {
    Tensor<float> tensor{extent_type{1}};
    Tensor<float> not_a_member{extent_type{1}};
    std::vector<BatchNorm<float>> norms = {BatchNorm<float>(2), BatchNorm<float>(3)};
    Linear<float> without_bias;
    Sequential<Linear<float>, Sequential<BatchNorm<float>, Tanh>> layers;

    explicit Everything(std::mt19937 &gen)
        : without_bias(4, 5, gen, 1, Bias::False),
          layers{Linear<float>(6, 7, gen), Sequential{BatchNorm<float>(7), Tanh{}}} {}

    auto members(this auto &self) {
        return std::tuple{named("tensor", self.tensor), named("norms", self.norms),
                          named("without_bias", self.without_bias), named("layers", self.layers)};
    }
};

struct MixedTypes : Module {
    Tensor<float> a{extent_type{1}};
    Tensor<double> b{extent_type{2}};

    auto members(this auto &self) { return std::tuple{named("a", self.a), named("b", self.b)}; }
};

void test_module() {
    std::mt19937 gen(1);
    Everything model(gen);

    std::vector<extent_type> extents;
    for (const auto &parameter : model.parameters()) {
        extents.push_back(parameter.extents());
    }
    const std::vector<extent_type> expected = {{1}, {2}, {2}, {3}, {3}, {4, 5}, {6, 7}, {7}, {7}, {7}};
    is_equal(extents == expected, true);

    // The names of all tensors, also of those that aren't trained
    std::vector<std::string> names;
    std::vector<std::string> not_trained_names;
    model.for_each_tensor([&]<typename T, bool Trained>(const Member<T, Trained> &member) {
        names.push_back(member.name);
        if (!Trained) {
            not_trained_names.push_back(member.name);
        }
    });
    const std::vector<std::string> expected_names = {"tensor",
                                                     "norms.0.weight",
                                                     "norms.0.bias",
                                                     "norms.0.running_mean",
                                                     "norms.0.running_variance",
                                                     "norms.1.weight",
                                                     "norms.1.bias",
                                                     "norms.1.running_mean",
                                                     "norms.1.running_variance",
                                                     "without_bias.weight",
                                                     "layers.0.weight",
                                                     "layers.0.bias",
                                                     "layers.1.0.weight",
                                                     "layers.1.0.bias",
                                                     "layers.1.0.running_mean",
                                                     "layers.1.0.running_variance"};
    is_equal(names == expected_names, true);
    const std::vector<std::string> expected_not_trained = {"norms.0.running_mean",    "norms.0.running_variance",
                                                           "norms.1.running_mean",    "norms.1.running_variance",
                                                           "layers.1.0.running_mean", "layers.1.0.running_variance"};
    is_equal(not_trained_names == expected_not_trained, true);

    // They are the tensors of the model, and not copies
    is_equal(model.parameters().front().node() == model.tensor.node(), true);
    is_equal(std::as_const(model).parameters().size(), expected.size());

    const auto &inner_norm = std::get<0>(std::get<1>(model.layers.layers).layers);
    model.eval();
    is_equal(model.training || model.norms[1].training || inner_norm.training, false);
    model.train();
    is_equal(model.training && model.norms[1].training && inner_norm.training, true);

    size_t size = 0;
    MixedTypes{}.for_each_parameter([&size](const auto &parameter) { size += parameter.size(); });
    is_equal(size, size_t{3});
}

void test_sequential() {
    std::mt19937 gen(1);
    std::mt19937 same_gen(1);
    const Linear<double> first(2, 3, same_gen);
    const Linear<double> second(3, 4, same_gen);

    const Sequential layers{Linear<double>(2, 3, gen), Tanh{}, Linear<double>(3, 4, gen)};
    const auto x = Tensor<double>::randn({5, 2}, gen);
    is_equal(layers(x), second(first(x).tanh()));

    // The first layer can have another type as its input
    const Sequential with_tokens{Embedding<double>(9, 2, gen), Tanh{}};
    const extent_type expected = {3, 4, 2};
    is_equal(with_tokens(Tensor<size_t>({3, 4})).extents(), expected);
}

void test_graph() {
    Tensor<float> x({2, 3});
    x.label() = "x";
    const auto y = x.view({3, 2});
    auto z = y * y;
    z.label() = "z";
    const std::string expected = R"(digraph G {
rankdir=TB;
t0 [label="{z | [3,2]}", shape=record];
op0 [label="*"];
op0 -> t0;
t1 -> op0;
t1 -> op0;
t1 [label="{ | [3,2]}", shape=record];
op1 [label="view"];
op1 -> t1;
t2 -> op1;
t2 [label="{x | [2,3]}", shape=record];
}
)";
    is_equal(to_dot(z, "TB"), expected);
}

/**
 * @brief RmsNorm, and layers with numbers that exist already
 */
void test_given_weights() {
    const RmsNorm<float> norm(Tensor<float>({2}, {1, 10}), 1);
    is_close(norm(Tensor<float>({2, 2}, {1, 7, 0, 0})),
             Tensor<float>({2, 2}, {1 / std::sqrt(26.f), 70 / std::sqrt(26.f), 0, 0}));
    is_equal(norm.parameters().size(), 1);

    const Tensor<float> weight({2, 3}, {1, 2, 3, 4, 5, 6});
    const Linear<float> layer(weight.mT());
    is_equal(layer(Tensor<float>({1, 3}, {1, 0, -1})), Tensor<float>({1, 2}, {-2, -2}));
    is_equal(layer.parameters().size(), 1);
    is_equal(Embedding<float>(weight)(Tensor<size_t>({1}, {1})), Tensor<float>({1, 3}, {4, 5, 6}));
}

/**
 * @brief A model gets the parameters of another one, also with another element type
 */
void test_copy_parameters() {
    std::mt19937 gen(1);
    const Everything from(gen);
    const Everything to(gen);
    to.copy_parameters(from);
    const auto expected = from.parameters();
    const auto actual = to.parameters();
    for (size_t i = 0; i < expected.size(); ++i) {
        is_equal(actual[i].copy(), expected[i]);
        is_equal(actual[i].node() != expected[i].node(), true);
    }

    const Linear<float> layer(4, 3, gen);
    const Linear<double> in_double(4, 3, gen);
    in_double.copy_parameters(layer);
    is_equal(in_double.weight.copy(), layer.weight.to<double>());

    throws_exception(std::invalid_argument, to.copy_parameters(layer)); // Fewer parameters
    const Linear<float> wider(5, 3, gen);
    throws_exception(std::invalid_argument, wider.copy_parameters(layer)); // Other extents
}

void test_max_pool2d() {
    std::mt19937 gen(3);
    const auto x = Tensor<float>::randn({2, 3, 7, 5}, gen);
    for (const size_t size : {1, 2, 3}) { // What is left of 7 rows and 5 columns isn't used
        const auto pooled = max_pool2d(x, size);
        is_equal(pooled.extents(), extent_type({2, 3, 7 / size, 5 / size}));
        for (size_t row = 0; row < 7 / size; ++row) {
            for (size_t col = 0; col < 5 / size; ++col) {
                const Dims<Range> square = {
                    {1, 2}, {2, 3}, {row * size, (row + 1) * size}, {col * size, (col + 1) * size}};
                is_equal(pooled.at(1, 2, row, col), std::ranges::max(x.slice(square)));
            }
        }
    }

    // Only the largest number of each square gets a gradient
    const Tensor<float> image({1, 1, 2, 4}, {1, 5, 0, -1, 2, 3, -2, -3});
    max_pool2d(image, 2).backward(Tensor<float>({1, 1, 1, 2}, {10, 20}));
    is_equal(image.grad(), Tensor<float>({1, 1, 2, 4}, {0, 10, 20, 0, 0, 0, 0, 0}));
    throws_exception(std::invalid_argument, max_pool2d(image, 0));
    throws_exception(std::invalid_argument, max_pool2d(image.select(0, 0), 2));
}

int main(int, char **argv) {
    test_random();
#ifdef __STDCPP_FLOAT16_T__
    test_random_16_bit();
#endif
    test_philox();
    test_dropout();
    test_one_hot();
    test_module();
    test_given_weights();
    test_copy_parameters();
    test_sequential();
    test_max_pool2d();
    test_batch_norm();
    test_batch_norm_gradient();
    test_graph();

    return report_results(argv[0]);
}
