/**
 * @brief Tests of the graph that tensors form, and of the gradients of all operations on tensors
 */
#include <cmath>
#include <functional>
#include <limits>
#include <random>
#include <source_location>
#include <stdfloat>
#include <vector>

#include <lofi/tensor.hpp>
#include <lofi/test_helper.hpp>

// Central differences are too noisy in single precision
using value_type = double;
using Ten = Tensor<value_type>;

static std::mt19937 gen(42);

Ten uniform(const extent_type &extents, value_type low, value_type high) {
    Ten out(extents);
    std::uniform_real_distribution<value_type> dist(low, high);
    for (auto &x : out) {
        x = dist(gen);
    }
    return out;
}

// Positive and away from zero, so that the values also work for log() and as divisors
Ten input(const extent_type &extents) { return uniform(extents, 0.5, 2.0); }

// 0, 1, 2, ...
Ten arange(const extent_type &extents) {
    Ten out(extents);
    value_type value = 0;
    for (auto &x : out) {
        x = value++;
    }
    return out;
}

static bool retain_views = false;

/**
 * @brief Marks the views in a test. check_gradient() runs each test with views that share their
 *        gradients, and again with views that have their own. Both must give the same result.
 */
Ten view_of(Ten view) {
    if (retain_views) {
        view.retain_grad();
    }
    return view;
}

/**
 * @brief Check the gradients of loss = sum(weights * func()) with respect to params
 *
 * The weights are random, so that an operation which ignores the gradient of its output fails.
 * The gradients of params don't start at zero, so that an operation which overwrites a gradient
 * instead of adding to it also fails.
 */
void check_gradient(const std::vector<Ten> &params, const std::function<Ten()> &func,
                    const std::source_location loc = std::source_location::current()) {
    const value_type initial_grad = 0.5;
    const value_type step = 1e-5;

    const auto weights = uniform(func().extents(), -1.0, 1.0);

    const auto loss = [&]() {
        no_grad ng_;
        const auto y = func();
        value_type sum = 0;
        for (const auto [y_i, w_i] : zip(y, weights)) {
            sum += y_i * w_i;
        }
        return sum;
    };

    for (const bool retain : {false, true}) {
        retain_views = retain;
        for (const auto &param : params) {
            param.grad().fill_value(initial_grad);
        }
        func().backward(weights);
        retain_views = false;

        for (const auto &param : params) {
            Ten expected(param.extents());
            for (auto [x, expected_i] : zip(param, expected)) {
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
}

void test_views() {
    auto a = input({4, 3});
    auto b = input({2, 3, 4});

    check_gradient({a}, [&]() { return a; });
    check_gradient({a}, [&]() { return view_of(a.slice({{1, 3}, {0, 2}})); });
    check_gradient({a}, [&]() { return view_of(a.select(0, 2)); });
    check_gradient({a}, [&]() { return view_of(a.select(1, 2)); });
    check_gradient({a}, [&]() { return view_of(a.view({2, 6})); });
    check_gradient({a}, [&]() { return view_of(a.transpose(0, 1)); });
    check_gradient({a}, [&]() { return view_of(a.view({4, 1, 3}).squeeze()); });

    // The gradient of a repeated element is the sum over all of its copies
    check_gradient({a}, [&]() { return view_of(a.broadcast({5, 4, 3})); });
    check_gradient({a}, [&]() { return view_of(a.view({4, 1, 3}).broadcast({4, 2, 3})); });

    // Views of views
    check_gradient({b}, [&]() {
        auto part = view_of(b.slice({{0, 2}, {1, 3}}));
        auto swapped = view_of(part.transpose(1, 2));
        auto split = view_of(swapped.view({2, 2, 2, 2}));
        return view_of(split.select(2, 1));
    });
    check_gradient({b}, [&]() {
        auto row = view_of(b.slice({{1, 2}, {2, 3}}));
        auto repeated = view_of(row.broadcast({3, 2, 4}));
        return view_of(repeated.transpose(0, 2));
    });
}

void test_view_gradients() {
    auto x = arange({4});

    // The gradient of a view that shares it is an error, and not the gradient of x
    auto shared = x.slice({{1, 3}});
    throws_exception(std::logic_error, shared.grad());

    auto retained = x.slice({{1, 3}});
    retained.retain_grad();
    retained.backward(Ten::ones({2}));
    is_close(retained.grad(), Ten::ones({2}));
    is_equal(x.grad(), std::vector<value_type>({0, 1, 1, 0}));

    // Views of a view use its gradient, so it can't be replaced anymore
    auto parent = x.slice({{0, 3}});
    auto child = parent.slice({{0, 1}});
    throws_exception(std::logic_error, parent.retain_grad());

    // Doesn't change which views are possible
    check_gradient({x}, [&]() { return view_of(view_of(x.view({2, 2}).transpose(0, 1)).transpose(0, 1)).view({4}); });

    // Each copy of a repeated element has its own gradient
    auto repeated = x.slice({{0, 1}}).broadcast({3});
    repeated.retain_grad();
    repeated.backward(arange({3}));
    is_equal(repeated.grad(), std::vector<value_type>({0, 1, 2}));

    // Printing also makes views, but not in the graph
    auto printed = x.view({2, 2});
    std::stringstream ss;
    ss << printed;
    printed.retain_grad();
    is_equal(printed.grad().size(), 4);

    // Not needed for other tensors, and then without effect
    x.zero_grad();
    x.retain_grad();
    is_close(x.grad(), Ten::zeros({4}));
}

void test_no_grad() {
    auto x = arange({4});
    Ten view;
    {
        no_grad ng_;
        view = x.slice({{0, 2}});
    }

    // Has the elements of x, but isn't connected to it in the graph
    is_equal(view, std::vector<value_type>({0, 1}));
    is_equal(view.node()->prev.size(), 0);
    view.backward(Ten::ones({2}));
    is_close(view.grad(), Ten::ones({2}));
    is_close(x.grad(), Ten::zeros({4}));
}

void test_backward_arguments() {
    auto x = arange({4});
    throws_exception(std::invalid_argument, x.backward());
    throws_exception(std::invalid_argument, x.backward(Ten::ones({2, 2})));

    // One element, with any number of dimensions
    x.slice({{1, 2}}).backward();
    x.select(0, 3).backward();
    is_equal(x.grad(), std::vector<value_type>({0, 1, 0, 1}));

    // The argument can be a gradient that backward() changes
    x.grad() = 1;
    x.slice({{1, 4}}).backward(x.grad().slice({{0, 3}}));
    is_equal(x.grad(), std::vector<value_type>({1, 2, 2, 2}));

    auto view = x.slice({{0, 2}});
    view.retain_grad();
    x.zero_grad();
    view.backward(Ten::ones({2}));
    view.backward(view.grad());
    is_equal(x.grad(), std::vector<value_type>({2, 2, 0, 0}));
}

void test_lifetime() {
    std::weak_ptr<Node> parent;
    Ten view;
    {
        auto x = arange({4});
        parent = x.node();
        view = x.slice({{1, 3}}).transpose(0, 0);
    }

    // The graph keeps x alive as long as the view exists, and no longer
    is_equal(parent.expired(), false);
    view.backward(Ten::ones({2}));
    is_equal((parent.lock()->grad->values<value_type, Device::CPU>()[2]), 1.0);
    view = Ten();
    is_equal(parent.expired(), true);

    // A very long graph must not overflow the stack when it is freed
    auto x = Ten::ones({1});
    for (size_t i = 0; i < 200000; ++i) {
        x = x.view({1});
    }
    x = Ten();
}

void test_copy() {
    auto a = input({2, 3, 4});

    check_gradient({a}, [&]() { return a.copy(); });
    check_gradient({a}, [&]() { return view_of(view_of(a.transpose(0, 2)).copy().view({4, 6})); });
    check_gradient({a}, [&]() { return view_of(a.select(1, 0)).broadcast({3, 2, 4}).copy(); });
}

void test_sums() {
    auto a = input({2, 3, 4});

    check_gradient({a}, [&]() { return a.sum(); });
    check_gradient({a}, [&]() { return a.mean(); });
    for (size_t axis = 0; axis < 3; ++axis) {
        for (const auto keepdim : {KeepDim::False, KeepDim::True}) {
            check_gradient({a}, [&]() { return a.sum(axis, keepdim); });
            check_gradient({a}, [&]() { return a.mean(axis, keepdim); });
        }
    }

    // Views, and a sum that is broadcast again
    check_gradient({a}, [&]() { return view_of(a.transpose(0, 2).slice({{1, 3}})).sum(1); });
    check_gradient({a}, [&]() { return view_of(a.select(1, 0).broadcast({3, 2, 4})).sum(0); });
    check_gradient({a}, [&]() { return a / a.sum(2, KeepDim::True); });
}

void test_select_with_indexes() {
    auto a = input({3, 4});
    auto b = input({3, 2, 2});

    // Some rows and elements are selected more than once, and some never
    const Tensor<size_t> rows({2, 3}, {0, 2, 2, 0, 0, 2});
    check_gradient({a}, [&]() { return a[rows]; });
    check_gradient({b}, [&]() { return b[rows]; });
    check_gradient({a}, [&]() { return view_of(a.transpose(0, 1))[rows]; });
    check_gradient({a}, [&]() { return view_of(a.select(1, 2))[rows]; });

    const Tensor<size_t> columns({3, 2}, {3, 3, 0, 1, 2, 3});
    check_gradient({a}, [&]() { return a.gather(1, columns); });
    check_gradient({a}, [&]() { return view_of(a.transpose(0, 1)).gather(0, columns.transpose(0, 1)); });
    check_gradient({a}, [&]() { return view_of(a.slice({{0, 1}}).broadcast({3, 4})).gather(1, columns); });

    // backward() needs the indexes
    auto index = Tensor<size_t>({1}, {1});
    auto row = a[index];
    {
        no_grad ng_;
        index += 1;
    }
    throws_exception(std::runtime_error, row.backward(Ten::ones({1, 4})));
}

void test_max() {
    auto a = input({3, 4, 2});

    for (size_t axis = 0; axis < 3; ++axis) {
        check_gradient({a}, [&]() { return a.max(axis).values; });
        check_gradient({a}, [&]() { return a - a.max(axis, KeepDim::True).values; });
    }
    check_gradient({a}, [&]() { return view_of(a.transpose(0, 1).slice({{1, 3}})).max(1).values; });

    // Only the first one of equal elements gets the gradient
    auto b = Ten::ones({3});
    b.max(0).values.backward();
    is_equal(b.grad(), std::vector<value_type>({1, 0, 0}));
}

void test_matmul() {
    auto a = input({2, 3, 4});
    auto b = input({2, 4, 3});
    auto w = input({4, 2});

    check_gradient({a, b}, [&]() { return matmul(a, b); });
    check_gradient({a, w}, [&]() { return matmul(a, w); });
    check_gradient({b, w}, [&]() { return matmul(w.mT(), b); });
    check_gradient({a, b}, [&]() { return matmul(a.view({2, 1, 3, 4}), b); });
    check_gradient({a}, [&]() { return matmul(a.mT(), a); });

    // The same matrix for a whole batch: transposed, and a batch with gaps
    check_gradient({a}, [&]() { return matmul(a, view_of(a.select(0, 0).mT())); });
    check_gradient({a, w}, [&]() { return matmul(view_of(a.slice({{0, 2}, {0, 2}})), w); });
    check_gradient({a, w}, [&]() { return matmul(view_of(a.slice({{0, 2}, {0, 3}, {1, 3}})), w.slice({{0, 2}})); });

    // Views, whose gradients are parts of another gradient or transposed
    check_gradient({a}, [&]() { return matmul(view_of(a.mT()), view_of(a.slice({{1, 2}}))); });
    check_gradient({a, b}, [&]() {
        return matmul(view_of(a.slice({{0, 2}, {1, 3}, {0, 2}})), view_of(b.slice({{0, 2}, {2, 4}})));
    });
    check_gradient({w}, [&]() { return matmul(view_of(w.select(0, 1).view({1, 2})), view_of(w.mT())); });
    check_gradient({w}, [&]() { return matmul(view_of(w.broadcast({3, 4, 2})), w.slice({{0, 2}})); });

    // BLAS can read the elements of this view, but if it has its own gradient, not that one
    auto c = input({2, 3, 1});
    check_gradient(
        {c, b}, [&]() { return matmul(view_of(c.broadcast({2, 3, 4})).select(2, 0), view_of(c.select(2, 0)).mT()); });

    // With an addition, also if one tensor is used twice
    auto bias = input({3});
    auto s = input({3, 3});
    check_gradient({a, b, bias}, [&]() { return matmul_add(a, b, bias); });
    check_gradient({a, b, s}, [&]() { return matmul_add(view_of(b.mT()), view_of(a.mT()), view_of(s.mT())); });
    check_gradient({s}, [&]() { return matmul_add(s, s, s); });

    // The gradient that backward() adds to is also one of the matrices
    auto v = input({2, 2});
    v.grad() = 3;
    const auto before = v.grad().copy();
    matmul(v, v.grad()).backward(Ten::ones({2, 2}));
    is_close(v.grad(), before + matmul(Ten::ones({2, 2}), before.mT()));
}

void test_softmax() {
    auto a = input({3, 4, 2});
    auto logits = input({3, 5});

    for (size_t axis = 0; axis < 3; ++axis) {
        check_gradient({a}, [&]() { return a.softmax(axis); });
        check_gradient({a}, [&]() { return a.log_softmax(axis); });
    }
    check_gradient({a}, [&]() { return view_of(a.mT()).softmax(2); });

    const Tensor<size_t> labels({3}, {4, 0, 4});
    check_gradient({logits}, [&]() { return cross_entropy(logits, labels); });
    check_gradient({logits}, [&]() { return cross_entropy(logits * 3, labels) * 2; });

    // Masked elements have no gradient, and don't make the others NaN
    const value_type inf = std::numeric_limits<value_type>::infinity();
    const Ten mask({3}, {0, 0, -inf});
    auto x = input({3});
    (x + mask).softmax(0).backward(Ten({3}, {1, 0, 0}));
    is_equal(x.grad().at(2), 0.0);
    is_close(x.grad().at(0), -x.grad().at(1));
}

void test_standardize() {
    auto x = input({5, 3});
    auto gamma = input({3});
    auto beta = input({3});

    // Batch norm and layer norm
    check_gradient({x, gamma, beta}, [&]() { return gamma * x.standardize(0, 1e-5).values + beta; });
    check_gradient({x, gamma, beta}, [&]() { return gamma * x.standardize(1, 1e-5).values + beta; });
    check_gradient({x}, [&]() { return view_of(x.mT()).standardize(0, 0.5).values; });

    // backward() needs the standard deviation
    auto [values, mean, stddev] = x.standardize(0, 1e-5);
    {
        no_grad ng_;
        stddev += 1;
    }
    throws_exception(std::runtime_error, values.backward(Ten::ones({5, 3})));
}

void test_conv2d() {
    auto x = input({3, 2, 5, 4});
    auto weight = input({2, 2, 3, 2});

    check_gradient({x, weight}, [&]() { return conv2d(x, weight); });
    check_gradient({x, weight}, [&]() { return conv2d(x.slice({{1, 3}}), weight.slice({{1, 2}})); });
    check_gradient({x, weight}, [&]() { return conv2d(x.transpose(2, 3).copy(), view_of(weight)); });
    check_gradient({x}, [&]() { return conv2d(x, x.slice({{1, 2}})); }); // Each gets a part of the gradient
}

void test_functions() {
    auto a = input({4, 3});

    check_gradient({a}, [&]() { return a.exp(); });
    check_gradient({a}, [&]() { return a.log(); });
    check_gradient({a}, [&]() { return a.tanh(); });
    check_gradient({a}, [&]() { return a.erf(); });
    check_gradient({a}, [&]() { return view_of((a - 1).mT()).erf(); });
    check_gradient({a}, [&]() { return relu(view_of((a - 1).mT())); });
    check_gradient({a}, [&]() { return gelu(view_of((a - 1).mT())); });
    check_gradient({a}, [&]() { return silu(view_of((a - 1).mT())); });
    check_gradient({a}, [&]() {
        std::mt19937 same_gen(3); // Each call has to drop the same elements
        return dropout(view_of(a.mT()), 0.4, same_gen);
    });
    const auto angles = input({3, 2});
    const auto cos = elementwise([](const value_type x) { return std::cos(x); }, angles);
    const auto sin = elementwise([](const value_type x) { return std::sin(x); }, angles);
    check_gradient({a}, [&]() { return rotate(view_of(a.mT()), cos, sin); });
    const auto weight = input({4});
    check_gradient({a, weight}, [&]() { return rms_norm(view_of((a - 1).mT()), view_of(weight), 0.1); });
    check_gradient({a}, [&]() { return a.pow(3); });
    check_gradient({a}, [&]() { return a.pow(-1); });
    check_gradient({a}, [&]() { return -a; });

    // Large tensors use several threads
    auto large = input({40, 30});
    check_gradient({large}, [&]() { return gelu(large - 1); });
    for (const auto &y : {large, large.transpose(0, 1)}) {
        const auto exp = y.exp();
        is_equal(exp.slice({{0, 10}}), y.slice({{0, 10}}).exp());
        is_equal(exp.slice({{20, 30}}), y.slice({{20, 30}}).exp());
    }

    // The result is always 1, also for x = 0
    auto x = arange({3});
    x.pow(0).backward(Ten::ones({3}));
    is_equal(x.grad(), std::vector<value_type>({0, 0, 0}));
}

void test_scalars() {
    auto a = input({4, 3});

    check_gradient({a}, [&]() { return a + 3; });
    check_gradient({a}, [&]() { return a - 3; });
    check_gradient({a}, [&]() { return a * 3; });
    check_gradient({a}, [&]() { return a / 3; });
    check_gradient({a}, [&]() { return 3 + a; });
    check_gradient({a}, [&]() { return 3 - a; });
    check_gradient({a}, [&]() { return 3 * a; });
    check_gradient({a}, [&]() { return 3 / a; });
}

void test_binary() {
    auto a = input({3, 4, 5});

    // The same extents, and all kinds of broadcasting
    for (const extent_type &extents :
         std::vector<extent_type>{{3, 4, 5}, {5}, {4, 1}, {3, 1, 1}, {3, 1, 5}, {1}, {2, 1, 1, 1}, {}}) {
        auto b = input(extents);
        check_gradient({a, b}, [&]() { return a + b; });
        check_gradient({a, b}, [&]() { return a - b; });
        check_gradient({a, b}, [&]() { return a * b; });
        check_gradient({a, b}, [&]() { return a / b; });
        check_gradient({a, b}, [&]() { return b - a; });
        check_gradient({a, b}, [&]() { return b / a; });
    }

    // Both sides are broadcast
    auto row = input({1, 5});
    auto col = input({4, 1});
    check_gradient({row, col}, [&]() { return row * col; });

    // The same tensor on both sides
    check_gradient({a}, [&]() { return a + a; });
    check_gradient({a}, [&]() { return a * a; });
    check_gradient({a}, [&]() { return a / a; });

    // The square of these divisors is 0 or infinite
    for (const value_type value : {1e-200, 1e200}) {
        auto x = Ten::ones({1}) * value;
        auto y = Ten::ones({1}) * value;
        (x / y).backward();
        is_equal(y.grad().item() * value, -1.0);
    }
}

/**
 * @brief Causal self-attention with several heads, which uses most operations together
 */
void test_attention() {
    const size_t batch = 2, tokens = 3, heads = 2, channels = 4;
    const size_t head_size = channels / heads;

    auto x = input({batch, tokens, channels});
    auto w = input({channels, 3 * channels});
    auto w_out = input({channels, channels});

    // A token must not use the ones after it
    Ten mask({tokens, tokens});
    for (size_t i = 0; i < tokens; ++i) {
        mask.slice({{i, i + 1}, {i + 1, tokens}}) = -std::numeric_limits<value_type>::infinity();
    }

    const auto attention = [&]() {
        const auto h = matmul(x, w);
        const auto part = [&](const size_t i) {
            return view_of(h.slice({{0, batch}, {0, tokens}, {i * channels, (i + 1) * channels}}))
                .view({batch, tokens, heads, head_size})
                .transpose(1, 2);
        };
        const auto q = part(0), k = part(1), v = part(2);
        const auto scores = matmul(q, k.mT()) / std::sqrt(static_cast<value_type>(head_size));
        const auto y = matmul((scores + mask).softmax(3), v);
        return matmul(y.transpose(1, 2).copy().view({batch, tokens, channels}), w_out);
    };
    check_gradient({x, w, w_out}, attention);

    // The first token doesn't depend on the others
    const auto y = attention();
    y.zero_grad();
    y.select(1, 0).copy().backward(Ten::ones({batch, channels}));
    is_equal(x.grad().slice({{0, batch}, {1, tokens}}), Ten::zeros({batch, tokens - 1, channels}));
}

void test_math_with_views() {
    auto a = input({4, 6});
    auto b = input({3, 4});

    check_gradient({a, b}, [&]() { return view_of(a.slice({{0, 4}, {1, 4}})) * view_of(b.transpose(0, 1)); });
    check_gradient({a}, [&]() { return view_of(a.select(0, 1)) * view_of(a.select(0, 3)); });

    // Overlapping views
    check_gradient({a}, [&]() { return view_of(a.slice({{0, 3}})) * view_of(a.slice({{1, 4}})); });

    // A view of a result, and a result of that view
    check_gradient({a, b}, [&]() {
        auto x = view_of(a.view({2, 3, 4})) * b;
        auto y = view_of(x.transpose(0, 2)).tanh();
        return view_of(y.select(1, 1)) + view_of(x.slice({{0, 1}, {0, 1}, {0, 2}}).view({2}));
    });

    // Views of the same tensor in two operations. The middle element is in both.
    auto x = arange({3}) + 1;
    auto v = x.slice({{0, 2}});
    auto w = x.slice({{1, 3}});
    v.retain_grad();
    w.retain_grad();
    (v * v + w * 5).backward(Ten::ones({2}));
    is_equal(v.grad(), std::vector<value_type>({2, 4}));
    is_equal(w.grad(), std::vector<value_type>({5, 5}));
    is_equal(x.grad(), std::vector<value_type>({2, 9, 5}));
}

void test_graph() {
    auto x = input({2, 3});
    auto y = input({2, 3});

    // Paths of different lengths, like a residual connection
    check_gradient({x, y}, [&]() {
        auto h = x * y;
        return h + (h * 2).tanh() * h;
    });

    // A result that isn't used
    check_gradient({x}, [&]() {
        auto h = x * x;
        auto unused = h * 5;
        return h * 2;
    });

    // Tensors that weren't computed add up their gradients, and results start again
    auto b = Ten::ones({1});
    auto h = b * 3;
    auto out = h * 2;
    out.backward();
    out.backward();
    is_equal(b.grad().item(), 12.0);
    is_equal(h.grad().item(), 2.0);
    out.zero_grad();
    is_equal(b.grad().item(), 0.0);

    // Everything is freed with the last result
    std::vector<std::weak_ptr<Node>> nodes;
    {
        auto c = x.exp();
        auto d = c * y + c.slice({{0, 1}});
        auto e = d.transpose(0, 1) / 2;
        nodes = {c.node(), d.node(), e.node()};
        e.backward(Ten::ones({3, 2}));
    }
    for (const auto &node : nodes) {
        is_equal(node.expired(), true);
    }
}

void test_changed_values() {
    auto x = input({3});
    auto y = input({3});

    const auto backward_after_change = [&](const auto &func) {
        auto h = x * 1;
        auto out = func(h);
        {
            no_grad ng_;
            h += 1;
        }
        out.backward(Ten::ones(out.extents()));
    };

    // The gradient would be computed with the wrong values
    throws_exception(std::runtime_error, backward_after_change([&](auto &h) { return h * y; }));
    throws_exception(std::runtime_error, backward_after_change([&](auto &h) { return h.log(); }));
    throws_exception(std::runtime_error, backward_after_change([&](auto &h) { return y / h.slice({{0, 1}}); }));

    // These don't need the values
    x.zero_grad();
    backward_after_change([&](auto &h) { return h + y; });
    backward_after_change([&](auto &h) { return h.exp() * 0 + h * 2; });
    is_equal(x.grad(), std::vector<value_type>({3, 3, 3}));

    // exp() uses its result, so that can't change
    auto e = x.exp();
    {
        no_grad ng_;
        e = 1;
    }
    throws_exception(std::runtime_error, e.backward(Ten::ones({3})));

    // The gradient of x would be wrong, because the graph doesn't know that e was filled
    throws_exception(std::logic_error, e = 1);
    throws_exception(std::logic_error, e.slice({{0, 1}}) = 1);

    // Gradients can also be used as values, and then backward() and zero_grad() change them
    x.grad() = 3;
    auto z = x * x.grad();
    z.backward(Ten::ones({3}));
    is_equal(x.grad(), std::vector<value_type>({6, 6, 6}));
    throws_exception(std::runtime_error, z.backward(Ten::ones({3})));
    z = y * x.grad();
    x.zero_grad();
    throws_exception(std::runtime_error, z.backward(Ten::ones({3})));

    // Typical for training: change the weights after backward()
    auto w = input({3});
    for (size_t i = 0; i < 2; ++i) {
        auto loss = (w * x).slice({{0, 1}});
        loss.zero_grad();
        loss.backward();
        no_grad ng_;
        const auto expected = w - 0.1 * w.grad();
        w -= 0.1 * w.grad();
        is_equal(w, expected);
    }
}

/**
 * @brief A graph can contain tensors with different element types
 */
void test_conversions() {
    // Each input gets a gradient of its own type. These numbers have no rounding errors.
    const Ten x({2, 2}, {1.5, -2, 0.25, 4});
    const Tensor<float> w({2}, {3, -0.5});
    const auto weights = Ten({2, 2}, {1, 2, 3, 4});
    const auto out = view_of(x.transpose(0, 1)).to<float>() * w;
    const auto y = out.to<value_type>();
    y.backward(weights);
    is_equal(y, Ten({2, 2}, {4.5, -0.125, -6, -2}));
    is_equal(x.grad(), Ten({2, 2}, {3, 9, -1, -2}));
    is_equal(w.grad(), Tensor<float>({2}, {-4.5, 16.5}));
    y.zero_grad();
    is_equal(x.grad(), Ten::zeros({2, 2}));
    is_equal(w.grad(), Tensor<float>::zeros({2}));

    // The same type is the same tensor, and inside of no_grad there is no graph
    is_equal(x.to<value_type>().node() == x.node(), true);
    {
        no_grad ng_;
        is_equal(x.to<float>().node()->prev.size(), 0);
    }

    // Integers are rounded towards 0, and have no gradient
    is_equal(x.to<int>(), Tensor<int>({2, 2}, {1, -2, 0, 4}));
    const auto from_integers = x.to<int>().to<value_type>() * 2;
    from_integers.backward(weights);
    is_equal(x.grad(), Ten::zeros({2, 2}));

    // Values that a backward function needs are also checked if they have another type
    auto h = x.to<float>();
    const auto squares = (h * h).to<value_type>();
    {
        no_grad ng_;
        h += 1;
    }
    throws_exception(std::runtime_error, squares.backward(weights));

    // A long graph with changing types is freed without a stack overflow
    std::weak_ptr<Node> first;
    {
        auto z = Ten::ones({1}) * 2;
        first = z.node();
        for (size_t i = 0; i < 100000; ++i) {
            z = z.to<float>().to<value_type>();
        }
        z.backward();
        is_equal((first.lock()->grad->values<value_type, Device::CPU>()[0]), 1.0);
    }
    is_equal(first.expired(), true);

    // 1 + 2^-8 + 2^-17 is rounded up. If the second gradient was rounded before it is added, the result would be 1.
    const auto twice = Tensor<std::bfloat16_t>::zeros({1});
    twice.to<float>().backward(Tensor<float>::ones({1}));
    twice.to<float>().backward(Tensor<float>::ones({1}) * (0x1p-8f + 0x1p-17f));
    is_equal(twice.grad().to<float>(), Tensor<float>({1}, {1.0078125f}));
}

#ifdef __STDCPP_BFLOAT16_T__
/**
 * @brief Products of small integers are exact in BF16, so they and their gradients are the same as with float
 */
void test_matmul_bf16() {
    using std::bfloat16_t;
    const auto integers = [](const extent_type &extents) {
        return Tensor<size_t>::randint(0, 9, extents, gen).to<float>() - 4;
    };
    const auto check = [&](const extent_type &a_extents, const extent_type &b_extents, const auto &product) {
        const auto a = integers(a_extents);
        const auto b = integers(b_extents);
        const auto bias = integers({1});
        const Tensor<float> expected = product(a, b, bias);
        const auto weights = integers(expected.extents());
        expected.backward(weights);
        const std::array grads = {a.grad().copy(), b.grad().copy(), bias.grad().copy()};
        expected.zero_grad();

        const Tensor<float> actual = product(a.to<bfloat16_t>(), b.to<bfloat16_t>(), bias);
        actual.backward(weights);
        is_equal(actual.copy(), expected);
        // Gradients of the matrices are also in BF16, but not the one of the bias
        is_equal(a.grad(), grads[0].to<bfloat16_t>().to<float>());
        is_equal(b.grad(), grads[1].to<bfloat16_t>().to<float>());
        is_equal(bias.grad(), grads[2]);
    };
    const auto simple = [](const auto &a, const auto &b, const auto &) { return matmul(a, b); };
    const auto with_bias = [](const auto &a, const auto &b, const auto &bias) { return matmul_add(a, b, bias); };
    check({3, 4}, {4, 5}, simple);
    check({3, 4}, {4, 5}, with_bias);
    check({2, 3, 4}, {4, 5}, with_bias);
    check({4, 5}, {2, 3, 5, 4}, simple);
    check({2, 0}, {0, 3}, simple);
    check({5, 4}, {3, 5}, [](const auto &a, const auto &b, const auto &) { return matmul(a.mT(), b.mT()); });
    check({6, 7}, {8, 5}, [](const auto &a, const auto &b, const auto &bias) {
        return matmul_add(a.slice({{1, 4}, {2, 7}}), b.slice({{3, 8}, {0, 4}}), bias);
    });
}
#endif

/**
 * @brief Weights that stay float are trained with math in a type with 16 bits
 */
template <std::floating_point T>
void test_training_with_16_bits() {
    const auto x = Tensor<float>({4, 1}, {-1, 0, 1, 2}).to<T>();
    const auto expected = Tensor<float>({4, 1}, {-2.5, 0.5, 3.5, 6.5}).to<T>(); // 3 * x + 0.5
    Tensor<float> weight({1});
    Tensor<float> bias({1});
    for (size_t i = 0; i < 200; ++i) {
        const auto error = x * weight.to<T>() + bias.to<T>() - expected;
        const auto loss = (error * error).mean();
        loss.zero_grad();
        loss.backward();
        no_grad ng_;
        weight -= 0.1f * weight.grad();
        bias -= 0.1f * bias.grad();
    }
    is_equal(std::abs(weight.item() - 3) < 0.02f, true);
    is_equal(std::abs(bias.item() - 0.5f) < 0.02f, true);
}

int main(int argc, char **argv) {
    test_views();
    test_view_gradients();
    test_no_grad();
    test_backward_arguments();
    test_lifetime();
    test_copy();
    test_sums();
    test_select_with_indexes();
    test_max();
    test_matmul();
    test_softmax();
    test_standardize();
    test_functions();
    test_conv2d();
    test_scalars();
    test_binary();
    test_attention();
    test_math_with_views();
    test_graph();
    test_changed_values();
    test_conversions();
#ifdef __STDCPP_FLOAT16_T__
    test_training_with_16_bits<std::float16_t>();
#endif
#ifdef __STDCPP_BFLOAT16_T__
    test_matmul_bf16();
    test_training_with_16_bits<std::bfloat16_t>();
#endif

    return report_results(argv[0]);
}
