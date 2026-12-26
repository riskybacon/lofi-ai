/**
 * @brief Tests of the graph that tensors form, and of the gradients of all operations on tensors
 */
#include <functional>
#include <random>
#include <source_location>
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
}

void test_lifetime() {
    std::weak_ptr<Ten::node_type> parent;
    Ten view;
    {
        auto x = arange({4});
        parent = x.node();
        view = x.slice({{1, 3}}).transpose(0, 0);
    }

    // The graph keeps x alive as long as the view exists, and no longer
    is_equal(parent.expired(), false);
    view.backward(Ten::ones({2}));
    is_equal(parent.lock()->grad->values()[2], 1.0);
    view = Ten();
    is_equal(parent.expired(), true);
}

int main(int argc, char **argv) {
    test_views();
    test_view_gradients();
    test_no_grad();
    test_backward_arguments();
    test_lifetime();

    return report_results(argv[0]);
}
