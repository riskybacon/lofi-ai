#include <iostream>
#include <memory>

#include <lofi/tensor>
#include <lofi/test_helper.hpp>


// Fill a tensor with some values, must be deterministic between platforms
template <typename T> void fill_tensor(Tensor<T,Device::CPU> &tensor, const T offset = static_cast<T>(0)) {
    T val(offset);

    for (auto &t_i : tensor) {
        t_i = val;
        val += static_cast<T>(1);
    }
}

template <typename T, Device D>
void test_construct() {
    Tensor<T,D> a({3, 4, 5});
    is_equal(a.rank(), 3u);
    is_equal(a.size(), 3 * 4 * 5);
    is_equal(a.extents(), std::vector<size_t>({3, 4, 5}));
    is_equal(a.strides(), std::vector<ssize_t>({20, 5, 1}));
}

// x is broadcasted to z, but using a rvalue to a span, make sure
// the span is forwarded correctly
template <typename T, Device D> void test_broadcast() {
    Layout z_layout({2, 3, 4});
    Layout x_layout({2, 3, 1});

    const size_t z_size = z_layout.size();
    const size_t x_size = x_layout.size();

    T* z_data = new T[z_size];
    T* x_data = new T[x_size];
    Vector<T, D> z(z_layout, z_size, z_data);
    Vector<T, D> x(x_layout, x_size, x_data);

    auto x_bcast_layout = x_layout.broadcast(z_layout.extents());
    Vector<T, D> x_bcast(x_bcast_layout, x_size, x_data);

    is_equal(x_bcast.layout().rank(), 3);
    is_equal(x_bcast.layout().size(), 2 * 3 * 4);
    is_equal(x_bcast.layout().extents(), std::vector<size_t>({2, 3, 4}));
    is_equal(x_bcast.layout().strides(), std::vector<ssize_t>({3, 1, 0}));
    is_equal(x_bcast.layout().mod(), 6);

    delete [] z_data;
    delete [] x_data;
}

template <typename T, Device D> void test_touch_elements_once() {
    std::vector<std::tuple<std::vector<size_t>, array<size_t, MAX_RANK>>> tests = {
        {{20, 4, 8}, {1, 1, 1}},      // tensor extents, tile extents
        {{20, 4, 8}, {1, 2, 2}},      // tensor extents, tile extents
        {{20, 4, 8}, {1, 2, 3}},      // tensor extents, tile extents
        {{20, 4, 8}, {1, 3, 3}},      // tensor extents, tile extents
        {{20, 4, 8}, {1, 4, 1}},      // tensor extents, tile extents
        {{20, 4, 8}, {6, 1, 1}},      // tensor extents, tile extents
        {{2, 3, 4, 5}, {1, 1, 1, 1}}, // tensor extents, tile extents
        {{2, 3, 4, 5}, {2, 1, 1, 5}}, // tensor extents, tile extents
        {{100, 101}, {7, 8}},         // tensor extents, tile extents
        {{100, 101}, {500, 500}},     // tensor extents, tile extents
    };

    for (auto [extents, tile_extents] : tests) {
        auto x = Tensor<T, D>::zeros(extents);
        auto x_host = Tensor<T, Device::CPU>::empty_like(x);
        const auto x_expected = Tensor<T, Device::CPU>::ones_like(x);
        touch_elements_once(x.data(), tile_extents);
        copy(x_host, x);
        is_close(x_host.data(), x_expected.data());
    }
}

template <typename T, Device D> void touch_broadcast_elements() {
    std::vector<std::tuple<std::vector<size_t>, std::vector<size_t>, array<size_t, MAX_RANK>, size_t>> tests = {
        {{1, 4, 8}, {20, 4, 8}, {1, 1, 1}, 20}, // tensor extents, broadcast extents, tile extents, expected counts
        {{4, 8}, {20, 4, 8}, {1, 1, 1}, 20},
        {{4, 8, 1}, {4, 8, 17}, {3, 4, 5}, 17},
    };

    for (auto [extents, bcast_extents, tile_extents, expected_value] : tests) {
        auto x = Tensor<T, D>::zeros(extents);                   // src tensor on D
        auto x_host = Tensor<T, Device::CPU>::empty_like(x);     // src tensor on host
        auto x_expected = Tensor<T, Device::CPU>::empty_like(x); // expected tensor on host
        x_expected = expected_value;

        auto x_bcast = x.data().broadcast(bcast_extents);
        touch_elements_once(x_bcast, tile_extents);
        copy(x_host.data(), x.data());
        is_close(x_host.data(), x_expected.data());
    }
}

template <typename T, Device D> void test_add_scalar() {
    auto a_host = make_vector<T, Device::CPU>({2, 4, 4});
    fill_tensor(a_host);

    auto c_expected = make_vector<T, Device::CPU>(a_host.extents());
    const T scalar{93.456};

    // auto a = Tensor<T, D>::empty_like(a_host);
    // copy(a, a_host);

    // auto a_i = a_host.begin();
    // auto c_i = c_expected.begin();

    // for (; a_i != a_host.end(); ++a_i, ++c_i) {
    //     *c_i = *a_i + scalar;
    // }

    // auto c = a + scalar;

    // is_equal(c.rank(), a.rank());
    // is_equal(c.size(), a.size());
    // is_equal(c.extents(), a.extents());
    // is_equal(c.strides(), a.strides());

    // auto c_host = Tensor<T, Device::CPU>::empty_like(c);
    // copy(c_host, c);

    // is_close(c_host.ctx()->data, c_expected.ctx()->data);
}

template <typename T, Device D> void test_subtract_scalar() {
    Tensor<T, Device::CPU> a_host({2, 4, 4});
    fill_tensor(a_host);

    auto c_expected = Tensor<T, Device::CPU>::empty_like(a_host);
    const T scalar{7.432};

    auto a = Tensor<T, D>::empty_like(a_host);
    copy(a, a_host);

    auto &a_data = a_host.data();
    auto &c_data = c_expected.data();

    for (auto i : a_host.layout()) {
        c_data[i] = a_data[i] - scalar;
    }

    auto c = a - scalar;

    is_equal(c.rank(), a.rank());
    is_equal(c.size(), a.size());
    is_equal(c.extents(), a.extents());
    is_equal(c.strides(), a.strides());

    auto c_host = Tensor<T, Device::CPU>::empty_like(c);
    copy(c_host, c);

    is_close(c_host.data(), c_expected.data());
}

template <typename T, Device D> void test_multiply_scalar() {
    Tensor<T, Device::CPU> a_host({2, 4, 4});
    fill_tensor(a_host);

    auto c_expected = Tensor<T, Device::CPU>::empty_like(a_host);
    const T scalar{2.3};

    auto a = Tensor<T, D>::empty_like(a_host);
    copy(a, a_host);

    auto &a_data = a_host.data();
    auto &c_data = c_expected.data();

    for (auto i : a_host.layout()) {
        c_data[i] = a_data[i] * scalar;
    }

    auto c = a * scalar;

    is_equal(c.rank(), a.rank());
    is_equal(c.size(), a.size());
    is_equal(c.extents(), a.extents());
    is_equal(c.strides(), a.strides());

    auto c_host = Tensor<T, Device::CPU>::empty_like(c);
    copy(c_host, c);

    is_close(c_host.data(), c_expected.data());
}

template <typename T, Device D> void test_divide_scalar() {
    Tensor<T, Device::CPU> a_host({2, 4, 4});
    fill_tensor(a_host);

    auto c_expected = Tensor<T, Device::CPU>::empty_like(a_host);
    const T scalar{3.14159};

    auto a = Tensor<T, D>::empty_like(a_host);
    copy(a, a_host);

    auto &a_data = a_host.data();
    auto &c_data = c_expected.data();

    for (auto i : a_host.layout()) {
        c_data[i] = a_data[i] / scalar;
    }

    auto c = a / scalar;

    is_equal(c.rank(), a.rank());
    is_equal(c.size(), a.size());
    is_equal(c.extents(), a.extents());
    is_equal(c.strides(), a.strides());

    auto c_host = Tensor<T, Device::CPU>::empty_like(c);
    copy(c_host, c);

    is_close(c_host.data(), c_expected.data());
}

template <typename T, Device D>
void test_add_tensor() {
    Tensor<T, Device::CPU> a_host({10, 4, 30});
    auto b_host = Tensor<T, Device::CPU>::empty_like(a_host);
    auto c_expected = Tensor<T, Device::CPU>::empty_like(a_host);
    auto c_host = Tensor<T, Device::CPU>::empty_like(a_host);

    auto a = Tensor<T, D>::empty_like(a_host);
    auto b = Tensor<T, D>::empty_like(a_host);

    fill_tensor(a_host);
    fill_tensor(b_host);

    copy(a, a_host);
    copy(b, b_host);

    auto c = a + b;

    auto &a_data = a_host.data();
    auto &b_data = b_host.data();
    auto &c_data = c_expected.data();

    for (auto i : a_host.layout()) {
        c_data[i] = a_data[i] + b_data[i];
    }

    copy(c_host, c);

    is_close(c_host.data(), c_expected.data());
}

// template <typename T> void test_add_tensor() {
//     Tensor<T> a({10, 4, 30});
//     auto b = Tensor<T>::empty_like(a);
//     auto c = Tensor<T>::empty_like(a);
//     auto expected_c = Tensor<T>::empty_like(a);

//     fill_tensor(a);
//     fill_tensor(b);

//     for (auto [c_i, a_i, b_i] : zip(expected_c, a, b)) {
//         c_i = a_i + b_i;
//     }
//     add(c, a, b);
//     is_close(c, expected_c);

//     // f = d + e
//     Tensor<T> d({3, 4, 5});
//     fill_tensor(d);

//     auto e = Tensor<T>::ones({d.extents(2)});
//     fill_tensor(e);

//     auto f_extents = broadcast_extents(d.extents(), e.extents());
//     Tensor<T> f(f_extents);
//     auto f_expected = Tensor<T>::empty_like(f);

//     for (auto [f_outer, d_outer] : zip(f_expected.slices(), d.slices())) {
//         for (auto [f_inner, d_inner] : zip(f_outer.slices(), d_outer.slices())) {
//             for (auto [f_i, d_i, e_i] : zip(f_inner, d_inner, e)) {
//                 f_i = d_i + e_i;
//             }
//         }
//     }

//     add(f, d, e);
//     is_close(f, f_expected);

//     f.fill_value(static_cast<T>(0));
//     add(f, e, d);
//     is_close(f, f_expected);

//     f.fill_value(static_cast<T>(0));
//     add(f.view({12, 5}), d.view({12, 5}), e);
//     is_close(f, f_expected);

//     f.fill_value(static_cast<T>(0));
//     add(f.view({12, 5}), e, d.view({12, 5}));
//     is_close(f, f_expected);

//     f = 0.f;
//     f_expected = 0.f;

//     Tensor<T> g({d.extents(0), 1, 1});
//     fill_tensor(g);

//     for (auto [f_outer, d_outer, g_outer] : zip(f_expected.slices(), d.slices(), g.slices())) {
//         auto g_inner = g_outer.slice({{0, 1}}).squeeze({0});
//         for (auto [f_inner, d_inner] : zip(f_outer.slices(), d_outer.slices())) {
//             const T g_i = g_inner.item();
//             for (auto [f_i, d_i] : zip(f_inner, d_inner)) {
//                 f_i = d_i + g_i;
//             }
//         }
//     }

//     add(f, d, g);
//     is_close(f, f_expected);

//     // TODO: does this belong here?
//     throws_exception(std::invalid_argument, add(f.view({60}), d.view({60}), e));
// }

template<typename T, Device D>
void run_tests() {
    test_construct<T, D>();
    test_add_scalar<T, D>();
    test_subtract_scalar<T, D>();
    test_multiply_scalar<T, D>();
    test_divide_scalar<T, D>();
    test_add_tensor<T, D>();

    test_broadcast<T, D>();
    test_touch_elements_once<T, D>();
    touch_broadcast_elements<T, D>();
}

int main(int argc, char **argv) {
    run_tests<float, Device::CPU>();

#ifdef __CUDACC__
    run_tests<float, Device::CUDA>();
    cudaDeviceSynchronize();
#endif

    std::cout << argv[0] << ": " << num_passed << " passed / " << num_tests << " total" << std::endl;

    if (num_passed < num_tests) {
        return 1;
    }

    return 0;
}