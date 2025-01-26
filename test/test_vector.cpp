#include <iostream>
#include <memory>

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>
#include <lofi/impl/span.hpp>
#include <lofi/ops/cpu.hpp>
#include <lofi/ops/cuda.hpp>
#include <lofi/test_helper.hpp>
#include <lofi/vector.hpp>

template <typename T, Device D> struct Allocator {};

template <typename T> struct Allocator<T, Device::CPU> {
    static T *alloc(const size_t size) { return new T[size]; }
    static void dealloc(T *data) { delete[] data; }
};

#ifdef __CUDACC__
template <typename T> struct Allocator<T, Device::CUDA> {
    static T *alloc(const size_t size) {
        T *data;
        cudaMalloc(&data, size * sizeof(T));
        return data;
    }

    static void dealloc(T *data) { cudaFree(data); }
};
#endif

template <typename T, Device D>
    requires std::integral<T> || std::floating_point<T>
CALLABLE_HOST Vector<T, D> make_vector(span<const size_t> extents) {
    const size_t size = std::accumulate(extents.begin(), extents.end(), 1, std::multiplies<size_t>());
    T *data = Allocator<T, D>::alloc(size);
    return Vector<T, D>(extents, size, data);
}

template <typename T, Device D>
    requires std::integral<T> || std::floating_point<T>
CALLABLE_HOST Vector<T, D> make_vector(const std::vector<size_t> &extents) {
    span<const size_t> s = extents;
    return make_vector<T, D>(s);
}

template <typename T, Device D> void free_vector(Vector<T, D> &v) { Allocator<T, D>::dealloc(v.data()); }

template <typename T, typename U, Device D>
    requires(std::integral<T> || std::floating_point<T>) && (std::integral<U> || std::floating_point<U>)
void fill_value(Vector<T, D> &vector, const U &v) {
    auto host = make_vector<T, Device::CPU>(vector.extents());
    for (size_t i = 0; i < host.size(); ++i) {
        host[i] = static_cast<T>(v);
    }
    copy(vector, host);
    free_vector(host);
}

// Fill a tensor with some values, must be deterministic between platforms
template <typename T, Device D>
    requires std::integral<T> || std::floating_point<T>
void fill_vector(Vector<T, D> &vector, const T offset = static_cast<T>(1)) {
    auto host = make_vector<T, Device::CPU>(vector.extents());
    T val(offset);

    for (size_t i = 0; i < host.size(); ++i) {
        host[i] = val;
        val += static_cast<T>(1);
    }
    copy(vector, host);
    free_vector(host);
}

template <typename T, Device D>
    requires std::integral<T> || std::floating_point<T>
void test_construct() {
    auto a = make_vector<T, D>({3, 4, 5});
    is_equal(a.layout().rank(), 3u);
    is_equal(a.layout().size(), 3 * 4 * 5);
    is_equal(a.extents(), std::vector<size_t>({3, 4, 5}));
    is_equal(a.layout().strides(), std::vector<ssize_t>({20, 5, 1}));
    free_vector(a);
}

// x is broadcasted to z, but using a rvalue to a span, make sure
// the span is forwarded correctly
template <typename T, Device D>
    requires std::integral<T> || std::floating_point<T>
void test_broadcast() {
    auto z = make_vector<T, D>({2, 3, 4});
    auto x = make_vector<T, D>({2, 3, 1});

    const size_t z_size = z.layout().size();
    const size_t x_size = x.layout().size();

    auto x_bcast = x.broadcast(z.layout().extents());

    is_equal(x_bcast.layout().rank(), 3);
    is_equal(x_bcast.layout().size(), 2 * 3 * 4);
    is_equal(x_bcast.layout().extents(), std::vector<size_t>({2, 3, 4}));
    is_equal(x_bcast.layout().strides(), std::vector<ssize_t>({3, 1, 0}));
    is_equal(x_bcast.layout().mod(), 6);

    free_vector(z);
    free_vector(x);
}

template <typename T, Device D>
    requires std::integral<T> || std::floating_point<T>
void test_touch_elements_once() {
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
        auto x = make_vector<T, D>(extents);
        fill_value(x, 0);
        auto x_host = make_vector<T, Device::CPU>(extents);
        auto x_expected = make_vector<T, Device::CPU>(extents);
        fill_value(x_expected, 1);

        touch_elements_once(x, tile_extents);
        copy(x_host, x);
        is_close(x_host, x_expected);

        free_vector(x);
        free_vector(x_host);
        free_vector(x_expected);
    }
}

template <typename T, Device D>
    requires std::integral<T> || std::floating_point<T>
void touch_broadcast_elements() {
    std::vector<std::tuple<std::vector<size_t>, std::vector<size_t>, array<size_t, MAX_RANK>, size_t>> tests = {
        {{1, 4, 8}, {20, 4, 8}, {1, 1, 1}, 20}, // tensor extents, broadcast extents, tile extents, expected counts
        {{4, 8}, {20, 4, 8}, {1, 1, 1}, 20},
        {{4, 8, 1}, {4, 8, 17}, {3, 4, 5}, 17},
    };

    for (auto [extents, bcast_extents, tile_extents, expected_value] : tests) {
        auto x = make_vector<T, D>(extents);
        fill_value(x, 0);
        auto x_host = make_vector<T, Device::CPU>(extents);
        auto x_expected = make_vector<T, Device::CPU>(extents);
        fill_value(x_expected, expected_value);

        auto x_bcast = x.broadcast(bcast_extents);
        touch_elements_once(x_bcast, tile_extents);
        copy(x_host, x);
        is_close(x_host, x_expected);

        free_vector(x);
        free_vector(x_host);
        free_vector(x_expected);
    }
}

template <typename T, Device D>
    requires std::integral<T> || std::floating_point<T>
void test_basic_ops_scalar() {
    auto a = make_vector<T, D>({2, 4, 4});
    auto c = make_vector<T, D>(a.extents());
    auto a_host = make_vector<T, Device::CPU>(a.extents());
    auto c_host = make_vector<T, Device::CPU>(c.extents());
    auto c_expected = make_vector<T, Device::CPU>(a.extents());

    fill_vector(a_host);
    const T scalar{93.456};
    fill_value(c, static_cast<T>(0));
    fill_value(c_expected, 0);

    copy(a, a_host);

    for (size_t i = 0; i < a_host.size(); ++i) {
        c_expected[i] = a_host[i] + scalar;
    }

    add(c, a, scalar);
    copy(c_host, c);
    is_close(c_host, c_expected);

    for (size_t i = 0; i < a_host.size(); ++i) {
        c_expected[i] = a_host[i] - scalar;
    }

    subtract(c, a, scalar);
    copy(c_host, c);
    is_close(c_host, c_expected);

    for (size_t i = 0; i < a_host.size(); ++i) {
        c_expected[i] = a_host[i] * scalar;
    }

    multiply(c, a, scalar);
    copy(c_host, c);
    is_close(c_host, c_expected);

    for (size_t i = 0; i < a_host.size(); ++i) {
        c_expected[i] = a_host[i] / scalar;
    }

    divide(c, a, scalar);
    copy(c_host, c);
    is_close(c_host, c_expected);

    free_vector(a);
    free_vector(a_host);
    free_vector(c_host);
    free_vector(c);
    free_vector(c_expected);
}

template <typename T, Device D> void test_basic_ops() {
    auto a = make_vector<T, D>({10, 4, 30});
    auto b = make_vector<T, D>(a.extents());
    auto c = make_vector<T, D>(a.extents());

    auto a_host = make_vector<T, Device::CPU>(a.extents());
    auto b_host = make_vector<T, Device::CPU>(a.extents());
    auto c_expected = make_vector<T, Device::CPU>(a.extents());
    auto c_host = make_vector<T, Device::CPU>(a.extents());

    fill_vector(a);
    fill_vector(b);

    copy(a_host, a);
    copy(b_host, b);

    add(c, a, b);

    for (size_t i = 0; i < a_host.size(); ++i) {
        c_expected[i] = a_host[i] + b_host[i];
    }

    copy(c_host, c);

    is_close(c_host, c_expected);

    subtract(c, a, b);

    for (size_t i = 0; i < a_host.size(); ++i) {
        c_expected[i] = a_host[i] - b_host[i];
    }

    copy(c_host, c);
    is_close(c_host, c_expected);

    multiply(c, a, b);

    for (size_t i = 0; i < a_host.size(); ++i) {
        c_expected[i] = a_host[i] * b_host[i];
    }

    copy(c_host, c);
    is_close(c_host, c_expected);

    divide(c, a, b);

    for (size_t i = 0; i < a_host.size(); ++i) {
        c_expected[i] = a_host[i] / b_host[i];
    }

    copy(c_host, c);
    is_close(c_host, c_expected);

    free_vector(a_host);
    free_vector(b_host);
    free_vector(c_host);
    free_vector(c_expected);
    free_vector(a);
    free_vector(b);
    free_vector(c);
}

template <typename T, Device D> void test_sum() {
    T data[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto x_host = Vector<T, Device::CPU>({3, 3, 3}, 27, data);
    auto x = make_vector<T, D>({3, 3, 3});
    copy(x, x_host);

    T expected_data0[] = {3, 6, 9, 12, 15, 18, 21, 24, 27};
    auto x_expected0 = Vector<T, Device::CPU>({1, 3, 3}, 9, expected_data0);
    auto x_sum0 = make_vector<T, D>({1, 3, 3});
    auto x_sum0_host = make_vector<T, Device::CPU>(x_sum0.extents());
    sum(x_sum0, x, 0);
    
    copy(x_sum0_host, x_sum0);
    is_close(x_sum0_host, x_expected0);
    
    T expected_data1[] = {12, 15, 18, 12, 15, 18, 12, 15, 18};
    auto x_expected1 = Vector<T, Device::CPU>({3, 1, 3}, 9, expected_data1);
    auto x_sum1 = make_vector<T, D>({3, 1, 3});
    sum(x_sum1, x, 1);
    auto x_sum1_host = make_vector<T, Device::CPU>(x_sum1.extents());
    copy(x_sum1_host, x_sum1);
    is_close(x_sum1_host, x_expected1);


    T expected_data2[] = {6, 15, 24, 6, 15, 24, 6, 15, 24};
    auto x_expected2 = Vector<T, Device::CPU>({3, 3, 1}, 9, expected_data2);
    auto x_sum2 = make_vector<T, D>({3, 3, 1});
    sum(x_sum2, x, 2);
    auto x_sum2_host = make_vector<T, Device::CPU>(x_sum2.extents());
    copy(x_sum2_host, x_sum2);
    is_close(x_sum2_host, x_expected2);

    free_vector(x);
    free_vector(x_sum0);
    free_vector(x_sum0_host);
    free_vector(x_sum1_host);
    free_vector(x_sum2_host);
}

template <typename T> void test_matmul_ref_cpu() {
    auto mat0 = make_vector<T, Device::CPU>({3, 3});
    auto mat1 = make_vector<T, Device::CPU>(mat0.extents());
    auto mat2 = make_vector<T, Device::CPU>(mat0.extents());

    std::vector<T> expected_data = {
      42.78954, 48.78954, 54.7895355,
      97.97385, 112.97385, 127.97385,
      153.15816, 177.158160, 201.15816,
    };

    Vector<T, Device::CPU> expected({3, 3}, 9, expected_data.data());

    fill_vector(mat0);
    fill_vector(mat1, static_cast<T>(3.13159));

    matmul_ref(mat2, mat0, mat1);

    is_close(mat2, expected);

    free_vector(mat0);
    free_vector(mat1);
    free_vector(mat2);
}

template <typename T> void test_matmul_cpu() {
    auto mat0 = make_vector<T, Device::CPU>({19, 19});
    auto mat1 = make_vector<T, Device::CPU>(mat0.extents());
    auto mat2 = make_vector<T, Device::CPU>(mat0.extents());
    auto expected = make_vector<T, Device::CPU>(mat0.extents());

    fill_vector(mat0);
    fill_vector(mat1, static_cast<T>(3.13159));

    matmul_ref(expected, mat0, mat1);
    matmul_ref(mat2, mat0, mat1);

    is_close(mat2, expected);

    throws_exception(std::invalid_argument, matmul(mat0, mat0, mat1));
    throws_exception(std::invalid_argument, matmul(mat1, mat0, mat1));

    free_vector(mat0);
    free_vector(mat1);
    free_vector(mat2);
    free_vector(expected);
}

template <typename T, Device D> void test_select_embeddings() {
    const size_t batch_size = 6;
    const size_t num_tokens = 10;
    const size_t embedding_size = 5;
    const size_t context_len = 2;

    auto embeddings_host = make_vector<T, Device::CPU>({num_tokens, 5});
    auto batch_host = make_vector<size_t, Device::CPU>({batch_size, context_len});
    auto out_host = make_vector<T, Device::CPU>({batch_size, context_len, embedding_size});
    auto out_expected = make_vector<T, Device::CPU>(out_host.extents());

    fill_vector(embeddings_host);
    fill_vector(batch_host);

    for (size_t b_i = 0; b_i < batch_size; ++b_i) {
        auto batch_slice = batch_host.slice({{b_i, b_i + 1}});
        auto token = batch_slice.begin();

        for (size_t c_i = 0; c_i < context_len; ++c_i, ++token) {
            const size_t i = *token;
            auto embedding = embeddings_host.slice({{i, i + 1}});
            auto out_slice = out_expected.slice({{b_i, b_i + 1}, {c_i, c_i + 1}});
            copy(out_slice, embedding);
        }
    }

    auto embeddings = make_vector<T, D>(embeddings_host.extents());
    auto batch = make_vector<size_t, D>(batch_host.extents());
    auto out = make_vector<T, D>(out_host.extents());

    copy(embeddings, embeddings_host);
    copy(batch, batch_host);

    select_embeddings(out, embeddings, batch);

    copy(out_host, out);

    is_close(out_host, out_expected);

    // std::cout << "embeddings:\n" << embeddings_host << std::endl;
    // std::cout << "batch:\n" << batch_host << std::endl;
    // std::cout << "out:\n" << out_host << std::endl;
    // std::cout << "out_expected:\n" << out_expected << std::endl;

    free_vector(embeddings_host);
    free_vector(batch_host);
    free_vector(out_host);
    free_vector(out_expected);

    free_vector(embeddings);
    free_vector(batch);
    free_vector(out);
}

template <typename T, Device D> void run_tests() {
    test_construct<T, D>();
    test_basic_ops_scalar<T, D>();
    test_basic_ops<T, D>();

    test_broadcast<T, D>();
    test_touch_elements_once<T, D>();
    touch_broadcast_elements<T, D>();

    test_sum<T, D>();

    test_select_embeddings<T, D>();
}

int main(int argc, char **argv) {
    run_tests<float, Device::CPU>();
    test_matmul_ref_cpu<float>();
    test_matmul_cpu<float>();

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