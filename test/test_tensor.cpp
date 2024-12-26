#include <iostream>
#include <memory>

#include <lofi/tensor>
#include <lofi/test_helper.hpp>


// // Fill a tensor with some values, must be deterministic between platforms
// template <typename T> void fill_tensor(Tensor<T> &tensor, const T offset = static_cast<T>(0)) {
//     T val(offset);

//     for (auto &t_i : tensor) {
//         t_i = val;
//         val += static_cast<T>(1);
//     }
// }


template <typename T, Device D>
void test_construct() {
    Tensor<T,D> a({3, 4, 5});
    is_equal(a.rank(), 3u);
    is_equal(a.size(), 3 * 4 * 5);
    is_equal(a.extents(), std::vector<size_t>({3, 4, 5}));
    is_equal(a.strides(), std::vector<ssize_t>({20, 5, 1}));
}


// template <typename T> void test_iterator_traits() {
//     using elements_t = Tensor<T>;
//     using iterator_t = typename elements_t::Iterator;
//     static_assert(std::input_or_output_iterator<iterator_t>);
//     static_assert(std::ranges::input_range<elements_t>);
// }

template <typename T, Device D> void test_add_scalar() {
    Tensor<T, D> a({2, 4, 4});
    auto c = Tensor<T, D>::empty_like(a);
    auto expected_c = Tensor<T, D>::empty_like(a);
    const T scalar{93.456};

    // fill_tensor(a);

    // for (auto [c_i, a_i] : zip(expected_c, a)) {
    //     c_i = a_i + scalar;
    // }

    // add(c, a, scalar);
    // is_close(c, expected_c);
}

// template <typename T> void test_subtract_scalar() {
//     Tensor<T> a({2, 4, 4});
//     auto c = Tensor<T>::empty_like(a);
//     auto expected_c = Tensor<T>::empty_like(a);
//     const T scalar{7.432};

//     fill_tensor(a);

//     for (auto [c_i, a_i] : zip(expected_c, a)) {
//         c_i = a_i - scalar;
//     }

//     subtract(c, a, scalar);
//     is_close(c, expected_c);
// }

// template <typename T> void test_multiply_scalar() {
//     Tensor<T> a({2, 4, 4});
//     auto c = Tensor<T>::empty_like(a);
//     auto expected_c = Tensor<T>::empty_like(a);
//     const T scalar{2.3};

//     fill_tensor(a);

//     for (auto [c_i, a_i] : zip(expected_c, a)) {
//         c_i = a_i * scalar;
//     }

//     multiply(c, a, scalar);
//     is_close(c, expected_c);
// }

// template <typename T> void test_divide_scalar() {
//     Tensor<T> a({2, 4, 4});
//     auto c = Tensor<T>::empty_like(a);
//     auto expected_c = Tensor<T>::empty_like(a);
//     const T scalar{3.14159};

//     fill_tensor(a);

//     for (auto [c_i, a_i] : zip(expected_c, a)) {
//         c_i = a_i / scalar;
//     }

//     divide(c, a, scalar);
//     is_close(c, expected_c);
// }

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

void test_host_cpp() {
    constexpr auto cpu = Device::CPU;
    test_construct<float, cpu>();
    // test_iterator_traits<float>();
    test_add_scalar<float, cpu>();
    // test_subtract_scalar<float>();
    // test_multiply_scalar<float>();
    // test_divide_scalar<float>();
    // test_add_tensor<float>();
}

#ifdef __CUDACC__
void test_host_cuda() {
    constexpr auto cuda = Device::CUDA;
    test_construct<float, cuda>();
}
#endif

#include <array>
#include <span>

#ifdef __CUDA_ARCH__
CALLABLE_DEVICE void _assert_size_le(size_t a, size_t b, const char *file, int line) {
    if (a > b) {
        printf("%s:%d: %zu is not less than or equal to %zu\n", file, line, a, b);
        assert(false);
    }
}
#else
CALLABLE_HOST void _assert_size_le(size_t a, size_t b, const char *file, int line) {
    if (a > b) {
        std::stringstream ss;
        ss << file << ":" << line << ": " << a << " is not less than or equal to " << b << std::endl;
        std::abort();
    }
}
#endif

#define assert_size_le(a, b) _assert_size_le(a, b, __FILE__, __LINE__)

template <typename T>
    requires std::integral<T>
CALLABLE_HOST void copy(size_t *dst, const std::initializer_list<T> &src, size_t MAX_DST_SIZE) {
    assert_size_le(src.size(), MAX_DST_SIZE);

    size_t i = 0;

    for (auto itr = src.begin(); itr != src.end(); ++itr, ++i) {
        dst[i] = static_cast<size_t>(*itr);
    }
}

template <typename T>
    requires std::integral<T>
CALLABLE_HOST void copy(size_t *dst, const std::vector<T> &src, size_t MAX_DST_SIZE) {
    assert_size_le(src.size(), MAX_DST_SIZE);

    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = static_cast<size_t>(src[i]);
    }
}

template <typename T>
    requires std::integral<T>
CALLABLE_ANY void copy(size_t *dst, span<const T> &src, size_t MAX_DST_SIZE) {
    assert_size_le(src.size(), MAX_DST_SIZE);

    for (auto v : src) {
        *dst++ = static_cast<size_t>(v);
    }
}

struct MyLayout {
    constexpr static size_t MAX_RANK = 5;
    size_t extents_[MAX_RANK];

    CALLABLE_ANY span<const size_t> extents() const { return span{extents_, MAX_RANK}; }

    template <typename T>
        requires std::integral<T>
    CALLABLE_HOST MyLayout(const std::initializer_list<T> &extents) {
        copy(extents_, extents, MAX_RANK);
    }

    template <typename T>
        requires std::integral<T>
    CALLABLE_HOST MyLayout(const std::vector<T> &extents) {
        copy(extents_, extents, MAX_RANK);
    }

    template <typename T>
        requires std::integral<T>
    CALLABLE_HOST MyLayout(std::vector<T> &&extents) {
        copy(extents_, extents, MAX_RANK);
    }

    template <typename T>
        requires std::integral<T>
    CALLABLE_ANY MyLayout(span<const T> &extents) {
        copy(extents_, extents, MAX_RANK);
    }

    template <typename T>
        requires std::integral<T>
    CALLABLE_ANY MyLayout(span<const T> &&extents) {
        copy(extents_, extents, MAX_RANK);
    }

    template <typename T>
        requires std::integral<T>
    CALLABLE_ANY MyLayout(span<T> &extents) {
        copy(extents_, extents, MAX_RANK);
    }

    template <typename T>
        requires std::integral<T>
    CALLABLE_ANY MyLayout(span<T> &&extents) {
        copy(extents_, extents, MAX_RANK);
    }

    // // For initializer_list
    // template<typename T>
    // requires std::integral<T>
    // MyLayout(const std::initializer_list<T> &extents) {
    //     size_t i = 0;
    //     for (auto e : extents) {
    //         extents_[i++] = static_cast<size_t>(e);
    //     }
    // }

    // template<typename Container>
    // requires (!std::same_as<Container, std::initializer_list<typename Container::value_type>>) &&
    //          std::integral<typename Container::value_type>
    // MyLayout(const Container& extents) {
    //     size_t i = 0;
    //     for (auto e : extents) {
    //         extents_[i++] = static_cast<size_t>(e);
    //     }
    // }
    // // For containers (vector, span, array)
    // template<typename Container>
    // requires (!std::same_as<Container, std::initializer_list<typename Container::value_type>>) &&
    //          std::integral<typename Container::value_type>
    // MyLayout(const Container& extents) {
    //     size_t i = 0;
    //     for (auto e : extents) {
    //         extents_[i++] = static_cast<size_t>(e);
    //     }
    // }
};

void test_it_yo() {
    // Test all cases
    MyLayout layout1{{3, 4, 5}};            // initializer_list
    MyLayout layout2{std::vector{3, 4, 5}}; // vector
    MyLayout layout3{layout2.extents()};
}

int main(int argc, char **argv) {
    test_it_yo();
    // #ifdef __CUDACC__
    //     test_host_cuda();
    // #else
    //     test_host_cpp();
    // #endif

    std::cout << argv[0] << ": " << num_passed << " passed / " << num_tests << " total" << std::endl;

    if (num_passed < num_tests) {
        return 1;
    }

    return 0;
}