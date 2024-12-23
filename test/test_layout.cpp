#include <numeric>
#include <ranges>

#include <lofi/cuda_util.hpp>
#include <lofi/impl/layout.hpp>
#include <lofi/impl/span.hpp>
#include <lofi/test_helper.hpp>

void test_iterator_traits() {
    // Layout::Iterator:
    // * needs to be default constructible.
    // * std::iter_difference_t<Layout::Iterator> must be valid, and
    // * the pre-increment operator must return a reference.
    // * Layout::Iterator must be a std::sentinel_for<Layout::Iterator, Layout::Iterator>
    // * by taking const references in  operators == and !=
    // * Must satisfy std::input_iterator, which requires std::iter_value_t to be valid.
    static_assert(std::input_or_output_iterator<Layout::Iterator>);
    static_assert(std::ranges::input_range<Layout>);
}

#ifdef __CUDACC__
__global__ void make_strides_row_major_kernel(ssize_t *strides, size_t *extents, size_t rank) {
    make_strides_row_major(strides, extents, rank);
}

__global__ void view_kernel(Layout *dst, const Layout *src, size_t * new_extents, size_t new_rank) {
    const span<const size_t> new_extents_span(new_extents, new_rank);
    *dst = src->view(new_extents_span);
}

__global__ void slice_kernel(Layout *dst, const Layout *src, tuple<size_t, size_t> *params_data, size_t n_params) {
    span<const tuple<size_t, size_t>> params(params_data, n_params);
    *dst = src->slice(params);
}

__global__ void squeeze_first_kernel(Layout *dst, const Layout *src) { *dst = src->squeeze_first(); }

__global__ void squeeze_kernel(Layout *dst, const Layout *src) { *dst = src->squeeze(); }

__global__ void get_indices_kernel(size_t *indices, const Layout *a) {
    size_t i = 0;
    for (auto idx : *a) {
        indices[i] = idx;
        ++i;
    }
}

__global__ void broadcast_kernel(Layout *dst, const Layout *src, size_t *bcast_extents, size_t n) {
    span<const size_t> bcast_span{bcast_extents, n};
    *dst = src->broadcast(bcast_span);
}

void make_strides_row_major_cuda(ssize_t strides[Layout::MAX_RANK], size_t extents[Layout::MAX_RANK], size_t rank) {
    auto d_strides = make_shared_cuda<ssize_t>(rank);
    auto d_extents = copy_to_cuda<size_t>(extents, rank);
    make_strides_row_major_kernel<<<1, 1>>>(d_strides.get(), d_extents.get(), rank);
    CUDA_CALL(cudaDeviceSynchronize());
    copy_to_host(strides, d_strides, rank);
}

auto make_view_cuda(const Layout &a, const Layout& b_expected) {
    auto d_b = make_shared_cuda<Layout>();
    auto d_a = copy_to_cuda<Layout>(&a);
    auto d_extents = copy_to_cuda(b_expected.extents());
    view_kernel<<<1, 1>>>(d_b.get(), d_a.get(), d_extents.get(), b_expected.rank());
    CUDA_CALL(cudaDeviceSynchronize());
    Layout b;
    copy_to_host<Layout>(&b, d_b);
    return b;
}

auto make_slice_cuda(const Layout &a, const std::vector<tuple<size_t, size_t>> &params) {
    auto d_b = make_shared_cuda<Layout>();
    auto d_a = copy_to_cuda<Layout>(&a);
    auto d_params = copy_to_cuda(params.data(), params.size());

    slice_kernel<<<1, 1>>>(d_b.get(), d_a.get(), d_params.get(), params.size());
    CUDA_CALL(cudaDeviceSynchronize());

    Layout b;
    copy_to_host<Layout>(&b, d_b);
    return b;
}

auto squeeze_first_cuda(const Layout &a) {
    auto d_b = make_shared_cuda<Layout>();
    auto d_a = copy_to_cuda<Layout>(&a);
    squeeze_first_kernel<<<1, 1>>>(d_b.get(), d_a.get());
    CUDA_CALL(cudaDeviceSynchronize());
    Layout b;
    copy_to_host<Layout>(&b, d_b);
    return b;
}

auto squeeze_cuda(const Layout &a) {
    auto d_b = make_shared_cuda<Layout>();
    auto d_a = copy_to_cuda<Layout>(&a);
    squeeze_kernel<<<1, 1>>>(d_b.get(), d_a.get());
    CUDA_CALL(cudaDeviceSynchronize());
    Layout b;
    copy_to_host<Layout>(&b, d_b);
    return b;
}

auto get_indices_cuda(const Layout &a) {
    auto d_indices = make_shared_cuda<size_t>(a.size());
    auto d_a = copy_to_cuda<Layout>(&a);
    get_indices_kernel<<<1, 1>>>(d_indices.get(), d_a.get());
    CUDA_CALL(cudaDeviceSynchronize());
    std::vector<size_t> indices(a.size());
    copy_to_host(indices.data(), d_indices, a.size());
    return indices;
}

auto broadcast_cuda(const Layout &a, span<const size_t> &bcast_extents) {
    auto d_b = make_shared_cuda<Layout>();
    auto d_a = copy_to_cuda<Layout>(&a);
    auto d_bcast_extents = copy_to_cuda(bcast_extents);
    broadcast_kernel<<<1, 1>>>(d_b.get(), d_a.get(), d_bcast_extents.get(), bcast_extents.size());
    CUDA_CALL(cudaDeviceSynchronize());
    Layout b;
    copy_to_host<Layout>(&b, d_b);
    return b;
}

void test_construct_cuda() {}

#endif

template <Device D>
void _make_strides_row_major(ssize_t strides[Layout::MAX_RANK], size_t extents[Layout::MAX_RANK], size_t rank) {
    if constexpr (D == Device::CPU) {
        make_strides_row_major(strides, extents, rank);
    } else if constexpr (D == Device::CUDA) {
#ifdef __CUDACC__
        make_strides_row_major_cuda(strides, extents, rank);
#endif
    }
}

template <Device D> void test_make_strides_row_major() {
    size_t a_extents[] = {2, 3, 4};
    ssize_t a_strides[] = {0, 0, 0};
    ssize_t a_expected_strides[] = {12, 4, 1};

    _make_strides_row_major<D>(a_strides, a_extents, 3);
    is_equal(span<ssize_t>{a_strides}, span<ssize_t>{a_expected_strides});

    size_t b_extents[3] = {3, 1, 1};
    ssize_t b_strides[3] = {0, 0, 0};
    ssize_t b_expected_strides[3] = {1, 0, 0};

    _make_strides_row_major<D>(b_strides, b_extents, 3);
    is_equal(span<ssize_t>{b_strides}, span<ssize_t>{b_expected_strides});

    size_t c_extents[] = {4, 3, 1, 1};
    ssize_t c_strides[] = {0, 0, 0, 0};
    ssize_t c_expected_strides[] = {3, 1, 0, 0};

    _make_strides_row_major<D>(c_strides, c_extents, 4);
    is_equal(span<ssize_t>{c_strides}, span<ssize_t>{c_expected_strides});

    size_t d_extents[] = {1, 2, 3};
    ssize_t d_strides[] = {0, 0, 0};
    ssize_t d_expected_strides[] = {0, 3, 1};

    _make_strides_row_major<D>(d_strides, d_extents, 3);
    is_equal(span<ssize_t>{d_strides}, span<ssize_t>{d_expected_strides});
}

void test_construct_host() {
    using layout_type = Layout;
    const layout_type a({3, 4, 5, 6});

    is_equal(a.rank(), 4);
    is_equal(a.size(), 3 * 4 * 5 * 6);
    is_equal(a.offset(), 0);
    is_equal(a.mod(), a.size());
    is_equal(a.extents(), std::vector<size_t>({3, 4, 5, 6}));
    is_equal(a.strides(), std::vector<ssize_t>({120, 30, 6, 1}));

    const layout_type b({3, 4, 5, 6}, {120, 30, 6, 1}, 0);
    is_equal(b.rank(), 4);
    is_equal(b.size(), 3 * 4 * 5 * 6);
    is_equal(b.offset(), 0);
    is_equal(b.mod(), a.size());
    is_equal(b.extents(), std::vector<size_t>({3, 4, 5, 6}));
    is_equal(b.strides(), std::vector<ssize_t>({120, 30, 6, 1}));

    // Too many extents
    throws_exception(std::invalid_argument, layout_type({3, 4, 5, 6, 7, 8}));

    // Too many strides
    throws_exception(std::invalid_argument, layout_type({3, 4, 5}, {1, 2, 3, 4, 5, 6, 7}, 0));

    // extents.size() != strides.size()
    throws_exception(std::invalid_argument, layout_type({3, 4, 5, 6}, {120, 30, 6, 1, 1}, 0));
}

void test_eq() {
    using layout_type = Layout;
    const layout_type a({2, 3, 4});
    const layout_type b({2, 3, 4});
    const layout_type c({1, 2});

    is_equal(a, b);
    not_equal(a, c);
}


template <Device D>
Layout make_view(const Layout &a, const std::vector<size_t> &extents) {
    if constexpr (D == Device::CPU) {
        return a.view(extents);
#ifdef __CUDACC__
    } else if constexpr (D == Device::CUDA) {
        return make_view_cuda(a, extents);
#endif
    } else {
        throw std::invalid_argument("Invalid device");
    }
}

template<Device D>
void test_view() {
    const Layout a({2, 3, 4});
    const auto b = make_view<D>(a, {2, 3, 4});
    is_equal(a, b);

    const auto c = make_view<D>(a, {6, 4});
    const Layout c_expected{{6u, 4u}, {4, 1}, 0};
    is_equal(c, c_expected);

    const Layout d({6, 4});
    const auto e = make_view<D>(d, {2, 3, 4});
    const Layout e_expected{{2u, 3u, 4u}, {12, 4, 1}, 0};
    is_equal(e, e_expected);

    throws_exception(std::invalid_argument, a.view({999999}));
}

template <Device D>
Layout make_slice(const Layout &a, const std::vector<tuple<size_t, size_t>> &params) {
    if constexpr (D == Device::CPU) {
        return a.slice(params);
#ifdef __CUDACC__
    } else if constexpr (D == Device::CUDA) {
        return make_slice_cuda(a, params);
#endif
    } else {
        throw std::invalid_argument("Invalid device");
    }
}

template <Device D>
Layout squeeze_first(const Layout &a) {
    if constexpr (D == Device::CPU) {
        return a.squeeze_first();
    } else if constexpr (D == Device::CUDA) {
        return squeeze_first_cuda(a);
    } else {
        throw std::invalid_argument("Invalid device");
    }
}

template <Device D>
Layout squeeze(const Layout &a) {
    if constexpr (D == Device::CPU) {
        return a.squeeze();
    } else if constexpr (D == Device::CUDA) {
        return squeeze_cuda(a);
    } else {
        throw std::invalid_argument("Invalid device");
    }
}

template <Device D> std::vector<size_t> get_indices(const Layout &a) {
    if constexpr (D == Device::CPU) {
        return std::vector<size_t>(a.begin(), a.end());
    } else if constexpr (D == Device::CUDA) {
        return get_indices_cuda(a);
    } else {
        throw std::invalid_argument("Invalid device");
    }
}

template<Device D>
void test_slice() {
    Layout a({2, 3, 4});

    auto a00 = make_slice<D>(a, {{0u, 1u}, {0u, 3u}, {0u, 4u}});
    is_equal(a00.rank(), 3);
    is_equal(a00.size(), 3 * 4);
    is_equal(a00.offset(), 0);
    is_equal(a00.extents(), std::vector<size_t>({1, 3, 4}));
    is_equal(a00.strides(), std::vector<ssize_t>({12, 4, 1}));
    auto a00_indices = get_indices<D>(a00);
    is_equal(a00_indices, iota(0u, a.size() / 2));

    auto a00_view = squeeze_first<D>(a00);
    is_equal(a00_view.rank(), 2);
    is_equal(a00_view.size(), 3 * 4);
    is_equal(a00_view.offset(), 0);
    is_equal(a00_view.extents(), std::vector<size_t>({3, 4}));
    is_equal(a00_view.strides(), std::vector<ssize_t>({4, 1}));
    auto a00_view_indices = get_indices<D>(a00_view);
    is_equal(a00_view_indices, iota(0u, a.size() / 2));

    auto a01 = make_slice<D>(a, {{1u, 2u}, {0u, 3u}, {0u, 4u}});
    is_equal(a01.rank(), 3);
    is_equal(a01.size(), 3 * 4);
    is_equal(a01.offset(), 12);
    is_equal(a01.extents(), std::vector<size_t>({1, 3, 4}));
    is_equal(a01.strides(), std::vector<ssize_t>({12, 4, 1}));
    auto a01_indices = get_indices<D>(a01);
    is_equal(a01_indices, iota(a.size() / 2, a.size()));

    auto a01_view = squeeze_first<D>(a01);

    is_equal(a01_view.rank(), 2);
    is_equal(a01_view.size(), 3 * 4);
    is_equal(a01_view.offset(), 12);
    is_equal(a01_view.extents(), std::vector<size_t>({3, 4}));
    is_equal(a01_view.strides(), std::vector<ssize_t>({4, 1}));
    auto a01_view_indices = get_indices<D>(a01_view);
    is_equal(a01_view_indices, iota(a.size() / 2, a.size()));

    Layout b({10, 2, 3});

    auto b10 = make_slice<D>(b, {{0u, 10u}, {0u, 1u}, {0u, 3u}});
    is_equal(b10.rank(), 3);
    is_equal(b10.size(), 10 * 3);
    is_equal(b10.offset(), 0);
    is_equal(b10.extents(), std::vector<size_t>({10, 1, 3}));
    is_equal(b10.strides(), std::vector<ssize_t>({6, 3, 1}));
    std::vector<size_t> expected_indexes_b10(30);
    for (size_t i = 0; i < 10; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            expected_indexes_b10[i * 3 + j] = i * 6 + j;
        }
    }

    auto b10_indices = get_indices<D>(b10);
    is_equal(b10_indices, expected_indexes_b10);

    auto b10_view = squeeze<D>(b10);
    is_equal(b10_view.rank(), 2);
    is_equal(b10_view.size(), 10 * 3);
    is_equal(b10_view.offset(), 0);
    is_equal(b10_view.extents(), std::vector<size_t>({10, 3}));
    is_equal(b10_view.strides(), std::vector<ssize_t>({6, 1}));
    auto b10_view_indices = get_indices<D>(b10_view);
    is_equal(b10_view_indices, expected_indexes_b10);

    auto b11 = make_slice<D>(b, {{0u, 10u}, {1u, 2u}, {0u, 3u}});
    is_equal(b11.rank(), 3);
    is_equal(b11.size(), 10 * 3);
    is_equal(b11.offset(), 3);
    is_equal(b11.extents(), std::vector<size_t>({10, 1, 3}));
    is_equal(b11.strides(), std::vector<ssize_t>({6, 3, 1}));
    std::vector<size_t> expected_indexes_b11(30);
    for (size_t i = 0; i < 10; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            expected_indexes_b11[i * 3 + j] = 3 + i * 6 + j;
        }
    }

    auto b11_indices = get_indices<D>(b11);
    is_equal(b11_indices, expected_indexes_b11);

    auto b11_view = squeeze<D>(b11);
    is_equal(b11_view.rank(), 2);
    is_equal(b11_view.size(), 10 * 3);
    is_equal(b11_view.offset(), 3);
    is_equal(b11_view.extents(), std::vector<size_t>({10, 3}));
    is_equal(b11_view.strides(), std::vector<ssize_t>({6, 1}));
    auto b11_view_indices = get_indices<D>(b11_view);
    is_equal(b11_view_indices, expected_indexes_b11);

    auto b20 = make_slice<D>(b, {{0u, 10u}, {0u, 2u}, {0u, 1u}});
    is_equal(b20.rank(), 3);
    is_equal(b20.size(), 10 * 2);
    is_equal(b20.offset(), 0);
    is_equal(b20.extents(), std::vector<size_t>({10, 2, 1}));
    is_equal(b20.strides(), std::vector<ssize_t>({6, 3, 1}));
    std::vector<size_t> expected_indexes_b20;
    for (size_t i = 0; i < 10; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            expected_indexes_b20.push_back(i * 6 + j * 3);
        }
    }

    auto b20_indices = get_indices<D>(b20);
    is_equal(b20_indices, expected_indexes_b20);

    // auto b20_view = b20.squeeze({2});
    // is_equal(b20_view.rank(), 2);
    // is_equal(b20_view.size(), 10 * 2);
    // is_equal(b20_view.offset(), 0);
    // is_equal(b20_view.extents(), std::vector<size_t>({10, 2}));
    // is_equal(b20_view.strides(), std::vector<ssize_t>({6, 3}));
    // is_equal(b20_view, expected_indexes_b20);

    auto b21 = make_slice<D>(b, {{0u, 10u}, {0u, 2u}, {1u, 2u}});
    is_equal(b21.rank(), 3);
    is_equal(b21.size(), 10 * 2);
    is_equal(b21.offset(), 1);
    is_equal(b21.extents(), std::vector<size_t>({10, 2, 1}));
    is_equal(b21.strides(), std::vector<ssize_t>({6, 3, 1}));

    std::vector<size_t> expected_indexes_b21; // (30);
    for (size_t i = 0; i < 10; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            expected_indexes_b21.push_back(i * 6 + j * 3 + 1);
        }
    }

    auto b21_indices = get_indices<D>(b21);
    is_equal(b21_indices, expected_indexes_b21);

    // auto b21_view = b21.squeeze({2});
    // is_equal(b21_view.rank(), 2);
    // is_equal(b21_view.size(), 10 * 2);
    // is_equal(b21_view.offset(), 1);
    // is_equal(b21_view.extents(), std::vector<size_t>({10, 2}));
    // is_equal(b21_view.strides(), std::vector<ssize_t>({6, 3}));
    // is_equal(b21_view, expected_indexes_b21);

    auto b22 = make_slice<D>(b, {{4u, 10u}, {0u, 2u}, {1u, 3u}});
    is_equal(b22.rank(), 3);
    is_equal(b22.size(), 6 * 2 * 2);
    is_equal(b22.offset(), 4 * 6 + 1);
    is_equal(b22.extents(), std::vector<size_t>({6, 2, 2}));
    is_equal(b22.strides(), std::vector<ssize_t>({6, 3, 1}));

    std::vector<size_t> expected_indexes_b22;

    size_t b22_idx = 25;
    for (size_t i = 0; i < 12; i++) {
        for (size_t j = 0; j < 2; j++) {
            expected_indexes_b22.push_back(b22_idx);
            b22_idx += 1;
        }
        b22_idx += 1;
    }

    auto b22_indices = get_indices<D>(b22);
    is_equal(b22_indices, expected_indexes_b22);

    auto b23_view = squeeze_first<D>(make_slice<D>(b, {{1u, 2u}}));
    is_equal(b23_view.rank(), 2);
    is_equal(b23_view.size(), 2 * 3);
    is_equal(b23_view.offset(), 6);
    is_equal(b23_view.extents(), std::vector<size_t>({2, 3}));
    is_equal(b23_view.strides(), std::vector<ssize_t>({3, 1}));
    auto b23_view_indices = get_indices<D>(b23_view);
    is_equal(b23_view_indices, iota(6u, 6u * 2u));

    throws_exception(std::invalid_argument, b.slice({{0u, 10u}, {0u, 2u}, {0u, 1u}, {0u, 1u}}));
}

// void test_lambda_slices() {
//     // Inside of the slices() method, there is a lambda. That lambda
//     // needs to capture the layout correctly, and if captured incorrectly,
//     // it will refer to a layout that is no longer valid.
//     //
//     // This test makes sure that if slices receives an rvalue for *this,
//     // that layout is captured.
//     Layout f({3, 4, 5});
//     std::vector<size_t> f_expected_idxs(std::begin(f), std::end(f));

//     std::vector<size_t> f_idxs;
//     for (const auto f_outer : f.slices(0)) {
//         for (const auto f_inner : f_outer.slices(0)) {
//             for (const auto f_i : f_inner) {
//                 f_idxs.push_back(f_i);
//             }
//         }
//     }

//     is_equal(f_idxs, f_expected_idxs);
// }

// void test_slices() {
//     Layout a({3, 1, 1});

//     for (auto [expected_offset, a_outer] : zip(iota(0u, a.extents(0)), a.slices(0))) {
//         is_equal(a_outer.rank(), 2);
//         is_equal(a_outer.size(), 1);
//         is_equal(a_outer.offset(), expected_offset);
//         is_equal(a_outer.extents(), std::vector<size_t>({1, 1}));
//         is_equal(a_outer.strides(), std::vector<ssize_t>({0, 0}));

//         for (const auto a_inner : a_outer.slices(0)) {
//             is_equal(a_inner.rank(), 1);
//             is_equal(a_inner.size(), 1);
//             is_equal(a_inner.offset(), expected_offset);
//             is_equal(a_inner.extents(), std::vector<size_t>({1}));
//             is_equal(a_inner.strides(), std::vector<ssize_t>({0}));

//             for (const auto a_i : a_inner) {
//                 is_equal(a_i, expected_offset);
//             }
//         }
//     }

//     for (auto [expected_offset, a_outer] : zip(iota(0u, a.extents(0)), a.slices(0, KeepDim::True))) {
//         is_equal(a_outer.rank(), 3);
//         is_equal(a_outer.size(), 1);
//         is_equal(a_outer.offset(), expected_offset);
//         is_equal(a_outer.extents(), std::vector<size_t>({1, 1, 1}));
//         is_equal(a_outer.strides(), std::vector<ssize_t>({1, 0, 0}));
//     }
// }

template <Device D>
Layout broadcast(const Layout &a, span<const size_t> &bcast_extents) {
    if constexpr (D == Device::CPU) {
        return a.broadcast(bcast_extents);
    } else if constexpr (D == Device::CUDA) {
        return broadcast_cuda(a, bcast_extents);
    } else {
        throw std::invalid_argument("Invalid device");
    }
}

template <Device D>
Layout broadcast(const Layout &a, const std::vector<size_t> &bcast_extents) {
    span bcast_span{std::as_const(bcast_extents)};
    return broadcast<D>(a, bcast_span);
}

template <Device D>
Layout broadcast(const Layout &a, span<const size_t> &&bcast_extents) {
    return broadcast<D>(a, bcast_extents);
}

template<Device D>
void test_broadcast() {
    Layout a({1});
    auto ab = broadcast<D>(a, {10});
    std::vector<size_t> expected;
    expected.resize(10);
    std::fill(std::begin(expected), std::end(expected), 0);
    is_equal(ab.rank(), 1);
    is_equal(ab.size(), 10);
    is_equal(ab.extents(), std::vector<size_t>({10}));
    is_equal(ab.strides(), std::vector<ssize_t>({0}));
    is_equal(ab.mod(), 1);
    auto ab_indices = get_indices<D>(ab);
    is_equal(ab_indices, expected);

    auto ac = broadcast<D>(a, {10, 1});
    is_equal(ac.rank(), 2);
    is_equal(ac.size(), 10);
    is_equal(ac.extents(), std::vector<size_t>({10, 1}));
    is_equal(ac.strides(), std::vector<ssize_t>({0, 0}));
    is_equal(ac.mod(), 1);

    auto ac_indices = get_indices<D>(ac);
    is_equal(ac_indices, expected);

    Layout b({3});
    auto bb = broadcast<D>(b, {4, 3});
    is_equal(bb.rank(), 2);
    is_equal(bb.size(), 12);
    is_equal(bb.extents(), std::vector<size_t>({4, 3}));
    is_equal(bb.strides(), std::vector<ssize_t>({0, 1}));
    is_equal(bb.mod(), 3);

    expected.clear();
    for (size_t i = 0; i < bb.extents(0); ++i) {
        for (size_t j = 0; j < bb.extents(1); ++j) {
            expected.push_back(j);
        }
    }

    auto bb_indices = get_indices<D>(bb);
    is_equal(bb_indices, expected);

    Layout c({3, 1, 1});
    auto cb = broadcast<D>(c, {3, 4, 5});
    is_equal(cb.rank(), 3);
    is_equal(cb.size(), 3 * 4 * 5);
    is_equal(cb.extents(), std::vector<size_t>({3, 4, 5}));
    is_equal(cb.strides(), std::vector<ssize_t>({1, 0, 0}));
    is_equal(cb.mod(), 3);

    expected.clear();
    for (size_t i = 0; i < cb.extents(0); ++i) {
        for (size_t j = 0; j < cb.extents(1); ++j) {
            for (size_t k = 0; k < cb.extents(2); ++k) {
                expected.push_back(i);
            }
        }
    }

    auto cb_indices = get_indices<D>(cb);
    is_equal(cb_indices, expected);
    
    Layout d({3, 4, 5});

    if constexpr (D == Device::CPU) {
        throws_exception(std::invalid_argument, broadcast<D>(d, {4, 5}));
        throws_exception(std::invalid_argument, broadcast<D>(d, {12, 5}));
        throws_exception(std::invalid_argument, broadcast<D>(d, {3, 4, 5, 6}));
        throws_exception(std::invalid_argument, broadcast<D>(d, {3, 4, 5, 1}));
    } else if constexpr (D == Device::CUDA) {
        // broadcast<D>(d, {4, 5});  TODO - this causes a crash, instead need to throw an exception
    }

    auto db = broadcast<D>(d, {1, 3, 4, 5});
    is_equal(db.rank(), 4);
    is_equal(db.size(), 3 * 4 * 5);
    is_equal(db.extents(), std::vector<size_t>({1, 3, 4, 5}));
    is_equal(db.strides(), std::vector<ssize_t>({0, 20, 5, 1}));
    is_equal(db.mod(), 3 * 4 * 5);

    expected.clear();
    for (size_t i = 0; i < db.extents(0); ++i) {
        size_t idx = 0;
        for (size_t j = 0; j < db.extents(1); ++j) {
            for (size_t k = 0; k < db.extents(2); ++k) {
                for (size_t l = 0; l < db.extents(3); ++l) {
                    expected.push_back(idx);
                    idx++;
                }
            }
        }
    }

    auto db_indices = get_indices<D>(db);
    is_equal(db_indices, expected);

    auto dc = broadcast<D>(d, {2, 3, 4, 5});
    is_equal(dc.rank(), 4);
    is_equal(dc.size(), 2 * 3 * 4 * 5);
    is_equal(dc.extents(), std::vector<size_t>({2, 3, 4, 5}));
    is_equal(dc.strides(), std::vector<ssize_t>({0, 20, 5, 1}));
    is_equal(dc.mod(), 3 * 4 * 5);

    expected.clear();
    for (size_t i = 0; i < dc.extents(0); ++i) {
        size_t idx = 0;
        for (size_t j = 0; j < dc.extents(1); ++j) {
            for (size_t k = 0; k < dc.extents(2); ++k) {
                for (size_t l = 0; l < dc.extents(3); ++l) {
                    expected.push_back(idx);
                    idx++;
                }
            }
        }
    }

    auto dc_indices = get_indices<D>(dc);
    is_equal(dc_indices, expected);

    auto dd = broadcast<D>(d, d.extents());
    is_equal(dd.rank(), d.rank());
    is_equal(dd.size(), d.size());
    is_equal(dd.extents(), d.extents());
    is_equal(dd.strides(), d.strides());
    is_equal(dd.mod(), d.mod());
    auto dd_indices = get_indices<D>(dd);
    is_equal(dd_indices, d);
}

#ifdef __CUDACC__
void test_cuda() {
    const auto cuda = Device::CUDA;
    test_iterator_traits();
    test_make_strides_row_major<cuda>();
    test_view<cuda>();
    test_slice<cuda>();
    test_broadcast<cuda>();
}
#endif

void test_cpp() {
    const auto cpu = Device::CPU;
    test_iterator_traits();
    test_construct_host();
    test_eq();
    test_make_strides_row_major<cpu>();
    test_view<cpu>();
    test_slice<cpu>();
    // test_lambda_slices();
    // test_slices();
    test_broadcast<cpu>();
}

int main(int argc, char **argv) {
    test_cpp();

#ifdef __CUDACC__
    test_cuda();
#endif

    std::cout << argv[0] << ": " << num_passed << " passed / " << num_tests << " total" << std::endl;

    if (num_passed < num_tests) {
        return 1;
    }

    return 0;
}
