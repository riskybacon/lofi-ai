#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <ranges>
#include <source_location>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <lofi/layout.hpp>
#include <lofi/loops.hpp>
#include <lofi/test_helper.hpp>

using std::views::iota;

// Layouts that are known to be right
Layout create(const extent_type &extents) { return Layout::create(extents).value(); }

Layout create(const extent_type &extents, const stride_type &strides, const ssize_t offset) {
    return Layout::create(extents, strides, offset).value();
}

template <typename T>
void is_error(const LayoutError::Kind kind, const lofi::Result<T> &result, const std::source_location loc) {
    is_equal_helper(!result && result.error().kind == kind, true, loc.file_name(), loc.line());
}

#define is_error(kind, result) is_error(LayoutError::Kind::kind, result, std::source_location::current())

void test_dims() {
    Dims<size_t> a{2, 3, 4};
    is_equal(a.size(), 3);
    is_equal(a, std::vector<size_t>({2, 3, 4}));
    is_equal(a, Dims<size_t>(std::vector<size_t>({2, 3, 4})));

    auto b = a;
    b[1] = 7;
    is_equal(a[1], 3);
    not_equal(a, b);

    // Values that were cut off don't come back
    b.resize(1);
    b.resize(3);
    is_equal(b, std::vector<size_t>({2, 0, 0}));

    // Values that don't fit are left out, which every function that makes a layout reports
    is_equal(Dims<size_t>({1, 2, 3, 4, 5, 6}).too_long(), true);
    is_equal(Dims<size_t>({1, 2, 3, 4, 5, 6}).size(), MAX_RANK);
    is_equal(Dims<size_t>({1, 2, 3, 4, 5}).too_long(), false);
    is_error(TooManyDimensions, Layout::create({1, 2, 3, 4, 5, 6}));
}

void test_copy() {
    // A copy must not depend on the original
    Layout a = create({2, 3});
    {
        const Layout b = create({4, 5, 6});
        a = b;
    }
    is_equal(a, create({4, 5, 6}));
    is_equal(a, iota(0u, 4u * 5u * 6u));
}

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

void test_eq() {
    Layout a = create({2, 3, 4});
    Layout b = create({2, 3, 4});
    Layout c = create({1, 2});

    is_equal(a, b);
    not_equal(a, c);
}

void test_make_strides_row_major() {
    const std::vector<size_t> a_extents{2, 3, 4};
    const std::vector<ssize_t> a_expected_strides{12, 4, 1};
    const auto a_strides = make_strides_row_major(a_extents);
    is_equal(a_strides, a_expected_strides);

    const std::vector<size_t> b_extents{3, 1, 1};
    const std::vector<ssize_t> b_expected_strides{1, 0, 0};
    const auto b_strides = make_strides_row_major(b_extents);
    is_equal(b_strides, b_expected_strides);

    const std::vector<size_t> c_extents{4, 3, 1, 1};
    const std::vector<ssize_t> c_expected_strides{3, 1, 0, 0};
    const auto c_strides = make_strides_row_major(c_extents);
    is_equal(c_strides, c_expected_strides);

    const std::vector<size_t> d_extents{1, 2, 3};
    const std::vector<ssize_t> d_expected_strides{0, 3, 1};
    const auto d_strides = make_strides_row_major(d_extents);
    is_equal(d_strides, d_expected_strides);
}

void test_construct() {
    const Layout a = create({3, 4, 5, 6});
    const Layout b = create({3, 4, 5, 6}, {120, 30, 6, 1}, 0);
    is_equal(a, b);
    is_equal(a.rank(), 4);
    is_equal(a.size(), 3 * 4 * 5 * 6);
    is_equal(a.offset(), 0);
    is_equal(a.required_size(), a.size());
    is_equal(a, iota(0u, a.size()));
}

void test_required_size() {
    const Layout a = create({4, 3});
    is_equal(a.required_size(), 12);

    // Up to the last element of the slice, including the ones before it
    is_equal(a.slice({{1, 3}, {0, 2}}).value().required_size(), 8);
    is_equal(a.slice({{3, 4}, {2, 3}}).value().required_size(), 12);
    is_equal(a.slice({{4, 4}}).value().required_size(), 0);

    // Repeated elements are only needed once
    is_equal(create({3}).broadcast({1000, 3}).value().required_size(), 3);

    // Backwards, starting from the last element
    const Layout reversed = create({4}, {-1}, 3);
    is_equal(reversed, std::vector<size_t>({3, 2, 1, 0}));
    is_equal(reversed.required_size(), 4);
    is_error(BelowZero, Layout::create({4}, {-1}, 2));
    is_error(BelowZero, Layout::create({4}, {1}, -1));
    is_error(DifferentRanks, Layout::create({4, 3}, {1}, 0));

    // More elements than fit in an int
    is_equal(create({1}).broadcast({70000, 70000}).value().size(), 4900000000u);
}

void test_view() {
    const Layout a = create({2, 3, 4});
    const auto b = a.view({2, 3, 4}).value();
    is_equal(a, b);

    const auto c = a.view({6, 4}).value();
    const Layout c_expected = create({6u, 4u}, {4, 1}, 0);
    is_equal(c, c_expected);

    const auto d = create({6, 4});
    const auto e = d.view({2, 3, 4}).value();
    const Layout e_expected = create({2u, 3u, 4u}, {12, 4, 1}, 0);
    is_equal(e, e_expected);

    is_error(WrongSize, a.view({999999}));

    // Whole rows are next to each other, so they can be flattened
    const Layout f = create({4, 5});
    is_equal(f.slice({{1, 3}}).value().view({10}).value(), iota(5u, 15u));
    is_equal(f.slice({{1, 3}}).value().view({5, 2}).value(), iota(5u, 15u));

    // Parts of rows have gaps between them
    const auto g = f.slice({{1, 3}, {1, 3}}).value();
    is_error(NeedsCopy, g.view({4}));
    is_equal(g.view({2, 1, 2}).value(), std::vector<size_t>({6, 7, 11, 12}));

    // Every row can still be divided, just not joined with the next one
    const auto h = create({3, 8}).slice({{0, 3}, {0, 6}}).value();
    is_equal(h.view({3, 2, 3}).value().strides(), std::vector<ssize_t>({8, 3, 1}));
    is_error(NeedsCopy, h.view({2, 9}));

    // A single column has a stride
    is_equal(f.slice({{0, 4}, {2, 3}}).value().view({4}).value(), std::vector<size_t>({2, 7, 12, 17}));
    is_equal(f.slice({{0, 4}, {2, 3}}).value().view({2, 2}).value(), std::vector<size_t>({2, 7, 12, 17}));

    // Repeated elements
    is_equal(create({3, 1}).broadcast({3, 4}).value().view({3, 2, 2}).value().strides(),
             std::vector<ssize_t>({1, 0, 0}));
    is_error(NeedsCopy, create({3, 1}).broadcast({3, 4}).value().view({12}));
    is_error(NeedsCopy, create({4}).broadcast({3, 4}).value().view({12}));
    is_equal(create({1}).broadcast({3, 4}).value().view({12}).value(), std::vector<size_t>(12, 0));

    // Dimensions of size 1, scalars and empty layouts
    is_equal(create({1, 6, 1}).view({2, 1, 3}).value(), iota(0u, 6u));
    is_equal(create({1, 1}).view({1}).value(), iota(0u, 1u));
    is_equal(create({1, 1}).view(extent_type()).value().rank(), 0);
    is_equal(f.slice({{2, 2}}).value().view({5, 0}).value().size(), 0);
}

void test_slice() {
    Layout a = create({2, 3, 4});

    auto a00 = a.slice({{0u, 1u}, {0u, 3u}, {0u, 4u}}).value();
    is_equal(a00.rank(), 3);
    is_equal(a00.size(), 3 * 4);
    is_equal(a00.offset(), 0);
    is_equal(a00.extents(), std::vector<size_t>({1, 3, 4}));
    is_equal(a00.strides(), std::vector<ssize_t>({12, 4, 1}));
    is_equal(a00, iota(0u, a.size() / 2));

    auto a00_view = a00.squeeze({0}).value();
    is_equal(a00_view.rank(), 2);
    is_equal(a00_view.size(), 3 * 4);
    is_equal(a00_view.offset(), 0);
    is_equal(a00_view.extents(), std::vector<size_t>({3, 4}));
    is_equal(a00_view.strides(), std::vector<ssize_t>({4, 1}));
    is_equal(a00_view, iota(0u, a.size() / 2));

    auto a01 = a.slice({{1u, 2u}, {0u, 3u}, {0u, 4u}}).value();
    is_equal(a01.rank(), 3);
    is_equal(a01.size(), 3 * 4);
    is_equal(a01.offset(), 12);
    is_equal(a01.extents(), std::vector<size_t>({1, 3, 4}));
    is_equal(a01.strides(), std::vector<ssize_t>({12, 4, 1}));
    is_equal(a01, iota(a.size() / 2, a.size()));

    auto a01_view = a01.squeeze();

    is_equal(a01_view.rank(), 2);
    is_equal(a01_view.size(), 3 * 4);
    is_equal(a01_view.offset(), 12);
    is_equal(a01_view.extents(), std::vector<size_t>({3, 4}));
    is_equal(a01_view.strides(), std::vector<ssize_t>({4, 1}));
    is_equal(a01_view, iota(a.size() / 2, a.size()));

    Layout b = create({10, 2, 3});

    auto b10 = b.slice({{0u, 10u}, {0u, 1u}, {0u, 3u}}).value();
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

    is_equal(b10, expected_indexes_b10);

    auto b10_view = b10.squeeze();
    is_equal(b10_view.rank(), 2);
    is_equal(b10_view.size(), 10 * 3);
    is_equal(b10_view.offset(), 0);
    is_equal(b10_view.extents(), std::vector<size_t>({10, 3}));
    is_equal(b10_view.strides(), std::vector<ssize_t>({6, 1}));
    is_equal(b10_view, expected_indexes_b10);

    auto b11 = b.slice({{0u, 10u}, {1u, 2u}, {0u, 3u}}).value();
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

    is_equal(b11, expected_indexes_b11);

    auto b11_view = b11.squeeze();
    is_equal(b11_view.rank(), 2);
    is_equal(b11_view.size(), 10 * 3);
    is_equal(b11_view.offset(), 3);
    is_equal(b11_view.extents(), std::vector<size_t>({10, 3}));
    is_equal(b11_view.strides(), std::vector<ssize_t>({6, 1}));
    is_equal(b11_view, expected_indexes_b11);

    auto b20 = b.slice({{0u, 10u}, {0u, 2u}, {0u, 1u}}).value();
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

    is_equal(b20, expected_indexes_b20);

    auto b20_view = b20.squeeze({2}).value();
    is_equal(b20_view.rank(), 2);
    is_equal(b20_view.size(), 10 * 2);
    is_equal(b20_view.offset(), 0);
    is_equal(b20_view.extents(), std::vector<size_t>({10, 2}));
    is_equal(b20_view.strides(), std::vector<ssize_t>({6, 3}));
    is_equal(b20_view, expected_indexes_b20);

    auto b21 = b.slice({{0u, 10u}, {0u, 2u}, {1u, 2u}}).value();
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

    auto b21_view = b21.squeeze({2}).value();
    is_equal(b21_view.rank(), 2);
    is_equal(b21_view.size(), 10 * 2);
    is_equal(b21_view.offset(), 1);
    is_equal(b21_view.extents(), std::vector<size_t>({10, 2}));
    is_equal(b21_view.strides(), std::vector<ssize_t>({6, 3}));
    is_equal(b21_view, expected_indexes_b21);

    auto b22 = b.slice({{4u, 10u}, {0u, 2u}, {1u, 3u}}).value();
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
    is_equal(b22, expected_indexes_b22);

    auto b23_view = b.slice({{1u, 2u}}).value().squeeze({0}).value();
    is_equal(b23_view.rank(), 2);
    is_equal(b23_view.size(), 2 * 3);
    is_equal(b23_view.offset(), 6);
    is_equal(b23_view.extents(), std::vector<size_t>({2, 3}));
    is_equal(b23_view.strides(), std::vector<ssize_t>({3, 1}));
    is_equal(b23_view, iota(6u, 6u * 2u));

    is_error(WrongNumberOfIndexes, b.slice({{0u, 10u}, {0u, 2u}, {0u, 1u}, {0u, 1u}}));
}

void test_slice_bounds() {
    const Layout a = create({4, 3});

    is_error(WrongRange, a.slice({{2, 6}}));
    is_error(WrongRange, a.slice({{0, 4}, {0, 4}}));
    is_error(WrongRange, a.slice({{5, 5}}));
    is_error(WrongRange, a.slice({{3, 2}}));

    // A slice of a slice is limited by the slice, not by the original layout
    const auto b = a.slice({{1, 3}}).value();
    is_equal(b, iota(3u, 9u));
    is_equal(b.slice({{1, 2}}).value(), iota(6u, 9u));
    is_error(WrongRange, b.slice({{1, 3}}));

    // Empty slices are allowed, and have nothing to iterate over
    const auto c = a.slice({{2, 2}}).value();
    is_equal(c.size(), 0);
    is_equal(c, std::vector<size_t>());
    is_equal(a.slice({{4, 4}}).value(), std::vector<size_t>());
}

void test_select() {
    // The rows and the columns of a 2 x 3 layout
    const Layout a = create({2, 3});
    is_equal(a.select(0, 1).value(), std::vector<size_t>({3, 4, 5}));
    is_equal(a.select(0, 1).value().extents(), std::vector<size_t>({3}));
    is_equal(a.select(1, 2).value(), std::vector<size_t>({2, 5}));
    is_equal(a.select(0, 1, KeepDim::True).value().extents(), std::vector<size_t>({1, 3}));

    // The last axis of a 2 x 3 x 4 layout
    const Layout b = create({2, 3, 4});
    for (size_t i = 0; i < b.extents(2); ++i) {
        const Layout b_i = b.select(2, i, KeepDim::True).value();
        is_equal(b_i.extents(), std::vector<size_t>({2, 3, 1}));
        is_equal(b_i, std::vector<size_t>({i, i + 4, i + 8, i + 12, i + 16, i + 20}));
        is_equal(b.select(2, i).value().extents(), std::vector<size_t>({2, 3}));
    }

    // Other dimensions of size 1 are kept
    is_equal(create({3, 1, 1}).select(0, 2).value().extents(), std::vector<size_t>({1, 1}));

    is_error(WrongIndex, a.select(0, 2));
    is_error(WrongAxis, a.select(2, 0));
}

void test_has_repeats() {
    is_equal(create({2, 3}).has_repeats(), false);
    is_equal(create({1, 3}).has_repeats(), false);
    is_equal(create({1, 3}).broadcast({2, 3}).value().has_repeats(), true);
    is_equal(create({3, 0}).has_repeats(), false);
}

void test_broadcast() {
    Layout a = create({1});
    auto ab = a.broadcast({10}).value();
    std::vector<size_t> expected;
    expected.resize(10);
    std::fill(std::begin(expected), std::end(expected), 0);
    is_equal(ab.rank(), 1);
    is_equal(ab.size(), 10);
    is_equal(ab.extents(), std::vector<size_t>({10}));
    is_equal(ab.strides(), std::vector<ssize_t>({0}));
    is_equal(ab.required_size(), 1);
    is_equal(ab, expected);

    auto ac = a.broadcast({10, 1}).value();
    is_equal(ac.rank(), 2);
    is_equal(ac.size(), 10);
    is_equal(ac.extents(), std::vector<size_t>({10, 1}));
    is_equal(ac.strides(), std::vector<ssize_t>({0, 0}));
    is_equal(ac.required_size(), 1);
    is_equal(ac, expected);

    Layout b = create({3});
    auto bb = b.broadcast({4, 3}).value();
    is_equal(bb.rank(), 2);
    is_equal(bb.size(), 12);
    is_equal(bb.extents(), std::vector<size_t>({4, 3}));
    is_equal(bb.strides(), std::vector<ssize_t>({0, 1}));
    is_equal(bb.required_size(), 3);

    expected.clear();
    for (size_t i = 0; i < bb.extents(0); ++i) {
        for (size_t j = 0; j < bb.extents(1); ++j) {
            expected.push_back(j);
        }
    }

    is_equal(bb, expected);

    Layout c = create({3, 1, 1});
    auto cb = c.broadcast({3, 4, 5}).value();
    is_equal(cb.rank(), 3);
    is_equal(cb.size(), 3 * 4 * 5);
    is_equal(cb.extents(), std::vector<size_t>({3, 4, 5}));
    is_equal(cb.strides(), std::vector<ssize_t>({1, 0, 0}));
    is_equal(cb.required_size(), 3);

    expected.clear();
    for (size_t i = 0; i < cb.extents(0); ++i) {
        for (size_t j = 0; j < cb.extents(1); ++j) {
            for (size_t k = 0; k < cb.extents(2); ++k) {
                expected.push_back(i);
            }
        }
    }

    is_equal(cb, expected);

    Layout d = create({3, 4, 5});
    is_error(CannotBroadcast, d.broadcast({4, 5}));
    is_error(CannotBroadcast, d.broadcast({12, 5}));
    is_error(CannotBroadcast, d.broadcast({3, 4, 5, 6}));
    is_error(CannotBroadcast, d.broadcast({3, 4, 5, 1}));

    auto db = d.broadcast({1, 3, 4, 5}).value();
    is_equal(db.rank(), 4);
    is_equal(db.size(), 3 * 4 * 5);
    is_equal(db.extents(), std::vector<size_t>({1, 3, 4, 5}));
    is_equal(db.strides(), std::vector<ssize_t>({0, 20, 5, 1}));
    is_equal(db.required_size(), 3 * 4 * 5);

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

    is_equal(db, expected);

    auto dc = d.broadcast({2, 3, 4, 5}).value();
    is_equal(dc.rank(), 4);
    is_equal(dc.size(), 2 * 3 * 4 * 5);
    is_equal(dc.extents(), std::vector<size_t>({2, 3, 4, 5}));
    is_equal(dc.strides(), std::vector<ssize_t>({0, 20, 5, 1}));
    is_equal(dc.required_size(), 3 * 4 * 5);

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

    is_equal(dc, expected);

    auto dd = d.broadcast(d.extents()).value();
    is_equal(dd.rank(), d.rank());
    is_equal(dd.size(), d.size());
    is_equal(dd.extents(), d.extents());
    is_equal(dd.strides(), d.strides());
    is_equal(dd.required_size(), d.required_size());
    is_equal(dd, d);

    // A slice of size 1 still has the stride of the original layout, but must be repeated
    const auto row = create({4, 3}).slice({{1, 2}}).value();
    is_equal(row.broadcast({2, 3}).value(), std::vector<size_t>({3, 4, 5, 3, 4, 5}));
    const auto col = create({4, 3}).slice({{0, 4}, {1, 2}}).value();
    is_equal(col.broadcast({4, 2}).value(), std::vector<size_t>({1, 1, 4, 4, 7, 7, 10, 10}));

    // Broadcasting can't make a dimension smaller
    is_error(CannotBroadcast, create({3}).broadcast({1}));
    is_error(CannotBroadcast, create({4, 3}).broadcast({4, 1}));

    // An empty layout has no element to repeat
    const auto empty = create({4, 3}).slice({{4, 4}}).value();
    is_error(CannotBroadcast, empty.broadcast({1, 3}));
    is_equal(create({1, 3}).broadcast({0, 3}).value().size(), 0);
    is_equal(broadcast_extents({0, 3}, {1, 1}).value(), std::vector<size_t>({0, 3}));
}

void test_squeeze() {
    const Layout a = create({1, 4, 1, 3});
    is_equal(a.squeeze().extents(), std::vector<size_t>({4, 3}));
    is_equal(a.squeeze({0}).value().extents(), std::vector<size_t>({4, 1, 3}));
    is_equal(a.squeeze({0, 2}).value(), a.squeeze());
    is_equal(a.squeeze({}).value(), a);

    // Dimensions of another size are kept
    is_equal(a.squeeze({1}).value(), a);
    is_equal(a.squeeze({0, 1}).value().extents(), std::vector<size_t>({4, 1, 3}));

    is_error(WrongAxis, a.squeeze({4}));
}

void test_transpose() {
    const Layout a = create({2, 3});
    const auto b = a.transpose(0, 1).value();
    is_equal(b.extents(), std::vector<size_t>({3, 2}));
    is_equal(b, std::vector<size_t>({0, 3, 1, 4, 2, 5}));
    is_equal(b.transpose(1, 0).value(), a);

    // Split the last dimension of (tokens, channels) into heads, and put the heads first
    const auto heads = create({3, 4}).view({3, 2, 2}).value().transpose(0, 1).value();
    is_equal(heads.extents(), std::vector<size_t>({2, 3, 2}));
    is_equal(heads, std::vector<size_t>({0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11}));

    // Joining the heads again needs the original order, or a copy
    is_equal(heads.transpose(0, 1).value().view({3, 4}).value(), create({3, 4}));
    is_error(NeedsCopy, heads.view({3, 4}));

    is_error(WrongAxis, a.transpose(0, 2));
}

void test_at() {
    const Layout a = create({4, 3});
    is_equal(a.at(0, 0).value(), 0);
    is_equal(a.at(3, 2).value(), 11);

    // Agrees with iterating, also for a view of a view
    const auto b = a.slice({{1, 4}, {0, 2}}).value().transpose(0, 1).value();
    auto itr = b.begin();
    for (size_t i = 0; i < b.extents(0); ++i) {
        for (size_t j = 0; j < b.extents(1); ++j) {
            is_equal(b.at(i, j).value(), *itr++);
        }
    }

    is_error(WrongIndex, a.at(4, 0));
    is_error(WrongIndex, a.at(0, 3));
    is_error(WrongIndex, a.at(-1, 0));
    is_error(WrongIndex, b.at(2, 0));
    is_error(WrongIndex, a.slice({{2, 2}}).value().at(0, 0));
    is_error(WrongNumberOfIndexes, a.at(1));
    is_error(WrongNumberOfIndexes, a.at(1, 1, 1));
}

/**
 * @brief Numbers that are too large must be an error. If they overflowed, an index could be outside of the buffer.
 */
void test_overflow() {
    const size_t large = size_t{1} << 32;
    is_error(TooManyElements, Layout::create({large, large}));
    is_error(TooManyElements, Layout::create({large, large, 3}));
    is_error(TooManyElements, Layout::create({large, large / 2}));
    is_equal(create({large, large / 4}).required_size(), size_t{1} << 62);
    is_error(TooManyElements, create({1}).broadcast({large, large}));
    is_error(TooManyElements, create({6}).view({large, large, 6}));
    is_equal(create({large, large, 0}).size(), 0);

    const ssize_t max = std::numeric_limits<ssize_t>::max();
    is_equal(create({2}, {max - 1}, 0).required_size(), static_cast<size_t>(max));
    is_error(TooManyElements, Layout::create({3}, {max - 1}, 0));
    is_error(TooManyElements, Layout::create({2}, {max - 1}, 2));
    is_error(TooManyElements, Layout::create({2, 2}, {max - 1, max - 1}, 0));
    is_error(TooManyElements, Layout::create({3}, {-max}, 0));
    is_error(BelowZero, Layout::create({2, 2}, {-3, 5}, 2));
}

/**
 * @brief On the CPU, an error becomes an exception that explains it
 */
void test_or_throw() {
    const Layout a = create({4, 3});
    is_equal(or_throw(a.transpose(0, 1)), a.transpose(0, 1).value());
    throws_exception(std::invalid_argument, or_throw(a.transpose(0, 2)));
    throws_exception(std::out_of_range, or_throw(a.at(4, 0)));

    is_equal(message(a.at(-1, 0).error()), "index -1 is out of range for axis 0 of extents `[4,3]`");
    is_equal(message(a.slice({{0, 4}, {2, 5}}).error()), "slice: 2 to 5 is not a range of axis 1 of extents `[4,3]`");
    is_equal(message(a.broadcast({4, 1}).error()), "cannot broadcast from `[4,3]` to `[4,1]`");
    is_equal(message(a.transpose(0, 1).value().view({12}).error()),
             "cannot view extents `[3,4]` as `[12]` without copying the elements");
}

// Layouts also work at compile time, where any mistake with memory would be an error
static_assert([] {
    const auto columns = Layout::create({4, 3}).value().transpose(0, 1).value().slice({{1, 3}}).value();
    size_t sum = 0;
    for (const size_t index : columns) {
        sum += index;
    }
    return sum == (1 + 4 + 7 + 10) + (2 + 5 + 8 + 11) && !columns.view({8});
}());

void test_for_each_row() {
    const Layout a = create({3, 4, 5});

    // Must visit the same indexes as the iterators, in the same order
    const std::vector<Layout> views = {
        a,
        a.transpose(0, 2).value(),
        a.transpose(0, 1).value(),
        a.slice({{1, 3}, {0, 4}, {1, 4}}).value(),
        a.slice({{0, 3}, {2, 3}}).value(),
        a.slice({{2, 3}, {3, 4}, {4, 5}}).value(),
        a.slice({{1, 1}}).value(),
        a.view({60}).value(),
        a.view({12, 5, 1}).value(),
        a.slice({{1, 2}}).value().broadcast({6, 4, 5}).value(),
        create({3, 1}).broadcast({2, 3, 4}).value(),
        create({3, 2, 4}, {-8, 4, -1}, 19),
        create({3, 3, 3, 3, 3}).slice({{0, 2}, {0, 2}, {0, 2}, {0, 2}, {0, 2}}).value(),
        create(extent_type()),
    };
    for (const auto &view : views) {
        std::vector<size_t> view_idxs;
        std::vector<size_t> row_major_idxs;
        for_each_row({view, create(view.extents())}, [&](const auto &offsets, const auto &strides, const size_t n) {
            for (size_t i = 0; i < n; ++i) {
                view_idxs.push_back(offsets[0] + i * strides[0]);
                row_major_idxs.push_back(offsets[1] + i * strides[1]);
            }
        });
        is_equal(view_idxs, view);
        is_equal(row_major_idxs, iota(size_t(0), view.size()));
    }

    // Everything without gaps is one row, and so are repeated dimensions next to each other
    const auto count_rows = [](const Layout &layout) {
        size_t rows = 0;
        for_each_row({layout}, [&rows](const auto &, const auto &, size_t) { ++rows; });
        return rows;
    };
    is_equal(count_rows(a), 1);
    is_equal(count_rows(create({64, 1})), 1);
    is_equal(count_rows(create({1}).broadcast({4, 5}).value()), 1);
    is_equal(count_rows(a.slice({{0, 3}, {0, 4}, {0, 4}}).value()), 12);

    throws_exception(std::invalid_argument, for_each_row({a, create({60})}, [](auto &, auto &, size_t) {}));
}

void test_for_each_element() {
    // Without gaps, and with other strides
    std::vector<int> x(6);
    const std::vector<int> y = {1, 2, 3, 4, 5, 6};
    const auto add = [](int &x, const int &y) { x += y; };
    for_each_element(add, Elements{x.data(), create({2, 3})}, Elements{y.data(), create({2, 3})});
    is_equal(x, y);
    for_each_element(add, Elements{x.data(), create({3, 2}).transpose(0, 1).value()},
                     Elements{y.data(), create({2, 3})});
    is_equal(x, std::vector<int>({2, 6, 5, 9, 8, 12}));

    // The sum, because all elements of the broadcast layout are the same one
    int sum = 0;
    for_each_element(add, Elements{&sum, create({1}).broadcast({2, 3}).value()}, Elements{y.data(), create({2, 3})});
    is_equal(sum, 21);
}

void test_for_each_element_parallel() {
    omp_set_num_threads(3); // Also if this computer has only one core
    const Layout a = create({20, 7, 30});
    const std::vector<Layout> layouts = {
        a,
        a.transpose(0, 2).value(),
        a.slice({{1, 19}, {0, 5}, {3, 28}}).value(),
        a.view({1, 4200, 1}).value(),
        create({2, 3}),
        create({0, 2000}),
    };
    for (const auto &layout : layouts) {
        // Each element must be visited once, with the right element of the other array
        std::vector<size_t> visits(a.size());
        std::vector<size_t> positions(a.size());
        for (size_t i = 0; const size_t idx : layout) {
            positions[idx] = i++;
        }
        std::vector<size_t> out(layout.size(), -1);
        for_each_element_parallel(
            [](size_t &out, const size_t &position, size_t &visits) {
                out = position;
                ++visits;
            },
            Elements{out.data(), create(layout.extents())}, Elements{positions.data(), layout},
            Elements{visits.data(), layout});
        is_equal(out, iota(size_t{0}, layout.size()));
        is_equal(std::accumulate(visits.begin(), visits.end(), size_t{0}), layout.size());
        is_equal(layout.size() == 0 ? 0 : *std::ranges::max_element(visits), layout.size() == 0 ? 0 : 1);
    }
}

int main(int argc, char **argv) {
    test_dims();
    test_copy();
    test_iterator_traits();
    test_make_strides_row_major();
    test_eq();
    test_construct();
    test_required_size();
    test_view();
    test_slice();
    test_slice_bounds();
    test_select();
    test_has_repeats();
    test_broadcast();
    test_squeeze();
    test_transpose();
    test_at();
    test_overflow();
    test_or_throw();
    test_for_each_row();
    test_for_each_element();
    test_for_each_element_parallel();
    return report_results(argv[0]);
}