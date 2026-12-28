/**
 * @brief Tests that tiles divide the elements of an array without missing or repeating one
 */
#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#include <lofi/layout.hpp>
#include <lofi/test_helper.hpp>
#include <test/shared/tiled_matmul.hpp>

Layout create(const extent_type &extents) { return Layout::create(extents).value(); }

void test_view() {
    const Layout layout = create({5, 6, 7}).slice({{1, 5}, {0, 6}, {2, 5}}).value().transpose(0, 2).value();
    const auto view = View<3>::create(layout).value();
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 6; ++j) {
            for (size_t k = 0; k < 4; ++k) {
                is_equal((view[i, j, k]), layout.at(i, j, k).value());
            }
        }
    }
    is_equal(view.contains(2u, 5u, 3u), true);
    is_equal(view.contains(3u, 5u, 3u), false);
    is_equal(view.contains(2u, 6u, 3u), false);
    is_equal(view.contains(2u, 5u, 4u), false);

    is_equal(View<2>::create(layout).error().kind == LayoutError::Kind::WrongRank, true);
    is_equal(message(View<2>::create(layout).error()), "expected 2 dimensions, but got extents `[3,6,4]`");
}

void test_picture() {
    // The example in the documentation of Tiles
    const auto tiles = Tiles<2, 4>::create(create({4, 6})).value();
    is_equal(tiles.count(0), 2);
    is_equal(tiles.count(1), 2);

    std::vector<size_t> picture(24);
    for (size_t row = 0; row < 2; ++row) {
        for (size_t column = 0; column < 2; ++column) {
            const auto tile = tiles[row, column];
            tile.for_each([&](const size_t i, const size_t j) { picture[tile[i, j]] = row * 2 + column; });
        }
    }
    is_equal(picture, std::vector<size_t>({0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 2, 2, 2, 2, 3, 3}));

    const auto last = tiles[1u, 1u];
    is_equal(last.extents(0), 2);
    is_equal(last.extents(1), 2);
    is_equal((last[0u, 1u]), 17);
    is_equal(last.contains(1u, 1u), true);
    is_equal(last.contains(1u, 2u), false); // In the shape of a tile, but not in the array

    // There is nothing in tiles outside of the array
    size_t num_visits = 0;
    for (const auto &tile : {tiles[2u, 0u], tiles[0u, 2u], tiles[1000u, 1000u]}) {
        tile.for_each([&](size_t, size_t) { ++num_visits; });
        is_equal(tile.contains(0u, 0u), false);
    }
    is_equal(num_visits, 0);
}

template <size_t... Shape>
void check_tiles(const Layout &layout) {
    const auto tiles = Tiles<Shape...>::create(layout).value();
    std::vector<size_t> indexes;
    bool all_inside = true;
    for (size_t i = 0; i < tiles.count(0) + 1; ++i) {
        for (size_t j = 0; j < tiles.count(1) + 1; ++j) {
            for (size_t k = 0; k < tiles.count(2) + 1; ++k) {
                const auto tile = tiles[i, j, k];
                tile.for_each([&](const auto... position) {
                    indexes.push_back(tile[position...]);
                    all_inside = all_inside && tile.contains(position...);
                });
            }
        }
    }

    std::vector<size_t> expected(layout.begin(), layout.end());
    std::ranges::sort(indexes);
    std::ranges::sort(expected);
    is_equal(indexes, expected);
    is_equal(all_inside, true);
}

void test_all_elements() {
    // All kinds of strides
    const std::vector<Layout> layouts = {
        create({5, 6, 7}),
        create({5, 6, 7}).transpose(0, 2).value(),
        create({5, 6, 7}).slice({{1, 5}, {0, 6}, {2, 5}}).value(),
        create({1, 9, 1}),
        create({3, 1}).broadcast({2, 3, 4}).value(),
        Layout::create({3, 2, 4}, {-8, 4, -1}, 19).value(),
        create({4, 0, 3}),
    };
    for (const Layout &layout : layouts) {
        check_tiles<1, 1, 1>(layout);
        check_tiles<2, 3, 4>(layout);
        check_tiles<5, 6, 7>(layout);
        check_tiles<1, 6, 2>(layout);
        check_tiles<100, 1, 100>(layout);
    }
}

/**
 * @brief Tiles of tiles, like the parts of a block that each warp computes
 */
void test_tiles_of_tiles() {
    const std::vector<Layout> layouts = {
        create({9, 21}),
        create({21, 9}).transpose(0, 1).value(),
        create({30, 40}).slice({{4, 13}, {7, 28}}).value(),
    };
    for (const Layout &layout : layouts) {
        const auto tiles = Tiles<4, 12>::create(layout).value();
        std::vector<size_t> indexes;
        for (size_t block = 0; block < tiles.count(0) * tiles.count(1); ++block) {
            const auto parts = tiles[block / tiles.count(1), block % tiles.count(1)].divide<4, 6>();
            // Also the parts that are empty, because the tile is at the end
            for (size_t warp = 0; warp < 2; ++warp) {
                const auto smallest = parts[size_t{0}, warp].divide<2, 2>();
                for (size_t i = 0; i < 6; ++i) {
                    const auto part = smallest[i / 3, i % 3];
                    part.for_each([&](const size_t row, const size_t column) {
                        indexes.push_back(part[row, column]);
                        const ssize_t distance = static_cast<ssize_t>(row) * part.strides(0) +
                                                 static_cast<ssize_t>(column) * part.strides(1);
                        is_equal((part[row, column]), (part[0u, 0u] + static_cast<size_t>(distance)));
                    });
                }
            }
        }
        std::vector<size_t> expected(layout.begin(), layout.end());
        std::ranges::sort(indexes);
        std::ranges::sort(expected);
        is_equal(indexes, expected);
    }
}

/**
 * @brief An iterator has to give the same tiles as their indexes, and end after the last one
 */
template <size_t... Shape>
void check_along(const Layout &layout) {
    const auto tiles = Tiles<Shape...>::create(layout).value();
    std::vector<std::pair<size_t, size_t>> positions; // All inside of the shape, also if the array has ended
    const std::array shape{Shape...};
    for (size_t i = 0; i < shape[0] * shape[1]; ++i) {
        positions.emplace_back(i / shape[1], i % shape[1]);
    }
    const auto check = [&](const auto &range, const size_t count, const auto &expected) {
        size_t i = 0;
        for (const auto tile : range) {
            const auto same = expected(i++);
            is_equal(tile.extents(0), same.extents(0));
            is_equal(tile.extents(1), same.extents(1));
            for (const auto &[row, column] : positions) {
                is_equal(tile.contains(row, column), same.contains(row, column));
                if (same.contains(row, column)) {
                    is_equal((tile[row, column]), (same[row, column]));
                }
            }
        }
        is_equal(i, count);
    };
    // Also a row and a column of tiles that don't exist, and are therefore empty
    for (size_t row = 0; row <= tiles.count(0); ++row) {
        check(tiles.template along<1>(row), tiles.count(1), [&](const size_t i) { return tiles[row, i]; });
    }
    for (size_t column = 0; column <= tiles.count(1); ++column) {
        check(tiles.template along<0>(column), tiles.count(0), [&](const size_t i) { return tiles[i, column]; });
    }
}

void test_along() {
    const std::vector<Layout> layouts = {
        create({9, 21}),
        create({8, 24}), // Without smaller tiles at the end
        create({21, 9}).transpose(0, 1).value(),
        create({30, 40}).slice({{4, 13}, {7, 28}}).value(),
        create({1, 1}),
        create({0, 5}),
        create({5, 0}),
    };
    for (const Layout &layout : layouts) {
        check_along<4, 12>(layout);
        check_along<1, 1>(layout);
        check_along<64, 5>(layout);
    }

    // The middle axis of three
    const auto tiles = Tiles<2, 3, 4>::create(create({5, 7, 9})).value();
    size_t i = 0;
    for (const auto tile : tiles.along<1>(size_t{2}, size_t{1})) {
        const auto same = tiles[size_t{2}, i++, size_t{1}];
        is_equal((tile[0u, 0u, 0u]), (same[0u, 0u, 0u]));
        is_equal(tile.extents(0), size_t{1});
        is_equal(tile.extents(1), same.extents(1));
        is_equal(tile.extents(2), size_t{4});
    }
    is_equal(i, size_t{3});
}

void test_buffer() {
    TileBuffer<float, 3, 4, 2> buffer;
    is_equal(buffer.stride, 6);
    is_equal((&buffer[2u, 3u] - buffer.data), 15);
    is_equal((sizeof(TileBuffer<float, 4, 4>)), 64);
    is_equal(reinterpret_cast<size_t>(buffer.data) % 32, 0);
}

/**
 * @brief A position in a tile means the same in several arrays, also if one of them is broadcast
 */
void test_several_arrays() {
    const auto out = Tiles<2, 4>::create(create({5, 7})).value();
    const auto x = Tiles<2, 4>::create(create({5, 1}).broadcast({5, 7}).value()).value();
    const auto y = Tiles<2, 4>::create(create({7, 5}).transpose(0, 1).value()).value();

    // Like in a kernel: each block has a tile, and each thread has a position in it
    std::vector<size_t> sums(35);
    for (size_t block = 0; block < out.count(0) * out.count(1); ++block) {
        const size_t row = block / out.count(1);
        const size_t column = block % out.count(1);
        const auto out_tile = out[row, column];
        const auto x_tile = x[row, column];
        const auto y_tile = y[row, column];
        for (size_t thread = 0; thread < 8; ++thread) {
            const size_t i = thread / 4;
            const size_t j = thread % 4;
            if (out_tile.contains(i, j)) {
                sums[out_tile[i, j]] += 100 * x_tile[i, j] + y_tile[i, j];
            }
        }
    }

    std::vector<size_t> expected;
    for (size_t row = 0; row < 5; ++row) {
        for (size_t column = 0; column < 7; ++column) {
            expected.push_back(100 * row + column * 5 + row);
        }
    }
    is_equal(sums, expected);
}

void test_matmul() {
    std::vector<double> a_data(600);
    std::vector<double> b_data(600);
    for (size_t i = 0; i < 600; ++i) {
        a_data[i] = static_cast<double>(i * 7 % 11) - 5;
        b_data[i] = static_cast<double>(i * 5 % 13) - 6;
    }

    const auto check = [&](const Layout &a, const Layout &b) {
        const Layout c = create({a.extents(0), b.extents(1)});
        std::vector<double> expected(c.size(), 1);
        for (size_t i = 0; i < a.extents(0); ++i) {
            for (size_t j = 0; j < b.extents(1); ++j) {
                for (size_t k = 0; k < a.extents(1); ++k) {
                    expected[*c.at(i, j)] += a_data[*a.at(i, k)] * b_data[*b.at(k, j)];
                }
            }
        }

        std::vector<double> actual(c.size(), 1);
        tiled_matmul(actual.data(), a_data.data(), b_data.data(), *Tiles<8, 8>::create(c), *Tiles<8, 8>::create(a),
                     *Tiles<8, 8>::create(b));
        is_equal(actual, expected);
    };
    check(create({16, 8}), create({8, 24}));
    check(create({17, 9}), create({9, 23})); // One more or less than whole tiles
    check(create({1, 20}), create({20, 1}));
    check(create({9, 17}).transpose(0, 1).value(), create({23, 9}).transpose(0, 1).value());

    // Matrices that BLAS can't read: gaps in both directions, and repeated rows
    check(create({12, 10, 2}).select(2, 1).value(), create({10, 15, 3}).select(2, 0).value());
    check(create({1, 10}).broadcast({12, 10}).value(), create({10, 15}));
}

void test_is_compact() {
    const Layout a = create({4, 3});
    is_equal(a.is_compact(), true);
    is_equal(a.slice({{1, 3}})->is_compact(), true);
    is_equal(a.slice({{0, 4}, {0, 2}})->is_compact(), false);
    is_equal(a.slice({{2, 3}, {0, 2}})->is_compact(), true); // Only one row, so there is no gap
    is_equal(a.transpose(0, 1)->is_compact(), false);
    is_equal(create({1, 3}).broadcast({2, 3})->is_compact(), false);
    is_equal(a.slice({{2, 2}})->is_compact(), true);
    is_equal(Layout().is_compact(), true);
}

int main(int, char **argv) {
    test_tiles_of_tiles();
    test_along();
    test_buffer();
    test_view();
    test_picture();
    test_all_elements();
    test_several_arrays();
    test_matmul();
    test_is_compact();
    return report_results(argv[0]);
}
