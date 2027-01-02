/**
 * @brief Tests of the example that recognizes digits, except for its training, see test/pytorch/compare_digits.py
 */
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#include <examples/digits.hpp>
#include <lofi/test_helper.hpp>

void write(const std::filesystem::path &path, const std::vector<uint8_t> &header, const std::vector<uint8_t> &data) {
    std::ofstream file(path, std::ios::binary);
    for (const auto &bytes : {header, data}) {
        file.write(reinterpret_cast<const char *>(bytes.data()), std::ssize(bytes));
    }
}

void test_files() {
    const auto folder = std::filesystem::temp_directory_path() / ("lofi_digits_" + std::to_string(getpid()));
    std::filesystem::create_directory(folder);
    std::vector<uint8_t> pixels(3 * 28 * 28);
    pixels[2 * 28 * 28 + 28 + 5] = 255; // Image 2, row 1, column 5
    pixels[1 * 28 * 28] = 51;
    const std::vector<uint8_t> images_header = {0, 0, 8, 3, 0, 0, 0, 3, 0, 0, 0, 28, 0, 0, 0, 28};
    const std::vector<uint8_t> labels_header = {0, 0, 8, 1, 0, 0, 0, 3};
    write(folder / "t10k-images-idx3-ubyte", images_header, pixels);
    write(folder / "t10k-labels-idx1-ubyte", labels_header, {7, 0, 9});

    const Digits digits(folder, "t10k");
    is_equal(digits.size(), size_t{3});
    is_equal(digits.labels(std::array<size_t, 2>{2, 0}), Tensor<size_t>({2}, {9, 7}));
    const auto images = digits.images(std::array<size_t, 2>{2, 1});
    is_equal(images.extents(), extent_type({2, 1, 28, 28}));
    is_equal(images.at(0, 0, 1, 5), 1.f);
    is_close(images.at(1, 0, 0, 0), 0.2f);
    is_close(images.sum().item(), 1.2f);

    throws_exception(std::runtime_error, Digits(folder, "train")); // There are no such files
    write(folder / "t10k-labels-idx1-ubyte", labels_header, {7, 0});
    throws_exception(std::runtime_error, Digits(folder, "t10k")); // A part is missing
    write(folder / "t10k-labels-idx1-ubyte", {0, 0, 8, 1, 0, 0, 0, 2}, {7, 0});
    throws_exception(std::runtime_error, Digits(folder, "t10k")); // Fewer labels than images
    write(folder / "t10k-labels-idx1-ubyte", {0x1f, 0x8b, 8, 0}, {1, 2, 3, 4, 5, 6});
    throws_exception(std::runtime_error, Digits(folder, "t10k")); // Still packed
    std::filesystem::remove_all(folder);
}

void test_model() {
    std::mt19937 gen(1);
    DigitsModel<float> model({.channels = 2, .hidden = 8}, gen);
    const auto images = Tensor<float>::randn({3, 1, 28, 28}, gen);
    is_equal(model(images).extents(), extent_type({3, 10}));

    // Without dropout, an image always gets the same answer, also next to others
    model.eval();
    is_close(model(images.slice({{1, 2}})), model(images).slice({{1, 2}}).copy());

    size_t num_parameters = 0;
    for (const auto &parameter : DigitsModel<float>({}, gen).parameters()) {
        num_parameters += parameter.size();
    }
    is_equal(num_parameters, size_t{1199882}); // Like the example of PyTorch
}

int main(int, char **argv) {
    test_files();
    test_model();

    return report_results(argv[0]);
}
