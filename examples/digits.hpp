/**
 * @brief Images of handwritten digits, and a model that recognizes them
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <random>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <lofi/nn.hpp>

inline constexpr size_t digit_size = 28; //< The rows and the columns of an image

/**
 * @brief The images of MNIST, with one byte for each pixel, and which digit each of them shows
 */
class Digits {
    std::vector<uint8_t> pixels_;
    std::vector<uint8_t> labels_;

    /**
     * @brief Read a file of MNIST
     *
     * It starts with the number 0x0800 + the number of dimensions. Their sizes follow, and then the elements.
     */
    static std::vector<uint8_t> read(const std::filesystem::path &path, const std::vector<size_t> &sizes_of_element) {
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            throw std::runtime_error(std::format("Can't read `{}`", path.string()));
        }
        const auto read_number = [&file] {
            std::array<uint8_t, 4> bytes{}; // The first one is the most significant
            file.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
            return size_t{bytes[0]} << 24 | size_t{bytes[1]} << 16 | size_t{bytes[2]} << 8 | size_t{bytes[3]};
        };
        bool fits = read_number() == 0x0801 + sizes_of_element.size();
        size_t num_bytes = read_number();
        for (const size_t size : sizes_of_element) {
            fits = fits && read_number() == size;
            num_bytes *= size;
        }
        const std::vector<uint8_t> out(std::istreambuf_iterator<char>(file), {});
        if (!fits || out.size() != num_bytes) {
            throw std::runtime_error(std::format("`{}` isn't a file of MNIST, or a part of it is missing. It has to be "
                                                 "unpacked.",
                                                 path.string()));
        }
        return out;
    }

  public:
    /**
     * @param folder The files of MNIST, unpacked
     * @param part "train", or "t10k" for the 10,000 test images
     */
    Digits(const std::filesystem::path &folder, const std::string_view part)
        : pixels_(read(folder / std::format("{}-images-idx3-ubyte", part), {digit_size, digit_size})),
          labels_(read(folder / std::format("{}-labels-idx1-ubyte", part), {})) {
        if (pixels_.size() != labels_.size() * digit_size * digit_size) {
            throw std::runtime_error(std::format("`{}` has other numbers of images and labels", folder.string()));
        }
    }

    size_t size() const { return labels_.size(); }

    /**
     * @brief Which digit an image shows, from 0 to 9
     */
    size_t label(const size_t i) const { return labels_.at(i); }

    Tensor<size_t> labels(const std::span<const size_t> indices) const {
        const Tensor<size_t> out({indices.size()});
        std::ranges::transform(indices, out.begin(), [this](const size_t i) { return label(i); });
        return out;
    }

    /**
     * @brief Some of the images, with extents (images, 1, rows, columns), and numbers from 0 (black) to 1 (white)
     */
    Tensor<float> images(const std::span<const size_t> indices) const {
        const Tensor<float> out({indices.size(), 1, digit_size, digit_size});
        auto to = out.begin();
        for (const size_t i : indices) {
            const auto image = std::span(pixels_).subspan(i * digit_size * digit_size, digit_size * digit_size);
            to = std::ranges::transform(image, to, [](const uint8_t x) { return static_cast<float>(x) / 255; }).out;
        }
        return out;
    }
};

struct DigitsConfig {
    size_t channels = 32; //< Of the first convolution. The second one has twice as many.
    size_t hidden = 128;  //< The numbers between the last two layers
};

/**
 * @brief Recognizes digits, with the same layers as the example of PyTorch for MNIST
 *
 * The first convolution finds small lines and edges, and the second one what consists of them. The pooling only keeps
 * the strongest of four neighbors, so it matters less where exactly something is. The last two layers decide which
 * digit has these parts.
 */
template <std::floating_point T, Device D = Device::CPU>
struct DigitsModel : Module {
    Conv2d<T, D> lines;
    Conv2d<T, D> shapes;
    Dropout drop_shapes;
    Linear<T, D> hidden;
    Dropout drop_hidden;
    Linear<T, D> digits;

    static constexpr size_t pooled_size = (digit_size - 2 - 2) / 2; //< Each convolution removes the border

    /**
     * @param gen For the start values, and then for dropout. It must exist as long as the model.
     */
    DigitsModel(const DigitsConfig &config, std::mt19937 &gen)
        : lines(1, config.channels, 3, gen), shapes(config.channels, 2 * config.channels, 3, gen),
          drop_shapes(0.25, gen), hidden(linear(2 * config.channels * pooled_size * pooled_size, config.hidden, gen)),
          drop_hidden(0.5, gen), digits(linear(config.hidden, 10, gen)) {}

    /**
     * @brief How likely each image shows each digit, as logits with extents (images, 10)
     */
    Tensor<T, D> operator()(const Tensor<T, D> &images) const {
        const auto x = max_pool2d(relu(shapes(relu(lines(images)))), 2);
        const auto parts = drop_shapes(x.view({x.extents(0), x.size() / x.extents(0)}));
        return digits(drop_hidden(relu(hidden(parts))));
    }

    auto members(this auto &self) {
        return std::tuple{named("lines", self.lines),
                          named("shapes", self.shapes),
                          named("drop_shapes", self.drop_shapes),
                          named("hidden", self.hidden),
                          named("drop_hidden", self.drop_hidden),
                          named("digits", self.digits)};
    }

  private:
    // With start values that are about as large as in PyTorch
    static Linear<T, D> linear(const size_t in, const size_t out, std::mt19937 &gen) {
        return Linear<T, D>(in, out, gen, 1 / std::sqrt(static_cast<T>(3 * in)));
    }
};
