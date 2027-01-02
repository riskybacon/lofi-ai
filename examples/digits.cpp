/**
 * @brief Trains a model that recognizes handwritten digits
 *
 * Usage: digits FOLDER [number of epochs]
 *
 * The folder contains the four files of MNIST, unpacked. README.md says where to get them. The model is saved as
 * `digits.safetensors` in the folder where the program runs.
 *
 * It trains on 60,000 images, in each epoch once on all of them, and is tested on 10,000 others. digits_on_gpu does the
 * same on the GPU. The model has 1,199,882 parameters.
 */
#include <algorithm>
#include <chrono>
#include <exception>
#include <format>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <examples/device.hpp>
#include <examples/digits.hpp>
#include <lofi/optim.hpp>
#include <lofi/safetensors.hpp>

constexpr size_t batch_size = 64;
constexpr float max_learning_rate = 0.05;
constexpr float momentum = 0.9;

/**
 * @brief Which digit the model sees in each image
 */
std::vector<size_t> recognize(DigitsModel<float, device> &model, const Digits &digits) {
    no_grad ng_;
    model.eval();
    std::vector<size_t> out;
    while (out.size() < digits.size()) {
        std::vector<size_t> indices(std::min<size_t>(500, digits.size() - out.size()));
        std::iota(indices.begin(), indices.end(), out.size());
        const auto answers = model(digits.images(indices).to<device>()).argmax(1).to<Device::CPU>();
        out.insert(out.end(), answers.begin(), answers.end());
    }
    model.train();
    return out;
}

/**
 * @brief Draw an image with characters. One line shows two rows, because characters are higher than wide.
 */
void draw(const Tensor<float> &image) {
    for (size_t row = 0; row + 1 < digit_size; row += 2) {
        for (size_t col = 0; col < digit_size; ++col) {
            const float brightness = (image.at(0, 0, row, col) + image.at(0, 0, row + 1, col)) / 2;
            std::cout << " .:*#"[static_cast<size_t>(brightness * 4.99f)];
        }
        std::cout << "\n";
    }
}

void train(const Digits &training, const Digits &test, const size_t num_epochs) {
    std::mt19937 gen(42);
    DigitsModel<float, device> model({}, gen);
    SGD<float, device> sgd(model.parameters(), {.momentum = momentum});

    std::vector<size_t> order(training.size());
    std::iota(order.begin(), order.end(), size_t{0});
    const size_t steps_per_epoch = training.size() / batch_size;
    const auto start_time = std::chrono::steady_clock::now();
    std::vector<size_t> answers;
    for (size_t epoch = 0; epoch < num_epochs; ++epoch) {
        std::ranges::shuffle(order, gen);
        auto loss_sum = Tensor<float, device>::zeros({});
        for (size_t i = 0; i < steps_per_epoch; ++i) {
            const auto indices = std::span(order).subspan(i * batch_size, batch_size);
            const auto logits = model(training.images(indices).to<device>());
            const auto loss = cross_entropy(logits, training.labels(indices).to<device>());
            loss.zero_grad();
            loss.backward();
            const size_t step = epoch * steps_per_epoch + i;
            sgd.step(cosine_learning_rate<float>(step, num_epochs * steps_per_epoch, 0, max_learning_rate, 0));

            no_grad ng_;
            loss_sum += loss; // Stays on the device, so that the CPU doesn't wait in each step
        }

        answers = recognize(model, test);
        size_t num_right = 0;
        for (size_t i = 0; i < test.size(); ++i) {
            num_right += answers[i] == test.label(i);
        }
        const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start_time;
        std::cout << std::format("epoch {}: training loss {:.4f}, {} of {} test images are right, {:.0f} s\n",
                                 epoch + 1, loss_sum.item() / static_cast<float>(steps_per_epoch), num_right,
                                 test.size(), seconds.count())
                  << std::flush;
    }
    save(model, "digits.safetensors");

    std::cout << "\nSome of its mistakes:\n";
    size_t num_drawn = 0;
    for (size_t i = 0; i < answers.size() && num_drawn < 3; ++i) {
        if (answers[i] != test.label(i)) {
            std::cout << std::format("\nIt says {}, but this should be {}:\n", answers[i], test.label(i));
            draw(test.images(std::array{i}));
            ++num_drawn;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " FOLDER [number of epochs]" << std::endl;
        return 1;
    }
    try {
        train(Digits(argv[1], "train"), Digits(argv[1], "t10k"), argc > 2 ? std::stoul(argv[2]) : 5);
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    return 0;
}
