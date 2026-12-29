/**
 * @brief Measures how fast Qwen3 reads a prompt and writes tokens on the GPU
 *
 * Usage: qwen_tokens FOLDER, with config.json and model.safetensors
 */
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <format>
#include <iostream>
#include <span>
#include <stdfloat>
#include <string_view>
#include <vector>

#include <examples/qwen.hpp>
#include <examples/qwen_generator.hpp>

/**
 * @brief The median time of func in milliseconds, without the first calls, because the GPU is slow after it was idle
 */
double median_time(const auto &func, const int num_calls) {
    std::vector<double> times;
    for (int i = 0; i < num_calls + num_calls / 2; ++i) {
        const auto start = std::chrono::steady_clock::now();
        func();
        const std::chrono::duration<double, std::milli> time = std::chrono::steady_clock::now() - start;
        if (i >= num_calls / 2) {
            times.push_back(time.count());
        }
    }
    std::ranges::nth_element(times, times.begin() + num_calls / 2);
    return times[num_calls / 2];
}

template <typename InProducts>
void measure(const std::filesystem::path &folder, const std::string_view name) {
    no_grad ng_;
    const QwenModel<float, Device::CUDA, InProducts> model(folder);
    QwenGenerator generator(model, 4096);
    const std::vector<size_t> prompt(128, 1000);
    const double read_time = median_time(
        [&] {
            generator.clear();
            generator.append(prompt);
            generator.most_likely();
        },
        10);
    std::cout << std::format("{:<5} prompt of {} tokens: {:5.1f} ms", name, prompt.size(), read_time) << std::endl;

    // A token needs the keys and values of the whole text, so the length of the text matters
    constexpr int num_tokens = 80;
    for (const size_t text_size : {256, 1024, 4096}) {
        while (generator.size() + 2 * num_tokens < text_size) {
            const size_t left = text_size - 2 * num_tokens - generator.size();
            generator.append(std::span(prompt).first(std::min(left, prompt.size())));
        }
        size_t token = 1000;
        const double write_time = median_time(
            [&] {
                generator.append({&token, 1});
                token = generator.most_likely();
            },
            num_tokens);
        std::cout << std::format(
                         "{:<5} at the end of a text with {:4} tokens: {:5.2f} ms per token, {:3.0f} tokens per "
                         "second",
                         name, text_size, write_time, 1000 / write_time)
                  << std::endl;
    }
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " FOLDER, with config.json and model.safetensors" << std::endl;
        return 1;
    }
    measure<float>(argv[1], "float");
    measure<std::bfloat16_t>(argv[1], "BF16");
    return 0;
}
