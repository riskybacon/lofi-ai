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
#include <stdfloat>
#include <string_view>
#include <vector>

#include <examples/qwen.hpp>
#include <examples/qwen_writer.hpp>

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
    const Qwen<float, Device::CUDA, InProducts> model(folder);
    for (const size_t context_size : {256, 1024, 4096}) {
        QwenWriter writer(model, context_size);
        const std::vector<size_t> prompt(128, 1000);
        const double read_time = median_time(
            [&] {
                writer.clear();
                writer.read(prompt).argmax(0).item();
            },
            10);
        size_t token = 1000;
        const double write_time = median_time([&] { token = writer.read({&token, 1}).argmax(0).item(); }, 80);
        std::cout << std::format(
                         "{:<5} context of {:4}: {:5.1f} ms for a prompt of {} tokens, then {:5.2f} ms per token, "
                         "{:3.0f} tokens per second",
                         name, context_size, read_time, prompt.size(), write_time, 1000 / write_time)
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
