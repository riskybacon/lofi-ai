/**
 * @brief Measures how fast Qwen3 reads a prompt and writes tokens on the GPU
 *
 * Usage: qwen_tokens FOLDER [bf16] [numbers of texts]
 *
 * The folder has config.json and the safetensors files. With `8 64`, it also writes 8 and then 64 texts at once in
 * BF16. With `bf16`, it doesn't measure float, for which large models need too much memory.
 */
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <format>
#include <iostream>
#include <span>
#include <stdfloat>
#include <string>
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

/**
 * @brief The time per token of each text while their last tokens are written, in milliseconds
 */
double time_per_token(auto &generator, const size_t num_texts, const size_t text_size) {
    constexpr int num_tokens = 80;
    const std::vector<size_t> tokens(text_size, 1000);
    std::vector<size_t> texts;
    for (size_t i = 0; i < num_texts; ++i) {
        texts.push_back(generator.add(std::span(tokens).first(text_size - 2 * num_tokens)));
        generator.most_likely(texts.back()); // Reads the whole prompt
    }
    const double time = median_time([&] { generator.decode(); }, num_tokens);
    for (const size_t text : texts) {
        generator.remove(text);
    }
    return time;
}

template <typename InProducts>
void measure(const std::filesystem::path &folder, const std::string_view name, const std::vector<size_t> &batches) {
    no_grad ng_;
    const QwenModel<float, Device::CUDA, InProducts> model(folder);
    {
        QwenGenerator generator(model, {.context_size = 4096});
        const std::vector<size_t> prompt(128, 1000);
        const double read_time = median_time(
            [&] {
                const size_t text = generator.add(prompt);
                generator.most_likely(text); // Waits for the GPU
                generator.remove(text);
            },
            10);
        std::cout << std::format("{:<5} prompt of {} tokens: {:5.1f} ms", name, prompt.size(), read_time) << std::endl;

        // A token needs the keys and values of the whole text, so the length of the text matters
        for (const size_t text_size : {256, 1024, 4096}) {
            const double time = time_per_token(generator, 1, text_size);
            std::cout << std::format("{:<5} at the end of a text with {:4} tokens: {:5.2f} ms per token, {:3.0f} "
                                     "tokens per second",
                                     name, text_size, time, 1000 / time)
                      << std::endl;
        }
    }
    if (!batches.empty()) {
        QwenGenerator generator(model, {.max_texts = std::ranges::max(batches), .context_size = 1024});
        for (const size_t num_texts : batches) {
            const double time = time_per_token(generator, num_texts, 1024);
            std::cout << std::format("{:<5} at the end of {:3} texts with 1024 tokens: {:5.2f} ms per token, {:4.0f} "
                                     "tokens per second",
                                     name, num_texts, time, 1000 / time * static_cast<double>(num_texts))
                      << std::endl;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " FOLDER [bf16] [numbers of texts], see the comment in the code"
                  << std::endl;
        return 1;
    }
    std::vector<size_t> batches;
    const bool only_bf16 = argc > 2 && std::string_view(argv[2]) == "bf16";
    for (int i = only_bf16 ? 3 : 2; i < argc; ++i) {
        batches.push_back(std::stoul(argv[i]));
    }
    if (!only_bf16) {
        measure<float>(argv[1], "float", {});
    }
    measure<std::bfloat16_t>(argv[1], "BF16", batches);
    return 0;
}
