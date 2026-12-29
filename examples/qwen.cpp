/**
 * @brief Continues a text with Qwen3
 *
 * Usage: qwen FOLDER TEXT [number of tokens] [context size]
 *
 * FOLDER has config.json, model.safetensors and tokenizer.json of Qwen3-0.6B-Base, see README.md. The context is the
 * largest number of tokens that the whole text can have, 1,024 by default.
 */
#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <examples/device.hpp>
#include <examples/qwen.hpp>
#include <examples/qwen_generator.hpp>
#include <examples/qwen_tokenizer.hpp>

void write_text(const std::filesystem::path &folder, const std::string &text, const size_t count,
                const size_t context_size) {
    const QwenTokenizer tokenizer(folder / "tokenizer.json");
    const auto prompt = tokenizer.encode(text);
    if (prompt.empty()) {
        throw std::invalid_argument("the text is empty");
    }
    if (count > context_size || prompt.size() > context_size - count) {
        throw std::invalid_argument(std::format("{} tokens of the text and {} new ones don't fit into a context of {}",
                                                prompt.size(), count, context_size));
    }
    const size_t end = tokenizer.special_token("<|endoftext|>");
    const QwenModel<float, device, InProducts> model(folder);
    QwenGenerator generator(model, {.context_size = context_size});

    // Always the most likely token, so the same text always continues in the same way
    using Clock = std::chrono::steady_clock;
    std::cout << text << std::flush;
    const auto start = Clock::now();
    const size_t number = generator.add(prompt);
    generator.most_likely(number); // Waits for the GPU
    const auto after_prompt = Clock::now();
    size_t num_written = 0;
    while (num_written < count) {
        const size_t token = generator.most_likely(number);
        ++num_written;
        if (token == end) {
            break;
        }
        if (num_written < count) {
            generator.decode(); // Adds this token, and computes the next one while this one is printed
        }
        std::cout << tokenizer.decode(token) << std::flush;
    }
    const auto milliseconds = [](const Clock::duration time) {
        return std::chrono::duration<double, std::milli>(time).count();
    };
    std::cout << std::endl;
    std::cerr << std::format("\n{} tokens read in {:.0f} ms", prompt.size(), milliseconds(after_prompt - start));
    if (num_written > 1) {
        const double time = milliseconds(Clock::now() - after_prompt) / static_cast<double>(num_written - 1);
        std::cerr << std::format(", then {:.1f} ms per token, or {:.0f} tokens per second", time, 1000 / time);
    }
    std::cerr << std::endl;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5) {
        std::cerr << "Usage: " << argv[0] << " FOLDER TEXT [number of tokens] [context size]" << std::endl;
        return 1;
    }
    try {
        const size_t count = argc > 3 ? std::stoul(argv[3]) : 100;
        const size_t context_size = argc > 4 ? std::stoul(argv[4]) : 1024;
        write_text(argv[1], argv[2], count, context_size);
    } catch (const std::exception &e) {
        std::cerr << argv[0] << ": " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
