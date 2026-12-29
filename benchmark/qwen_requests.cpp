/**
 * @brief Measures Qwen3 on the GPU while texts of different lengths come and go, like in a server
 *
 * Usage: qwen_requests FOLDER REQUESTS [texts at once] [prompt tokens]
 *
 * The folder has config.json and model.safetensors. REQUESTS is a file with three numbers for each request: when it
 * comes, in seconds, the number of tokens of its prompt, and the number of tokens to write.
 */
#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <string_view>
#include <vector>

#include <examples/qwen.hpp>
#include <examples/qwen_generator.hpp>

struct Request {
    double start; //< In seconds
    size_t prompt_size;
    size_t num_tokens;
    std::vector<double> times = {}; //< When each token was ready
};

std::vector<Request> read_requests(const std::filesystem::path &path) {
    std::ifstream file(path);
    std::vector<Request> out;
    for (Request request{}; file >> request.start >> request.prompt_size >> request.num_tokens;) {
        if (request.num_tokens == 0) {
            throw std::runtime_error(std::format("`{}`: a request has to write a token", path.string()));
        }
        out.push_back(request);
    }
    if (out.empty() || !file.eof()) {
        throw std::runtime_error(std::format("can't read the requests in `{}`", path.string()));
    }
    std::ranges::stable_sort(out, {}, &Request::start);
    return out;
}

/**
 * @brief Print the median, and a number that only 1% of the times are above
 */
void print_times(const std::string_view name, std::vector<double> times) {
    std::ranges::sort(times);
    const auto at = [&](const double part) {
        return 1000 * times.at(static_cast<size_t>(part * static_cast<double>(times.size() - 1)));
    };
    std::cout << std::format("{:<24} median {:7.1f} ms, 99% below {:7.1f} ms", name, at(0.5), at(0.99)) << std::endl;
}

void measure(const std::filesystem::path &folder, std::vector<Request> requests, const QwenLimits &limits) {
    using Clock = std::chrono::steady_clock;
    const QwenModel<float, Device::CUDA, std::bfloat16_t> model(folder);
    QwenGenerator generator(model, limits);
    std::mt19937 gen(1);
    std::uniform_int_distribution<size_t> random_token(0, 100'000);
    const auto random_tokens = [&](const size_t count) {
        std::vector<size_t> out(count);
        std::ranges::generate(out, [&] { return random_token(gen); });
        return out;
    };
    std::vector<std::vector<size_t>> prompts;
    for (const Request &request : requests) {
        prompts.push_back(random_tokens(request.prompt_size));
    }

    // The GPU is slow after it was idle
    const size_t warm_up = generator.add(random_tokens(100));
    for (int i = 0; i < 100; ++i) {
        generator.decode();
    }
    generator.remove(warm_up);

    std::map<size_t, Request *> texts;
    const auto start = Clock::now();
    const auto now = [&] { return std::chrono::duration<double>(Clock::now() - start).count(); };
    for (size_t next = 0; next < requests.size() || !texts.empty();) {
        while (next < requests.size() && requests[next].start <= now() && texts.size() < limits.max_texts) {
            texts[generator.add(prompts[next])] = &requests[next];
            ++next;
        }
        const auto new_tokens = generator.decode(); // None if there is no text
        const double time = now();
        for (const auto &[text, token] : new_tokens) {
            Request &request = *texts.at(text);
            request.times.push_back(time);
            if (request.times.size() == request.num_tokens) {
                generator.remove(text);
                texts.erase(text);
            }
        }
    }

    const double end = now();
    size_t num_tokens = 0;
    std::vector<double> first;
    std::vector<double> between;
    for (const Request &request : requests) {
        num_tokens += request.times.size();
        first.push_back(request.times.front() - request.start);
        for (size_t i = 1; i < request.times.size(); ++i) {
            between.push_back(request.times[i] - request.times[i - 1]);
        }
    }
    std::cout << std::format("{} requests in {:.1f} s, {:.0f} new tokens per second", requests.size(), end,
                             static_cast<double>(num_tokens) / end)
              << std::endl;
    print_times("until the first token", first);
    print_times("between tokens of a text", between);
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5) {
        std::cerr << "Usage: " << argv[0] << " FOLDER REQUESTS [texts at once] [prompt tokens]" << std::endl;
        return 1;
    }
    try {
        QwenLimits limits{.max_texts = 64};
        if (argc > 3) {
            limits.max_texts = std::stoul(argv[3]);
        }
        if (argc > 4) {
            limits.prompt_tokens = std::stoul(argv[4]);
        }
        measure(argv[1], read_requests(argv[2]), limits);
    } catch (const std::exception &e) {
        std::cerr << argv[0] << ": " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
