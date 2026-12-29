/**
 * @brief Compares the tokenizer of Qwen3 with the one of Hugging Face, for many texts
 *
 * Usage: compare_tokenizer FOLDER, with model/tokenizer.json, and tokens.json with texts and their tokens
 */
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include <examples/qwen_tokenizer.hpp>
#include <lofi/json.hpp>
#include <lofi/test_helper.hpp>

int main(int argc, char **argv) {
    if (argc != 2 || !std::filesystem::exists(std::filesystem::path(argv[1]) / "tokens.json")) {
        std::cerr << "Usage: " << argv[0] << " FOLDER, see the comment in the code" << std::endl;
        return 77; // Skipped
    }
    const std::filesystem::path folder = argv[1];
    const auto start = std::chrono::steady_clock::now();
    const QwenTokenizer tokenizer(folder / "model" / "tokenizer.json");
    const std::chrono::duration<double> load_time = std::chrono::steady_clock::now() - start;

    std::ifstream file(folder / "tokens.json", std::ios::binary);
    const Json json = Json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
    std::chrono::duration<double> time{0};
    size_t bytes = 0;
    for (const Json &entry : json.array()) {
        const std::string &text = entry["text"].string();
        std::vector<size_t> expected;
        std::ranges::transform(entry["tokens"].array(), std::back_inserter(expected), &Json::size_value);
        const auto start = std::chrono::steady_clock::now();
        const auto actual = tokenizer.encode(text);
        time += std::chrono::steady_clock::now() - start;
        bytes += text.size();
        if (actual != expected && num_failed < 10) {
            const auto same = std::ranges::mismatch(actual, expected).in1 - actual.begin();
            const std::vector<size_t> begin(actual.begin(), actual.begin() + same);
            std::cerr << "different after `" << tokenizer.decode(begin).substr(0, 200) << "` in `"
                      << text.substr(0, 300) << "`" << std::endl;
        }
        is_equal(actual == expected, true);
        // Normalization can change a text, but not the one that the tokens stand for
        is_equal(tokenizer.encode(tokenizer.decode(actual)) == actual, true);
    }
    std::cout << json.array().size() << " texts, " << static_cast<double>(bytes) / 1e6 / time.count()
              << " MB per second, " << load_time.count() << " s to load the tokenizer" << std::endl;
    return report_results(argv[0]);
}
