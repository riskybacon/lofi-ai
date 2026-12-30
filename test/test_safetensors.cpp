/**
 * @brief Tests of the files that come with a model: JSON and safetensors
 */
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <unistd.h>

#include <lofi/json.hpp>
#include <lofi/safetensors.hpp>
#include <lofi/test_helper.hpp>

using namespace std::string_literals;

void test_json() {
    const Json json = Json::parse(R"( {"a": [1, -2.5e2, true, false, null, []], "b": {"c": "x"}, "": {}} )");
    is_equal(json["a"].array().size(), 6ul);
    is_equal(json["a"].array()[0].size_value(), 1ul);
    is_equal(json["a"].array()[1].number(), -250.0);
    is_equal(json["a"].array()[2].boolean() && !json["a"].array()[3].boolean(), true);
    is_equal(json["a"].array()[4].is_null(), true);
    is_equal(json["b"]["c"].string(), "x"s);
    is_equal(json.contains("") && !json.contains("c"), true);

    // Escaped characters with 1 to 4 bytes in UTF-8
    is_equal(Json::parse(R"("\"\\\/\b\f\n\r\t\u0041\u00e9\u20ac\ud83d\ude00")").string(),
             "\"\\/\b\f\n\r\tA\u00e9\u20ac\U0001f600"s);

    throws_exception(std::runtime_error, json["c"]);
    throws_exception(std::runtime_error, json["a"].number());
    throws_exception(std::runtime_error, Json::parse("-1").size_value());
    throws_exception(std::runtime_error, Json::parse("1.5").size_value());
    throws_exception(std::runtime_error, Json::parse("1e300").size_value());
    for (const auto &text : {""s,
                             " "s,
                             "{"s,
                             "["s,
                             "[1"s,
                             "[1,]"s,
                             "[1 2]"s,
                             "{\"a\"}"s,
                             "{\"a\":}"s,
                             "{a: 1}"s,
                             "\"a"s,
                             "\"\\"s,
                             "\"\\x\""s,
                             "\"\\u12\""s,
                             "\"\\ud83d\""s,
                             "\"\\ud83dabc\""s,
                             "\"\\ude00\""s,
                             "\"\n\""s,
                             "1 2"s,
                             "tru"s,
                             "nan"s,
                             "inf"s,
                             "1e999"s,
                             std::string(100'000, '[')}) {
        throws_exception(std::runtime_error, Json::parse(text));
    }
}

/**
 * @brief A file that is deleted at the end
 */
struct TemporaryFile {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() / ("lofi_test_" + std::to_string(getpid()) + ".safetensors");

    explicit TemporaryFile(const std::string_view contents) {
        std::ofstream(path, std::ios::binary).write(contents.data(), static_cast<std::streamsize>(contents.size()));
    }
    ~TemporaryFile() { std::filesystem::remove(path); }
};

std::string bytes_of(const auto &value) { return {reinterpret_cast<const char *>(&value), sizeof(value)}; }

std::string with_header(const std::string &header, const std::string &numbers) {
    return bytes_of(uint64_t{header.size()}) + header + numbers;
}

void test_safetensors() {
    const std::string numbers = bytes_of(1.f) + bytes_of(2.f) + bytes_of(-3.f) + bytes_of(int64_t{7});
    const std::string header = R"({"__metadata__": {"format": "pt"}, )"
                               R"("x": {"dtype": "F32", "shape": [3, 1], "data_offsets": [0, 12]}, )"
                               R"("n": {"dtype": "I64", "shape": [], "data_offsets": [12, 20]}})";
    // Also with numbers at addresses that aren't a multiple of their size
    for (size_t spaces = 0; spaces < 8; ++spaces) {
        std::optional<Tensor<float>> x;
        {
            const TemporaryFile temporary(with_header(header + std::string(spaces, ' '), numbers));
            const SafetensorsFile file(temporary.path);
            is_equal((file.names() == std::vector{"n"s, "x"s}), true);
            is_equal(file.contains("x") && !file.contains("y") && !file.contains("__metadata__"), true);
            is_equal(file.type("x"), "F32"s);
            x = file.read<float>("x");
            is_equal(file.read<int64_t>("n").item() == 7, true);
            throws_exception(std::runtime_error, file.read<double>("x"));
            throws_exception(std::runtime_error, file.read<float>("y"));

            // A change isn't written to the file
            file.read<float>("x").at(0, 0) = 5;
            is_equal(SafetensorsFile(temporary.path).read<float>("x").at(0, 0), 1.f);
            x->at(0, 0) = 1;
        }
        const Tensor<float> expected({3, 1}, {1, 2, -3});
        is_equal(x->copy(), expected); // Without the file
    }
}

/**
 * @brief A model that is divided into several files
 */
void test_folder() {
    const std::filesystem::path folder =
        std::filesystem::temp_directory_path() / ("lofi_test_" + std::to_string(getpid()));
    std::filesystem::create_directory(folder);
    const auto write = [&](const std::string &file, const std::string &tensor, const float value) {
        const std::string contents = with_header(
            R"({")" + tensor + R"(": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})", bytes_of(value));
        std::ofstream(folder / file, std::ios::binary).write(contents.data(), static_cast<ssize_t>(contents.size()));
    };
    throws_exception(std::runtime_error, SafetensorsFolder{folder}); // Without any files
    std::ofstream(folder / "model.safetensors.index.json") << "{}";
    write("model-1.safetensors", "x", 1);
    write("model-2.safetensors", "y", 2);
    const SafetensorsFolder files(folder);
    is_equal((files.names() == std::vector{"x"s, "y"s}), true);
    is_equal(files.contains("x") && !files.contains("z"), true);
    is_equal(files.type("y"), "F32"s);
    is_equal(files.read<float>("x"), Tensor<float>({1}, {1}));
    is_equal(files.read<float>("y"), Tensor<float>({1}, {2}));
    throws_exception(std::runtime_error, files.read<float>("z"));
    write("model-3.safetensors", "y", 3);
    throws_exception(std::runtime_error, SafetensorsFolder{folder}); // Two files have the same tensor
    std::filesystem::remove_all(folder);
}

/**
 * @brief Broken files are errors, and never read other memory
 */
void test_broken_files() {
    const auto read = [](const std::string &contents) {
        const TemporaryFile temporary(contents);
        return SafetensorsFile(temporary.path).read<float>("x");
    };
    const auto read_tensor = [&](const std::string &shape, const std::string &offsets) {
        return read(
            with_header(R"({"x": {"dtype": "F32", "shape": )" + shape + R"(, "data_offsets": )" + offsets + "}}",
                        std::string(16, '\0')));
    };
    is_equal(read_tensor("[2]", "[8, 16]"), Tensor<float>::zeros({2}));
    is_equal(read_tensor("[0]", "[16, 16]").size(), 0ul);
    throws_exception(std::runtime_error, read_tensor("[2]", "[12, 20]")); // After the end of the file
    throws_exception(std::runtime_error, read_tensor("[2]", "[8, 0]"));
    throws_exception(std::runtime_error, read_tensor("[2]", "[0, 4]")); // Too few numbers
    throws_exception(std::runtime_error, read_tensor("[2]", "[0, 9]"));
    throws_exception(std::runtime_error, read_tensor("[2]", "[0]"));
    throws_exception(std::runtime_error, read_tensor("[-1]", "[0, 4]"));
    throws_exception(std::exception, read_tensor("[4294967296, 4294967296]", "[0, 0]")); // The product overflows
    throws_exception(std::runtime_error, read(""));
    throws_exception(std::runtime_error, read(bytes_of(uint64_t{100}) + "{}"));
    throws_exception(std::runtime_error, read(bytes_of(~uint64_t{0}) + "{}"));
    throws_exception(std::runtime_error, read(with_header("[]", "")));
    throws_exception(std::runtime_error, SafetensorsFile("/does/not/exist"));
}

int main(int, char **argv) {
    test_json();
    test_safetensors();
    test_folder();
    test_broken_files();

    return report_results(argv[0]);
}
