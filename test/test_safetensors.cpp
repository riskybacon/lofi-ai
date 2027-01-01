/**
 * @brief Tests of the files of a model: JSON and safetensors
 */
#include <concepts>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <sys/resource.h>
#include <unistd.h>

#include <lofi/json.hpp>
#include <lofi/nn.hpp>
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

template <std::floating_point T>
struct SmallModel : Module {
    std::vector<Linear<T>> layers;
    BatchNorm<T> norm;

    SmallModel(const size_t num_layers, std::mt19937 &gen) : norm(4) {
        for (size_t i = 0; i < num_layers; ++i) {
            layers.emplace_back(4, 4, gen, 1, i == 0 ? Bias::True : Bias::False);
        }
        norm.running_mean.copy_from(Tensor<T>::randn({4}, gen));
    }

    auto members(this auto &self) { return std::tuple{named("layers", self.layers), named("norm", self.norm)}; }
};

template <typename T>
struct OneTensor : Module {
    std::string name;
    Tensor<T> tensor;

    OneTensor(std::string name, Tensor<T> tensor) : name(std::move(name)), tensor(std::move(tensor)) {}

    auto members(this auto &self) { return std::tuple{named(self.name, self.tensor)}; }
};

/**
 * @brief The values of all tensors, one after the other
 */
std::vector<double> values_of(const auto &model) {
    std::vector<double> out;
    model.for_each_tensor([&](const auto &member) {
        for (const auto &x : member.value) {
            out.push_back(static_cast<double>(x));
        }
    });
    return out;
}

std::string contents_of(const std::filesystem::path &path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

void test_save() {
    const TemporaryFile temporary("");
    const auto &path = temporary.path;
    std::mt19937 gen(1);

    // The spaces at the end of the header make its size a multiple of 8
    save(OneTensor("x", Tensor<float>({2}, {1, 2})), path);
    is_equal(contents_of(path),
             with_header(R"({"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}  )", bytes_of(1.f) + bytes_of(2.f)));

    // Numbers that are still read from the old file don't change
    const auto from_old_file = SafetensorsFile(path).read<float>("x");
    const SmallModel<float> model(2, gen);
    save(model, path);
    is_equal(from_old_file.copy(), Tensor<float>({2}, {1, 2}));
    is_equal((SafetensorsFile(path).names() == std::vector{"layers.0.bias"s, "layers.0.weight"s, "layers.1.weight"s,
                                                           "norm.bias"s, "norm.running_mean"s, "norm.running_variance"s,
                                                           "norm.weight"s}),
             true);

    // A view is saved row by row, but nothing can be loaded into it
    const Tensor<float> matrix({2, 3}, {1, 2, 3, 4, 5, 6});
    const OneTensor transposed("x", matrix.mT());
    save(transposed, path);
    is_equal(SafetensorsFile(path).read<float>("x").copy(), Tensor<float>({3, 2}, {1, 4, 2, 5, 3, 6}));
    throws_exception(std::invalid_argument, load(transposed, path));

    // Also into other types
    save(model, path);
    const SmallModel<float> loaded(2, gen);
    is_equal(values_of(loaded) == values_of(model), false);
    load(loaded, path);
    is_equal(values_of(loaded) == values_of(model), true);
    const SmallModel<double> in_double(2, gen);
    load(in_double, path);
    is_equal(values_of(in_double) == values_of(model), true);
#ifdef __STDCPP_BFLOAT16_T__
    save(OneTensor("x", Tensor<double>({2}, {1, 1.0 / 3})), path);
    const OneTensor in_bf16("x", Tensor<std::bfloat16_t>::zeros({2}));
    load(in_bf16, path);
    is_equal(in_bf16.tensor.to<float>(), Tensor<double>({2}, {1, 1.0 / 3}).to<std::bfloat16_t>().to<float>());
#endif
}

/**
 * @brief If something goes wrong, neither the model nor the old file change
 */
void test_save_errors() {
    const TemporaryFile temporary("");
    const auto &path = temporary.path;
    std::mt19937 gen(1);
    save(SmallModel<float>(2, gen), path);
    const std::string old_file = contents_of(path);

    const auto fails_to_load = [&](const auto &model) {
        const auto before = values_of(model);
        throws_exception(std::runtime_error, load(model, path));
        is_equal(values_of(model) == before, true);
    };
    fails_to_load(SmallModel<float>(1, gen)); // The file has more layers
    fails_to_load(SmallModel<float>(3, gen)); // The model has more layers
    save(OneTensor("x", Tensor<float>({2, 3})), path);
    fails_to_load(OneTensor("y", Tensor<float>({2, 3})));
    fails_to_load(OneTensor("x", Tensor<float>({3, 2})));
    save(OneTensor("x", Tensor<int64_t>({2, 3})), path);
    fails_to_load(OneTensor("x", Tensor<float>({2, 3})));
    throws_exception(std::runtime_error, load(SmallModel<float>(1, gen), "/does/not/exist"));
    throws_exception(std::runtime_error, save(SmallModel<float>(1, gen), "/does/not/exist"));

    save(SmallModel<float>(2, gen), path);
    const std::string file = contents_of(path);
    is_equal(file.size(), old_file.size());
    for (const auto &name : {"a\"b"s, "a\\b"s, "a\nb"s}) {
        throws_exception(std::invalid_argument, save(OneTensor(name, Tensor<float>({1})), path));
    }
    throws_exception(std::invalid_argument, save(OneTensor("__metadata__", Tensor<float>({1})), path));

    // A disk that is full after 1000 bytes
    rlimit limit;
    getrlimit(RLIMIT_FSIZE, &limit);
    const rlimit small = {1000, limit.rlim_max};
    signal(SIGXFSZ, SIG_IGN); // Otherwise, it would end the program
    setrlimit(RLIMIT_FSIZE, &small);
    bool has_failed = false;
    try {
        save(OneTensor("x", Tensor<float>({100'000})), path);
    } catch (const std::runtime_error &) {
        has_failed = true;
    }
    setrlimit(RLIMIT_FSIZE, &limit);
    is_equal(has_failed, true);
    is_equal(contents_of(path) == file, true);
    is_equal(std::filesystem::exists(path.string() + ".new"), false);
}

int main(int, char **argv) {
    test_json();
    test_safetensors();
    test_folder();
    test_broken_files();
    test_save();
    test_save_errors();

    return report_results(argv[0]);
}
