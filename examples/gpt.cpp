/**
 * @brief Trains a small GPT on a text, one character at a time, and lets it write
 *
 * Usage: gpt [--large] TEXT_FILE [number of steps]
 *        gpt --write FOLDER
 *
 * The model of `shakespeare.txt` is saved in the folder `shakespeare`, about 12 times during the training. If the
 * program is started again, it continues from there. With --write, it only writes a new text with the model in a
 * folder.
 *
 * gpt_on_gpu does the same on the GPU, and can also continue what was trained on the CPU.
 *
 * README.md says where to get the plays of Shakespeare. It trains on the first 90% of the text and is
 * tested on the rest. The model has 818,241 parameters for the 65 characters of Shakespeare.
 *
 * With --large, it has 3,225,665, and its folder is `shakespeare-large`. That is enough to memorize much of the text,
 * so it needs dropout. Use the GPU for it: on the 12 CPU cores of a Jetson AGX Orin, it would take about 1.5 hours.
 */
#include <algorithm>
#include <chrono>
#include <exception>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <examples/device.hpp>
#include <examples/gpt.hpp>
#include <examples/gpt_folder.hpp>
#include <examples/predictor.hpp>
#include <examples/training_state.hpp>
#include <lofi/optim.hpp>
#include <lofi/safetensors.hpp>

/**
 * @brief The sizes of a model, and how it is trained
 */
struct TrainingOptions {
    GptConfig model; //< Without vocab_size, which depends on the text
    size_t batch_size;
    size_t num_steps;
    float max_learning_rate;
};

const TrainingOptions small{
    .model = {.vocab_size = 0, .context_size = 64}, .batch_size = 12, .num_steps = 10000, .max_learning_rate = 2e-3};
const TrainingOptions large{.model = {.vocab_size = 0, .context_size = 128, .channels = 256, .dropout = 0.2},
                            .batch_size = 32,
                            .num_steps = 5000,
                            .max_learning_rate = 1e-3};
constexpr size_t warmup_steps = 100;
constexpr float min_learning_rate = 1e-4;
constexpr float weight_decay = 0.1;
constexpr float temperature = 0.8;

/**
 * @brief Read a file, or return an error message
 */
std::expected<std::string, std::string> read_text(const std::filesystem::path &path, const size_t context_size) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return std::unexpected(std::format("Can't read `{}`", path.string()));
    }
    std::string text(std::istreambuf_iterator<char>(file), {});
    if (text.size() < 10 * (context_size + 1)) {
        return std::unexpected(std::format("`{}` is too short to train on 90% and test on the rest", path.string()));
    }
    return text;
}

struct Batch {
    Tensor<size_t, device> tokens;
    Tensor<size_t, device> next_tokens;
};

/**
 * @brief Pieces of a text, with context_size tokens each
 */
Batch make_batch(const std::span<const size_t> text, const std::span<const size_t> starts, const size_t context_size) {
    const Tensor<size_t> tokens({starts.size(), context_size});
    const Tensor<size_t> next_tokens({starts.size(), context_size});
    for (size_t i = 0; i < starts.size(); ++i) {
        const auto piece = text.subspan(starts[i], context_size + 1);
        std::ranges::copy(piece.first(context_size), tokens.select(0, i).begin());
        std::ranges::copy(piece.last(context_size), next_tokens.select(0, i).begin());
    }
    return {tokens.to<device>(), next_tokens.to<device>()};
}

/**
 * @brief The mean loss over a whole text, without dropout
 */
float evaluate(Gpt<float, device, InProducts> &model, const std::span<const size_t> text) {
    no_grad ng_;
    model.eval();
    const size_t context_size = model.config.context_size;
    const size_t num_pieces = (text.size() - 1) / context_size;
    const size_t pieces_per_batch = 64;

    float sum = 0;
    for (size_t first = 0; first < num_pieces; first += pieces_per_batch) {
        std::vector<size_t> starts;
        for (size_t i = first; i < std::min(num_pieces, first + pieces_per_batch); ++i) {
            starts.push_back(i * context_size);
        }
        const auto [tokens, next_tokens] = make_batch(text, starts, context_size);
        sum += model.loss(tokens, next_tokens).item() * static_cast<float>(starts.size());
    }
    model.train();
    return sum / static_cast<float>(num_pieces);
}

/**
 * @brief Let the model continue a text
 */
std::string write_text(Predictor<float, device, InProducts, InProducts> &predict, const Vocabulary &vocabulary,
                       const std::string_view start, const size_t length, std::mt19937 &gen) {
    std::string out(start);
    std::vector<size_t> text = vocabulary.encode(start);
    for (size_t i = 0; i < length; ++i) {
        const auto probabilities = predict(text);
        std::discrete_distribution<size_t> dist(probabilities.begin(), probabilities.end());
        text.push_back(dist(gen));
        out += vocabulary.decode(text.back());
    }
    return out;
}

/**
 * @brief Check that a model in this folder fits to the text, or prepare the folder for a new one
 *
 * @return Whether there is a training to continue
 */
bool prepare_folder(const GptFolder &folder, const GptConfig &config, const Vocabulary &vocabulary) {
    if (std::filesystem::exists(folder.training())) {
        const auto [saved_config, saved_vocabulary] = folder.read_config();
        if (saved_config != config || saved_vocabulary.characters() != vocabulary.characters()) {
            throw std::runtime_error(std::format("The model in `{}` has other sizes, or was trained with other "
                                                 "characters or dropout. Rename the folder to train a new one.",
                                                 folder.path().string()));
        }
        return true;
    }
    if (std::filesystem::exists(folder.model())) {
        throw std::runtime_error(std::format("`{}` is missing, so the training can't continue. Rename the folder to "
                                             "train a new model.",
                                             folder.training().string()));
    }
    std::filesystem::create_directories(folder.path());
    folder.write_config(config, vocabulary);
    return false;
}

void train(const std::string &text, const GptFolder &folder, const TrainingOptions &options) {
    const auto &[sizes, batch_size, num_steps, max_learning_rate] = options;
    const Vocabulary vocabulary(text);
    const std::vector<size_t> all = vocabulary.encode(text);
    const auto training = std::span(all).first(all.size() * 9 / 10);
    const auto validation = std::span(all).subspan(training.size());

    GptConfig config = sizes;
    config.vocab_size = vocabulary.size();
    std::mt19937 gen(42);
    Gpt<float, device, InProducts> model(config, gen); // Also uses gen for dropout
    gen.seed(1337);
    const auto parameters = model.parameters();
    GptAdam<float, device> adam(parameters, {.beta2 = 0.99, .weight_decay = weight_decay});

    size_t first_step = 0;
    if (prepare_folder(folder, config, vocabulary)) {
        const TrainingState state(model, adam, first_step, gen);
        load(state, folder.training());
        first_step = state.num_steps.item();
        gen = state.generator();
    }

    size_t num_parameters = 0;
    for (const auto &parameter : parameters) {
        num_parameters += parameter.size();
    }
    std::cout << std::format("{} characters, {} different ones, {} parameters\n", all.size(), vocabulary.size(),
                             num_parameters)
              << std::format("{} `{}` after step {}: validation loss {:.4f}",
                             first_step == 0 ? "New model in" : "Continue in", folder.path().string(), first_step,
                             evaluate(model, validation))
              << std::endl;

    // Writes text with weights in the type for matrix products, so that they aren't converted for each token
    std::mt19937 unused_gen;
    Gpt<float, device, InProducts, InProducts> writer(config, unused_gen);
    writer.eval();
    Predictor<float, device, InProducts, InProducts> predict(writer, temperature);
    std::uniform_int_distribution<size_t> random_start(0, training.size() - config.context_size - 1);
    std::vector<size_t> starts(batch_size);

    const size_t steps_per_report = std::max<size_t>(1, num_steps / 12);
    const auto start_time = std::chrono::steady_clock::now();
    float loss_sum = 0;
    size_t num_losses = 0;
    for (size_t step = first_step; step < num_steps; ++step) {
        std::ranges::generate(starts, [&]() { return random_start(gen); });
        const auto [tokens, next_tokens] = make_batch(training, starts, config.context_size);

        const auto loss = model.loss(tokens, next_tokens);
        loss.zero_grad();
        loss.backward();
        adam.step(cosine_learning_rate(step, num_steps, warmup_steps, max_learning_rate, min_learning_rate));

        loss_sum += loss.item();
        ++num_losses;
        const bool is_report = (step + 1) % steps_per_report == 0;
        if (is_report || step + 1 == num_steps) {
            save(TrainingState(model, adam, step + 1, gen), folder.training());
            save(model, folder.model());
        }
        if (is_report) {
            const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start_time;
            writer.copy_parameters(model);
            std::mt19937 text_gen(1);
            std::cout << std::format("step {}: training loss {:.4f}, validation loss {:.4f}, {:.0f} s\n", step + 1,
                                     loss_sum / static_cast<float>(num_losses), evaluate(model, validation),
                                     seconds.count())
                      << write_text(predict, vocabulary, "\n", 200, text_gen) << "\n"
                      << std::endl;
            loss_sum = 0;
            num_losses = 0;
        }
    }

    writer.copy_parameters(model);
    std::cout << "----------------" << write_text(predict, vocabulary, "\n", 2000, gen) << std::endl;
}

/**
 * @brief Write another text each time, with a model that was trained before
 */
void write(const GptFolder &folder) {
    const auto [config, vocabulary] = folder.read_config();
    std::mt19937 gen(std::random_device{}());
    Gpt<float, device, InProducts, InProducts> model(config, gen);
    model.eval();
    load(model, folder.model());
    Predictor<float, device, InProducts, InProducts> predict(model, temperature);
    std::cout << write_text(predict, vocabulary, "\n", 2000, gen) << std::endl;
}

int main(int argc, char **argv) {
    std::vector<std::string_view> arguments(argv + 1, argv + argc);
    const bool is_large = !arguments.empty() && arguments[0] == "--large";
    if (is_large) {
        arguments.erase(arguments.begin());
    }
    if (arguments.empty() || (arguments[0] == "--write" && arguments.size() < 2)) {
        std::cerr << "Usage: " << argv[0] << " [--large] TEXT_FILE [number of steps]\n"
                  << "       " << argv[0] << " --write FOLDER" << std::endl;
        return 1;
    }
    try {
        if (arguments[0] == "--write") {
            write(GptFolder(arguments[1]));
            return 0;
        }
        TrainingOptions options = is_large ? large : small;
        if (arguments.size() > 1) {
            options.num_steps = std::stoul(std::string(arguments[1]));
        }
        const std::filesystem::path path = arguments[0];
        const auto text = read_text(path, options.model.context_size);
        if (!text) {
            std::cerr << text.error() << std::endl;
            return 1;
        }
        train(*text, GptFolder(path.stem().string() + (is_large ? "-large" : "")), options);
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    return 0;
}
