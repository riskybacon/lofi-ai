/**
 * @brief Saves and loads models as safetensors files, in which Hugging Face also stores the weights of models
 *
 * Such a file starts with the size of a header, then the header as JSON, with the type, the extents and the position
 * of each tensor, and then the numbers. See https://github.com/huggingface/safetensors
 */
#pragma once

#include <bit>
#include <cerrno>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <locale>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#if __has_include(<stdfloat>)
#include <stdfloat>
#endif

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <lofi/json.hpp>
#include <lofi/nn.hpp>
#include <lofi/tensor.hpp>

/**
 * @brief The tensors in a file
 *
 *     const SafetensorsFile file("model.safetensors");
 *     const auto weight = file.read<std::bfloat16_t>("model.norm.weight");
 *
 * Tensors use the memory of the file, which the system only reads when it is needed. They can be used longer than this
 * object. Changing them doesn't change the file.
 */
class SafetensorsFile {
    static_assert(std::endian::native == std::endian::little, "the numbers in the file are little-endian");

    std::filesystem::path path_;
    std::shared_ptr<std::byte[]> bytes_; //< The whole file
    std::byte *numbers_ = nullptr;       //< After the header
    size_t numbers_size_ = 0;
    Json header_;

    [[noreturn]] void fail(const std::string_view reason) const {
        throw std::runtime_error(std::format("`{}`: {}", path_.string(), reason));
    }

    static std::shared_ptr<std::byte[]> map(const std::filesystem::path &path, const size_t size) {
        const int file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (file == -1) {
            throw std::runtime_error(std::format("`{}`: can't open the file", path.string()));
        }
        // With MAP_PRIVATE, changes stay in memory
        void *memory = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE, file, 0);
        close(file);
        if (memory == MAP_FAILED) {
            throw std::runtime_error(std::format("`{}`: can't read the file", path.string()));
        }
        return {static_cast<std::byte *>(memory), [size](std::byte *memory) { munmap(memory, size); }};
    }

    const Json &entry(const std::string_view name) const {
        if (name == "__metadata__" || !header_.contains(name)) {
            fail(std::format("there is no tensor `{}`", name));
        }
        return header_[name];
    }

  public:
    /**
     * @brief What these files call an element type, like "BF16"
     */
    template <typename T>
    static constexpr std::string_view type_name() {
        if constexpr (std::same_as<T, float>) {
            return "F32";
        } else if constexpr (std::same_as<T, double>) {
            return "F64";
        } else if constexpr (std::same_as<T, int64_t>) {
            return "I64";
        } else if constexpr (std::unsigned_integral<T> && sizeof(T) == 8) { // size_t has another name on some systems
            return "U64";
#ifdef __STDCPP_FLOAT16_T__
        } else if constexpr (std::same_as<T, std::float16_t>) {
            return "F16";
#endif
#ifdef __STDCPP_BFLOAT16_T__
        } else if constexpr (std::same_as<T, std::bfloat16_t>) {
            return "BF16";
#endif
        } else {
            static_assert(false, "this element type isn't supported");
        }
    }

    explicit SafetensorsFile(std::filesystem::path path) : path_(std::move(path)) {
        std::error_code error;
        const size_t size = std::filesystem::file_size(path_, error);
        if (error) {
            fail(error.message());
        }
        uint64_t header_size = 0;
        if (size < sizeof(header_size)) {
            fail("this isn't a safetensors file");
        }
        bytes_ = map(path_, size);
        std::memcpy(&header_size, bytes_.get(), sizeof(header_size));
        if (header_size > size - sizeof(header_size)) {
            fail("the header is longer than the file");
        }
        const auto *header = reinterpret_cast<const char *>(bytes_.get() + sizeof(header_size));
        header_ = Json::parse({header, header_size});
        numbers_ = bytes_.get() + sizeof(header_size) + header_size;
        numbers_size_ = size - sizeof(header_size) - header_size;
    }

    std::vector<std::string> names() const {
        std::vector<std::string> out;
        for (const auto &[name, value] : header_.object()) {
            if (name != "__metadata__") {
                out.push_back(name);
            }
        }
        return out;
    }

    bool contains(const std::string_view name) const { return name != "__metadata__" && header_.contains(name); }

    /**
     * @brief The type of the elements, like "BF16"
     */
    const std::string &type(const std::string_view name) const { return entry(name)["dtype"].string(); }

    /**
     * @brief A tensor with this name. T must be the type in the file, and to() converts it.
     */
    template <typename T>
    Tensor<T> read(const std::string_view name) const {
        if (type(name) != type_name<T>()) {
            fail(std::format("`{}` has the type {}, and not {}", name, type(name), type_name<T>()));
        }
        extent_type extents;
        for (const Json &extent : entry(name)["shape"].array()) {
            extents.push_back(extent.size_value());
        }
        const Layout layout = or_throw(Layout::create(extents));
        const auto &offsets = entry(name)["data_offsets"].array();
        if (offsets.size() != 2) {
            fail(std::format("`{}` has no begin and end", name));
        }
        const size_t begin = offsets[0].size_value();
        const size_t end = offsets[1].size_value();
        if (begin > end || end > numbers_size_ || (end - begin) % sizeof(T) != 0 ||
            (end - begin) / sizeof(T) != layout.size()) {
            fail(std::format("`{}` has a wrong position in the file", name));
        }
        std::byte *first = numbers_ + begin;
        if (reinterpret_cast<uintptr_t>(first) % alignof(T) != 0) {
            const auto copy = Memory<Device::CPU>::allocate<T>(layout.size());
            std::memcpy(copy.get(), first, end - begin);
            return Tensor<T>(layout, copy, layout.size());
        }
        return Tensor<T>(layout, std::shared_ptr<T[]>(bytes_, reinterpret_cast<T *>(first)), layout.size());
    }

    /**
     * @brief The same, but converted if the file has another floating point type
     */
    template <std::floating_point T>
    Tensor<T> read_as(const std::string_view name) const {
        const std::string &in_file = type(name);
        if (in_file == "F32") {
            return read<float>(name).template to<T>();
        } else if (in_file == "F64") {
            return read<double>(name).template to<T>();
#ifdef __STDCPP_FLOAT16_T__
        } else if (in_file == "F16") {
            return read<std::float16_t>(name).template to<T>();
#endif
#ifdef __STDCPP_BFLOAT16_T__
        } else if (in_file == "BF16") {
            return read<std::bfloat16_t>(name).template to<T>();
#endif
        }
        fail(std::format("`{}` has the type {}, which can't be converted", name, in_file));
    }
};

/**
 * @brief The tensors in all safetensors files of a folder. Large models are divided into several files.
 */
class SafetensorsFolder {
    std::filesystem::path path_;
    std::vector<SafetensorsFile> files_;
    std::map<std::string, size_t, std::less<>> file_of_; //< For each tensor

    const SafetensorsFile &file(const std::string_view name) const {
        const auto found = file_of_.find(name);
        if (found == file_of_.end()) {
            throw std::runtime_error(std::format("`{}`: there is no tensor `{}`", path_.string(), name));
        }
        return files_[found->second];
    }

  public:
    explicit SafetensorsFolder(std::filesystem::path path) : path_(std::move(path)) {
        for (const auto &entry : std::filesystem::directory_iterator(path_)) {
            if (entry.path().extension() != ".safetensors") {
                continue;
            }
            files_.emplace_back(entry.path());
            for (const auto &name : files_.back().names()) {
                if (!file_of_.emplace(name, files_.size() - 1).second) {
                    throw std::runtime_error(std::format("`{}`: two files have a tensor `{}`", path_.string(), name));
                }
            }
        }
        if (files_.empty()) {
            throw std::runtime_error(std::format("`{}`: there are no safetensors files", path_.string()));
        }
    }

    std::vector<std::string> names() const {
        std::vector<std::string> out;
        for (const auto &[name, file] : file_of_) {
            out.push_back(name);
        }
        return out;
    }

    bool contains(const std::string_view name) const { return file_of_.contains(name); }

    const std::string &type(const std::string_view name) const { return file(name).type(name); }

    /**
     * @brief See SafetensorsFile::read()
     */
    template <typename T>
    Tensor<T> read(const std::string_view name) const {
        return file(name).read<T>(name);
    }
};

/**
 * @brief Write a file, and only replace an old one when the new one is complete and on the disk
 *
 * If the program or the computer stops before that, the old file is still there.
 *
 * @param write_contents Gets a function write(bytes, size), which it can call several times
 */
void replace_file(const std::filesystem::path &path, const auto &write_contents) {
    auto new_path = path;
    new_path += ".new";
    const auto check = [&](const bool is_ok) {
        if (!is_ok) {
            throw std::runtime_error(std::format("`{}`: can't write the file: {}", new_path.string(), strerror(errno)));
        }
    };
    std::ofstream file(new_path, std::ios::binary);
    check(file.is_open());
    try {
        write_contents([&](const void *bytes, const size_t size) {
            check(file.write(static_cast<const char *>(bytes), static_cast<std::streamsize>(size)).good());
        });
        file.close();
        check(file.good());

        // Otherwise, the new name could be on the disk before the contents
        const int written = open(new_path.c_str(), O_RDONLY | O_CLOEXEC);
        check(written != -1);
        const int error = fsync(written);
        close(written);
        check(error == 0);
        std::filesystem::rename(new_path, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(new_path, ignored);
        throw;
    }
}

/**
 * @brief Save all tensors of a model, also those that aren't trained. load() reads them again.
 */
void save(const std::derived_from<Module> auto &model, const std::filesystem::path &path) {
    no_grad ng_;
    std::ostringstream entries;
    entries.imbue(std::locale::classic()); // No separators in large numbers
    std::set<std::string> names;
    size_t end = 0;
    model.for_each_tensor([&]<typename T, Device D, bool Trained>(const Member<const Tensor<T, D>, Trained> &member) {
        const auto &[name, tensor] = member;
        if (name == "__metadata__" || name.find_first_of("\"\\\n") != std::string::npos) {
            throw std::invalid_argument(std::format("save: a tensor can't have the name `{}`", name));
        }
        if (!names.insert(name).second) {
            throw std::invalid_argument(std::format("save: two tensors have the name `{}`", name));
        }
        const size_t begin = std::exchange(end, end + tensor.size() * sizeof(T));
        entries << (names.size() > 1 ? "," : "") << '"' << name << "\":{\"dtype\":\"" << SafetensorsFile::type_name<T>()
                << "\",\"shape\":" << tensor.extents() << ",\"data_offsets\":[" << begin << "," << end << "]}";
    });
    std::string header = "{" + entries.str() + "}";
    header.resize((header.size() + 7) / 8 * 8, ' '); // The numbers start at a multiple of 8 bytes
    const uint64_t header_size = header.size();

    replace_file(path, [&](const auto &write) {
        write(&header_size, sizeof(header_size));
        write(header.data(), header.size());
        model.for_each_tensor(
            [&]<typename T, Device D, bool Trained>(const Member<const Tensor<T, D>, Trained> &member) {
                const auto values = member.value.template to<Device::CPU>().copy(); // Row by row
                write(values.elements().data, values.size() * sizeof(T));
            });
    });
}

/**
 * @brief Give a model the values from save(), also if its tensors have other floating point types or are on a GPU
 *
 * The file must have exactly the tensors of the model. Otherwise this throws, and the model stays as it was.
 */
void load(const std::derived_from<Module> auto &model, const std::filesystem::path &path) {
    no_grad ng_;
    const SafetensorsFile file(path);
    std::set<std::string> names;
    std::vector<std::function<void()>> copies;
    model.for_each_tensor([&]<typename T, Device D, bool Trained>(const Member<const Tensor<T, D>, Trained> &member) {
        const auto values = [&] {
            if constexpr (std::floating_point<T>) {
                return file.read_as<T>(member.name);
            } else {
                return file.read<T>(member.name);
            }
        }();
        if (values.extents() != member.value.extents()) {
            std::ostringstream message;
            message << "`" << path.string() << "`: `" << member.name << "` has the extents " << values.extents()
                    << ", and not " << member.value.extents() << " like in the model";
            throw std::runtime_error(message.str());
        }
        if (!member.value.layout().is_compact()) {
            throw std::invalid_argument(
                std::format("load: `{}` is a view whose elements aren't stored row by row", member.name));
        }
        names.insert(member.name);
        copies.push_back([values, tensor = member.value]() mutable { tensor.copy_from(values); });
    });
    for (const auto &name : file.names()) {
        if (!names.contains(name)) {
            throw std::runtime_error(std::format("`{}`: the model has no tensor `{}`", path.string(), name));
        }
    }
    for (const auto &copy : copies) {
        copy();
    }
}
