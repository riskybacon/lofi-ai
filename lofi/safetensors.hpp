/**
 * @brief Reads safetensors files, in which Hugging Face stores the weights of models
 *
 * Such a file starts with the size of a header, then the header as JSON, with the type, the extents and the position
 * of each tensor, and then the numbers. See https://github.com/huggingface/safetensors
 */
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if __has_include(<stdfloat>)
#include <stdfloat>
#endif

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <lofi/json.hpp>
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

    template <typename T>
    static constexpr std::string_view type_name() {
        if constexpr (std::same_as<T, float>) {
            return "F32";
        } else if constexpr (std::same_as<T, double>) {
            return "F64";
        } else if constexpr (std::same_as<T, int64_t>) {
            return "I64";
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
