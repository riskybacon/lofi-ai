/**
 * @brief Runs the programs that compare_random_programs.py writes, and prints their results
 *
 * Reads one instruction per line from stdin, such as `matmul 0 2`. Tensors are numbered in the order
 * in which they are created. An instruction that throws ends its program.
 *
 * With RUN_ON_GPU, all tensors are on the GPU, and only the operations that have kernels exist.
 */
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdfloat>
#include <string>
#include <tuple>
#include <vector>

#include <examples/device.hpp>

using Floats = Tensor<double, device>;
using Indexes = Tensor<size_t, device>;

/**
 * @brief The arguments of an instruction, which are read from left to right
 */
class Arguments {
    std::istringstream line_;
    std::vector<Floats> &tensors_;

  public:
    Arguments(const std::string &line, std::vector<Floats> &tensors) : line_(line), tensors_(tensors) {}

    std::string word() {
        std::string out;
        line_ >> out;
        return out;
    }

    size_t integer() { return std::stoul(word()); }
    double number() { return std::strtod(word().c_str(), nullptr); } // Can also read nan and inf
    Floats &tensor() { return tensors_.at(integer()); }
    KeepDim keepdim() { return integer() == 1 ? KeepDim::True : KeepDim::False; }

    extent_type extents() {
        extent_type out(integer());
        for (auto &extent : out) {
            extent = integer();
        }
        return out;
    }

    Dims<Range> ranges() {
        Dims<Range> out(integer());
        for (auto &[start, stop] : out) {
            start = integer();
            stop = integer();
        }
        return out;
    }

    Floats new_tensor(const extent_type &extents) {
        Tensor<double> out(extents);
        for (auto &x : out) {
            x = number();
        }
        no_grad ng_;
        return out.to<device>();
    }

    Indexes indexes() {
        Tensor<size_t> out(extents());
        for (auto &x : out) {
            x = integer();
        }
        return out.to<device>();
    }
};

// Read the arguments one after the other, because C++ doesn't define an order for the arguments of a call
template <typename Func>
auto with_tensor(Func func) {
    return [func](Arguments &args) {
        const Floats x = args.tensor();
        return func(x, args);
    };
}

template <typename Func>
auto with_two_tensors(Func func) {
    return [func](Arguments &args) {
        const Floats x = args.tensor();
        const Floats y = args.tensor();
        return func(x, y);
    };
}

template <typename Func>
auto with_number(Func func) {
    return with_tensor([func](const Floats &x, Arguments &args) { return func(x, args.number()); });
}

template <typename Func>
auto with_axis(Func func) {
    return with_tensor([func](const Floats &x, Arguments &args) { return func(x, args.integer()); });
}

template <typename Func>
auto with_axis_and_keepdim(Func func) {
    return with_tensor([func](const Floats &x, Arguments &args) {
        const size_t axis = args.integer();
        return func(x, axis, args.keepdim());
    });
}

// Each of these creates a tensor
const std::map<std::string, std::function<Floats(Arguments &)>> operations = {
    {"create", [](Arguments &args) { return args.new_tensor(args.extents()); }},

    {"slice", with_tensor([](const auto &x, auto &args) { return x.slice(args.ranges()); })},
    {"view", with_tensor([](const auto &x, auto &args) { return x.view(args.extents()); })},
    {"broadcast", with_tensor([](const auto &x, auto &args) { return x.broadcast(args.extents()); })},
    {"squeeze", with_axis([](const auto &x, auto axis) { return x.squeeze({axis}); })},
    {"select", with_tensor([](const auto &x, auto &args) {
         const size_t axis = args.integer();
         return x.select(axis, args.integer());
     })},
    {"transpose", with_tensor([](const auto &x, auto &args) {
         const size_t axis = args.integer();
         return x.transpose(axis, args.integer());
     })},

    {"add", with_two_tensors([](const auto &x, const auto &y) { return x + y; })},
    {"subtract", with_two_tensors([](const auto &x, const auto &y) { return x - y; })},
    {"multiply", with_two_tensors([](const auto &x, const auto &y) { return x * y; })},
    {"divide", with_two_tensors([](const auto &x, const auto &y) { return x / y; })},

    {"add_number", with_number([](const auto &x, double y) { return x + y; })},
    {"multiply_number", with_number([](const auto &x, double y) { return x * y; })},
    {"divide_number", with_number([](const auto &x, double y) { return x / y; })},
    {"number_subtract", with_number([](const auto &x, double y) { return y - x; })},
    {"number_divide", with_number([](const auto &x, double y) { return y / x; })},
    {"pow", with_number([](const auto &x, double y) { return x.pow(y); })},

    {"exp", with_tensor([](const auto &x, auto &) { return x.exp(); })},
    {"log", with_tensor([](const auto &x, auto &) { return x.log(); })},
    {"tanh", with_tensor([](const auto &x, auto &) { return x.tanh(); })},
    {"erf", with_tensor([](const auto &x, auto &) { return x.erf(); })},
    {"relu", with_tensor([](const auto &x, auto &) { return relu(x); })},
    {"gelu", with_tensor([](const auto &x, auto &) { return gelu(x); })},
    {"silu", with_tensor([](const auto &x, auto &) { return silu(x); })},
    {"copy", with_tensor([](const auto &x, auto &) { return x.copy(); })},
    {"sum_all", with_tensor([](const auto &x, auto &) { return x.sum(); })},
    {"mean_all", with_tensor([](const auto &x, auto &) { return x.mean(); })},

    {"standardize", with_axis([](const auto &x, auto axis) { return x.standardize(axis, 0.01).values; })},
    {"sum", with_axis_and_keepdim([](const auto &x, auto axis, auto keep) { return x.sum(axis, keep); })},
    {"mean", with_axis_and_keepdim([](const auto &x, auto axis, auto keep) { return x.mean(axis, keep); })},

    {"softmax", with_axis([](const auto &x, auto axis) { return x.softmax(axis); })},
    {"log_softmax", with_axis([](const auto &x, auto axis) { return x.log_softmax(axis); })},
    {"max", with_axis_and_keepdim([](const auto &x, auto axis, auto keep) { return x.max(axis, keep).values; })},
    {"index", with_tensor([](const auto &x, auto &args) { return x[args.indexes()]; })},
    {"cross_entropy", with_tensor([](const auto &x, auto &args) { return cross_entropy(x, args.indexes()); })},
    {"gather", with_tensor([](const auto &x, auto &args) {
         const size_t axis = args.integer();
         return x.gather(axis, args.indexes());
     })},

    {"conv2d",
     [](Arguments &args) {
         const Floats x = args.tensor();
         const Floats weight = args.tensor();
         return conv2d(x.copy().view(args.extents()), weight);
     }},
    {"matmul", with_two_tensors([](const auto &x, const auto &y) { return matmul(x, y); })},
    {"matmul_add",
     [](Arguments &args) {
         const Floats x = args.tensor();
         const Floats y = args.tensor();
         return matmul_add(x, y, args.tensor());
     }},

#ifndef RUN_ON_GPU
    // These have no kernels yet
    {"through_float", with_tensor([](const auto &x, auto &) { return x.template to<float>().template to<double>(); })},
    {"through_float16",
     with_tensor([](const auto &x, auto &) { return x.template to<std::float16_t>().template to<double>(); })},
    // PyTorch always converts to bfloat16 through float, see PYTORCH.md
    {"through_bfloat16", with_tensor([](const auto &x, auto &) {
         return x.template to<float>().template to<std::bfloat16_t>().template to<float>().template to<double>();
     })},
#endif
};

void print(const std::string &name, const Floats &x) {
    std::cout << name << " " << x.rank();
    for (const size_t extent : x.extents()) {
        std::cout << " " << extent;
    }
    for (const double value : x.to<Device::CPU>()) {
        std::cout << " " << value;
    }
    std::cout << "\n";
}

// These change or print a tensor
const std::map<std::string, std::function<void(Arguments &)>> commands = {
    {"retain_grad", [](Arguments &args) { args.tensor().retain_grad(); }},
    {"zero_grad", [](Arguments &args) { args.tensor().zero_grad(); }},
    {"print_values", [](Arguments &args) { print("values", args.tensor()); }},
    {"print_gradient", [](Arguments &args) { print("gradient", args.tensor().grad()); }},
    {"backward",
     [](Arguments &args) {
         const Floats x = args.tensor();
         x.backward(args.new_tensor(x.extents()));
     }},
    {"fill_in_place",
     [](Arguments &args) {
         no_grad ng_;
         Floats x = args.tensor();
         x = args.number();
     }},
    {"add_in_place",
     [](Arguments &args) {
         no_grad ng_;
         Floats x = args.tensor();
         x += args.tensor();
     }},
    {"multiply_in_place",
     [](Arguments &args) {
         no_grad ng_;
         Floats x = args.tensor();
         x *= args.number();
     }},
};

int main() {
#ifdef RUN_ON_GPU
    int num_gpus = 0;
    if (cudaGetDeviceCount(&num_gpus) != cudaSuccess || num_gpus == 0) {
        return 77; // Skips the test
    }
#endif
    std::vector<Floats> tensors;
    bool failed = false;
    std::cout << std::setprecision(17);

    for (std::string line; std::getline(std::cin, line);) {
        if (line == "program") {
            std::cout << "program\n";
            tensors.clear();
            failed = false;
            continue;
        }
        if (failed) {
            continue;
        }

        Arguments args(line, tensors);
        const std::string name = args.word();
        try {
            if (commands.contains(name)) {
                commands.at(name)(args);
            } else {
                tensors.push_back(operations.at(name)(args));
            }
        } catch (const std::exception &e) {
            std::cout << "error " << name << ": " << e.what() << "\n";
            failed = true;
        }
    }
    return 0;
}
