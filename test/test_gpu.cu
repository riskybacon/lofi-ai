#include <iostream>

#include <lofi/cuda_util.hpp>
// #include <lofi/tensor.hpp>
// #include <lofi/test_helper.hpp>

#include <memory>
#include <stdexcept>

// template <typename T> struct TensorOps<T, Device::CPU> {
//     using tensor_t = Tensor<T, Device::CPU>;

//     static void add(tensor_t &z, const tensor_t &x, const tensor_t &y) {
//         std::cout << "CPU add" << std::endl;
//         // for (size_t i = 0; i < z.size_; i++) {
//         //     z.data_[i] = x.data_[i] + y.data_[i];
//         // }
//     }
// };

// template <typename T> struct TensorOps<T, Device::GPU> {
//     using tensor_t = Tensor<T, Device::GPU>;

//     static void add(tensor_t &z, const tensor_t &x, const tensor_t &y) {
//         std::cout << "GPU add" << std::endl;
//         // Placeholder for GPU addition
//     }
// };

// template<typename T, Device Device>
// void test_add() {

//     Tensor<T, Device> lhs({12});
//     Tensor<T, Device> rhs({12});

//     auto out = lhs + rhs;
// }

int main(int argc, char **argv) {
    // test_add<float, Device::CUDA>();
    // test_add<float, Device::CPU>();

    // std::cout << argv[0] << ": " << num_passed << " passed / " << num_tests << " total" << std::endl;
    return 0;
}
