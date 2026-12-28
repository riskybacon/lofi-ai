/**
 * @brief The second file of test_tensor, to check that several files of a program can include the headers
 */
#include <lofi/tensor.hpp>

// double, because everything for float could also come from the first file
Tensor<double> first_row(const Tensor<double> &x) { return x.select(0, 0); }
