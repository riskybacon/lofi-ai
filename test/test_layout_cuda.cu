#include <lofi/cuda_util.hpp>
#include <lofi/layout.hpp>
#include <lofi/test_helper.hpp>

#include <cuda/std/span>

using cuda::std::span;

template <typename T> std::ostream &operator<<(std::ostream &out, const span<T> &vec) {
    out << "[";
    for (size_t i = 0; i < vec.size(); i++) {
        out << vec[i];
        if (i < vec.size() - 1) {
            out << ",";
        }
    }
    out << "]";
    return out;
}

__global__ void make_strides_row_major_kernel(ssize_t *strides, size_t *extents, size_t n) {
    span<ssize_t> strides_span{strides, n};
    span<size_t> extents_span{extents, n};
    make_strides_row_major(strides_span, extents_span);
}

void _make_strides_row_major(std_::span<ssize_t> strides, std_::span<size_t> extents) {
    const size_t n = strides.size();

    ssize_t *d_strides;
    size_t *d_extents;

    const size_t n_bytes = n * sizeof(ssize_t);
    CUDA_CALL(cudaMalloc(&d_strides, n_bytes));
    CUDA_CALL(cudaMalloc(&d_extents, n_bytes));

    cudaMemcpy(d_extents, extents.data(), n_bytes, cudaMemcpyHostToDevice);
    make_strides_row_major_kernel<<<1, 1>>>(d_strides, d_extents, n);

    CUDA_CALL(cudaDeviceSynchronize());
    CUDA_CALL(cudaMemcpy(strides.data(), d_strides, n_bytes, cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaFree(d_strides));
    CUDA_CALL(cudaFree(d_extents));
}

void test_make_strides_row_major() {
   size_t a_extents_data[3] = {2, 3, 4};
    ssize_t a_strides_data[3] = {0, 0, 0};
    ssize_t a_expected_strides_data[3] = {12, 4, 1};

    std_::span<size_t> a_extents{a_extents_data};
    std_::span<ssize_t> a_strides{a_strides_data};
    std_::span<ssize_t> a_expected_strides{a_expected_strides_data};

    _make_strides_row_major(a_strides, a_extents);
    is_equal(a_strides, a_expected_strides);

    size_t b_extents_data[3] = {3, 1, 1};
    ssize_t b_strides_data[3] = {0, 0, 0};
    ssize_t b_expected_strides_data[3] = {1, 0, 0};

    std_::span<size_t> b_extents{b_extents_data};
    std_::span<ssize_t> b_strides{b_strides_data};
    std_::span<ssize_t> b_expected_strides{b_expected_strides_data};

    _make_strides_row_major(b_strides, b_extents);
    is_equal(b_strides, b_expected_strides);

    size_t c_extents_data[4] = {4, 3, 1, 1};
    ssize_t c_strides_data[4] = {0, 0, 0, 0};
    ssize_t c_expected_strides_data[4] = {3, 1, 0, 0};

    std_::span<size_t> c_extents{c_extents_data};
    std_::span<ssize_t> c_strides{c_strides_data};
    std_::span<ssize_t> c_expected_strides{c_expected_strides_data};
    _make_strides_row_major(c_strides, c_extents);
    is_equal(c_strides, c_expected_strides);


    size_t d_extents_data[3] = {1, 2, 3};
    ssize_t d_strides_data[3] = {0, 0, 0};
    ssize_t d_expected_strides_data[3] = {0, 3, 1};

    std_::span<size_t> d_extents{d_extents_data};
    std_::span<ssize_t> d_strides{d_strides_data};
    std_::span<ssize_t> d_expected_strides{d_expected_strides_data};

    _make_strides_row_major(d_strides, d_extents);
    is_equal(d_strides, d_expected_strides);
}

int main(int argc, char **argv) {
    test_make_strides_row_major();
    std::cout << argv[0] << ": " << num_passed << " passed / " << num_tests << " total" << std::endl;

    if (num_passed < num_tests) {
        return 1;
    }
    return 0;
}