# lofi-ai

### 📚 Overview

lofi-ai is a C++ machine learning framework created for educational
purposes. Inspired by Andrej Karpathy's
[micrograd](https://github.com/karpathy/micrograd), it builds upon my earlier
project, [micrograd_cpp](https://github.com/riskybacon/micrograd_cpp).

The project provides a simplified implementation of common ML components,
including automatic differentiation.

I'm developing this library as a hands-on way to deepen my understanding of
machine learning frameworks. I'm specifically interested in CUDA support.

### 📋 Requirements / Dependencies

* g++ 14 or newer, or another compiler with the same C++23 features
* Openblas
* CMake
* To use an Nvidia GPU: `nvcc` 13.3 or newer, and cuBLAS. Without them, everything else still works.

### 🚀 Features

*Basic Operations*: Matrix operations like addition, multiplication, transpose,
and elementwise transformations.

*Broadcasting*: Row and column vectors can be broadcast to match the dimensions of
other matrices.

*N-dimensional tensors*: `slice`, `broadcast`, `transpose` and `view` work like in
PyTorch, without copying. [PYTORCH.md](PYTORCH.md) lists the differences. They
have all operations that a GPT needs, with gradients. The older layers still use
matrices.

*Autograd*: Backward pass differentiation is performed automatically, with the
computational graph being traversed in a single call.

*Visualization*: Computational graph can be visualized using graphviz

*Simple*: Few dependencies, code is easy to read.

### 🛠️ Build and run

1. Clone the repository:
```bash
git clone https://github.com/riskybacon/lofi-ai.git
cd lofi-ai
```

2. Build
```bash
mkdir build
cd build
cmake \
  -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_BUILD_TYPE=Release \
  -DOpenBLAS_DIR=/path/to/openblas/cmake \
  ..
make -j
```

3. Run examples:
```bash
cd examples
./mlp
```

This makes up new names. `./names_gpt` does the same with a small GPT, and makes
more accurate predictions.

To train a small GPT on the plays of Shakespeare, and see what it writes:

```bash
curl -LO https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
./gpt input.txt
```

This takes about 20 minutes on 2 CPU cores, and prints a sample every 2 minutes.
`./gpt input.txt 2000` trains for 2,000 steps instead of 10,000. It also works with
any other text.

With an Nvidia GPU, `./names_gpt_on_gpu` and `./gpt_on_gpu input.txt` do the same on the GPU. On a
Jetson AGX Orin, Shakespeare then takes about 1.5 minutes. `./names_gpt_on_gpu_bf16` and `./gpt_on_gpu_bf16` multiply
matrices with 16-bit floats, which is faster for larger models and just as accurate.

`./qwen` continues a text with [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base), a language model with
600 million parameters. Download it first, which needs 1.2 GB:

```bash
mkdir qwen3
for file in config.json tokenizer.json model.safetensors; do
  curl -L -o qwen3/$file https://huggingface.co/Qwen/Qwen3-0.6B-Base/resolve/main/$file
done
./qwen qwen3 "The capital of France is" 50
```

On a Jetson AGX Orin, `./qwen_on_gpu_bf16` writes 127 tokens per second, `./qwen_on_gpu` 63, and `./qwen` 8 on the CPU.

It also works with the text part of Qwen3.5 and later models, like
[Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base), which writes 106 tokens per second there. Download all
of their `.safetensors` files to the same folder.

4. Test, from the `build` directory
```bash
ctest -LE pytorch --output-on-failure
```

The `format` test checks that the code is formatted. It is disabled if
clang-format isn't installed.

If you have PyTorch installed, also check that the results are the same as in
PyTorch, with

```bash
ctest -L pytorch --output-on-failure
```

One of these tests runs 2,000 random programs with `Tensor` and with PyTorch. To
run other ones, for example 10,000 with the seed 7:

```bash
python3 ../test/pytorch/compare_random_programs.py ./test/pytorch/run_programs 7 10000
```

See MACOS.md for MacOS specific instructions.

To use the library in your own project, add its folder in CMake:

```cmake
add_subdirectory(path/to/lofi-ai lofi-ai)
target_link_libraries(my_program PRIVATE lofi::ai)
```

With `FetchContent`, CMake can also download it. A program that uses the GPU links to
`lofi::cuda` instead, which only exists if CMake finds an `nvcc` with C++23 and
cuBLAS. `test/dependency` is a small example.

Without CMake, include the headers and link to OpenBLAS. Compile with
`-std=c++23 -O3 -fopenmp -fno-math-errno`. The last one lets the compiler use
vector instructions for square roots, which makes `Adam` faster.

### ⏱️ Performance

Use an OpenBLAS that was built with OpenMP. The one that Ubuntu installs by
default has its own threads, which compete with the ones of OpenMP. That can make
training several times slower. On Ubuntu:

```bash
sudo apt install libopenblas-openmp-dev
cmake \
  -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_BUILD_TYPE=Release \
  -DOpenBLAS_DIR=/usr/lib/$(uname -m)-linux-gnu/openblas-openmp/cmake/openblas \
  ..
```

To measure a training step and its parts on your computer:

```bash
./benchmark/training_step
```

It also says so if the OpenBLAS that it uses has its own threads. Set
`OMP_NUM_THREADS` to try fewer cores.

### 🧪 Example:

Example training loop for a simple network:

```cpp
auto W = Tensor<float>::randn({num_tokens, num_tokens}, gen);
auto x = one_hot<float>(tokens, num_tokens);

for (size_t step = 0; step < num_steps; ++step) {
    // Forward
    auto logits = matmul(x, W);
    auto counts = logits.exp();
    auto probabilities = counts / counts.sum(1, KeepDim::True);

    // Loss
    auto loss = -probabilities.log().gather(1, next_tokens.view({n, 1})).mean();

    // Backward
    loss.zero_grad();
    loss.backward();

    // Weight update
    no_grad ng_;
    W -= learning_rate * W.grad();
}
```

![one_layer](one_layer.svg)

### 📝 TODO

- [ ] Add features
  - [x] max()
  - [x] Transformer blocks
  - [ ] Forward pass graph capture / delayed execution
- [ ] Increase test coverage
  - [ ] Carefully verify correctness
- [ ] Add Perfetto support
- [ ] Optimize for CPU
  - [x] Faster matmul
  - [ ] Fuse kernels in backward pass
- [ ] Add CUDA support
  - [ ] CUDA-based matmul replacement
  - [ ] cuDNN

### 🤝 Contributing

Contributions are welcome! If you have ideas for improving this project or find
any bugs, feel free to open an issue or submit a pull request.

### 🪪 License

This project is licensed under the MIT License. See the LICENSE file for more
information.

### References

* [micrograd](https://github.com/karpathy/micrograd)
* [micrograd video](https://www.youtube.com/watch?v=VMj-3S1tku0)
* [Building makemore Part 4: Becoming a Backprop Ninja](https://www.youtube.com/watch?v=q8SA3rM6ckI)
* [micrograd_cpp](https://github.com/riskybacon/micrograd_cpp)
