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
* For convolution on the GPU: cuDNN 9. Without it, everything else still works there, too.

### 🚀 Features

*Basic Operations*: Matrix operations like addition, multiplication, transpose,
and elementwise transformations.

*Broadcasting*: Row and column vectors can be broadcast to match the dimensions of
other matrices.

*N-dimensional tensors*: `slice`, `broadcast`, `transpose` and `view` work like in
PyTorch, without copying. [PYTORCH.md](PYTORCH.md) lists the differences. They
have all operations that a GPT and a model for images need, with gradients.

*Autograd*: Backward pass differentiation is performed automatically, with the
computational graph being traversed in a single call.

*Visualization*: Computational graph can be visualized using graphviz

*Simple*: Few dependencies, code is easy to read.

### 🛠️ Build and run

```bash
git clone https://github.com/riskybacon/lofi-ai.git
cd lofi-ai
```

#### With pixi

On Linux, [pixi](https://pixi.sh) is the easiest way. It downloads `nvcc`, cuBLAS and
PyTorch, which brings cuDNN. The rest comes from Ubuntu:

```bash
sudo apt install g++-14 cmake libopenblas-openmp-dev clang-format
```

Each of these commands builds what it needs first, in `build/release`:

```bash
pixi run example mlp   # Makes up new names
pixi run shakespeare   # Trains a small GPT on the GPU, and continues if it was stopped
pixi run write         # Lets it write a new text
pixi run test-quick    # Runs the tests that only take a few seconds
pixi run test          # Runs all tests
```

`pixi task list` shows all of them. The text and the trained model are in `data`. To train a
new model, delete `data/shakespeare`.

`pixi run shakespeare-large` trains a GPT that is four times as large, and
`pixi run write shakespeare-large` lets it write.

`pixi run digits` trains a model on the GPU that recognizes handwritten digits, and shows some of
its mistakes. `pixi run digits-cpu` does the same without a GPU.

#### Without pixi

1. Build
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

2. Run examples:
```bash
cd examples
./mlp
```

This makes up new names. `./names_gpt` does the same with a small GPT, and makes
more accurate predictions.

To train a small GPT on the plays of Shakespeare, and see what it writes:

```bash
curl -Lo shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
./gpt shakespeare.txt
```

This takes about 20 minutes on 2 CPU cores, and prints a sample every 2 minutes.
`./gpt shakespeare.txt 2000` trains for 2,000 steps instead of 10,000. It also works with
any other text.

With each sample, it saves the model in the folder `shakespeare`. If you stop the program
and start it again, it continues from there. To let a saved model write a new text:

```bash
./gpt --write shakespeare
```

The folder has the same files as a model on Hugging Face: `config.json` with the sizes of the
model and its vocabulary, and `model.safetensors` with the weights. `training.safetensors` is
only needed to continue the training.

With an Nvidia GPU, `./names_gpt_on_gpu` and `./gpt_on_gpu shakespeare.txt` do the same on the GPU. On a
Jetson AGX Orin, Shakespeare then takes about 1.5 minutes. `./names_gpt_on_gpu_bf16` and `./gpt_on_gpu_bf16` multiply
matrices with 16-bit floats, which is faster for larger models and just as accurate.

`./gpt_on_gpu_bf16 --large shakespeare.txt` trains a model with four times as many parameters in 5 minutes. It is
large enough to memorize the text, and would then be worse at the part that it isn't trained on. Dropout prevents
that: in each step of the training, a fifth of the numbers between its layers become 0. Its loss in training is
therefore higher than it would be without dropout.

To recognize handwritten digits, download the images of MNIST, and train a small model with two convolutions:

```bash
mkdir mnist
curl -L --remote-name-all --output-dir mnist \
  "https://ossci-datasets.s3.amazonaws.com/mnist/{train-images-idx3,train-labels-idx1,t10k-images-idx3,t10k-labels-idx1}-ubyte.gz"
gunzip mnist/*.gz
./digits_on_gpu mnist   # Or ./digits mnist, without a GPU
```

It sees each of the 60,000 training images five times, and then gets about 99.2% of 10,000 others right. That takes
35 seconds on the GPU of a Jetson AGX Orin, and about 9 minutes on its CPU.

[lofi-llm](https://github.com/riskybacon/lofi-llm) is an application of this library. It runs Qwen3 to 3.8, language
models with up to 27 billion parameters, and gives the same results as the version of Hugging Face.

3. Test, from the `build` directory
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

#### In your own project

Add the folder of the library in CMake:

```cmake
add_subdirectory(path/to/lofi-ai lofi-ai)
target_link_libraries(my_program PRIVATE lofi::ai)
```

With `FetchContent`, CMake can also download it. A program that uses the GPU links to
`lofi::cuda` instead, which only exists if CMake finds an `nvcc` with C++23 and
cuBLAS. If it also needs convolution, set the environment variable `CUDNN_ROOT` to the
folder of cuDNN. `test/dependency` is a small example.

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

The examples decide what the library needs. An operation is only added when an
example uses it, and the example then shows that it works. They are in the order
in which I want to build them, because later ones use parts of earlier ones.

- An example belongs here if its model is small, learns from nothing and only
  needs a small file. Anything that starts with downloaded weights belongs in
  [lofi-llm](https://github.com/riskybacon/lofi-llm).
- Each new operation is tested as described in [AGENTS.md](AGENTS.md), and each
  example is compared with the same model in PyTorch.
- The tests must stay fast. They train for a few steps at most, and the whole
  training is only run by hand.

#### 1. Shakespeare GPT: stop, save and continue

All later examples need this too.

- [x] A learning rate that changes: `cosine_learning_rate()`
- [x] Names for parameters, like `blocks.0.expand.weight`, which files need
- [x] Save the weights as safetensors, and load them into a model: `save()` and
      `load()`
- [x] Continue a training: also save the averages and the step of `Adam`, and
      the random number generator
- [x] `AdamW`: `Adam` that also makes weights a little smaller in each step
- [x] Limit the size of the gradients: `clip_grad_norm()`. This GPT doesn't use it,
      because its gradients have no outliers.
- [x] Dropout, with random numbers that are made on the GPU. The small GPT learns less
      with it, so there is also a larger one, which needs it.
- [x] Write text with a saved model, without training it again

Done when a training on the CPU that was stopped and continued ends with the
same weights as one that wasn't, and the validation loss isn't worse than before
(about 1.56). The small GPT now gets about 1.54, and the larger one 1.50.

#### 2. Recognize digits (MNIST)

The first model for images. Its score is easy to understand: how many of the
10,000 test images it gets right.

- [x] Convolution with gradients, and a layer for it: with cuDNN on the GPU, and
      with BLAS on the CPU
- [x] Pooling, with `view()` and `max()`, once for the rows and once for the columns
- [x] `relu`
- [x] `SGD` with momentum
- [x] Read the files of MNIST

Done when it gets as many test images right as the same model in PyTorch. It gets
9,919 of 10,000, and PyTorch got 9,910 and 9,922 with two seeds.

#### 3. Fine-tune Qwen3-0.6B (in lofi-llm)

Teaches a real model something new. It only trains small layers next to the
fixed weights (LoRA), which needs less memory.

- [ ] **Discuss first:** weights that need no gradient, like
      `requires_grad=False` in PyTorch. Today, only `no_grad` turns gradients
      off, and it does so for everything.
- [ ] Choose what the model should learn, and a data set for it
- [ ] Run the model with gradients. Its layers use the operations in
      `lofi/fused.hpp`, which have none.
- [ ] The small layers, and their own file for what they learned
- [ ] Compare the loss and the gradients with Hugging Face

Needs from example 1: saving, `AdamW` and the limit for gradients. Done when the
model is better at the task, on texts that it wasn't trained with.

#### 4. Make up digits (diffusion)

Starts with noise and removes a little of it in each step, until a digit is
left. Uses the data and layers of example 2.

- [ ] Join tensors, like `cat` in PyTorch
- [ ] Tell the model which step it is in, with sines and cosines. They need no
      gradient, so a table may be enough.
- [ ] Make images larger again. `broadcast()`, `copy()` and `view()` may be
      enough.
- [ ] An average of the weights over the last steps, which makes better images
      than the last weights
- [ ] Write images to a file

Done when the model of example 2 recognizes most of the digits that this one
makes up.

#### Not now

- Recurrent networks (LSTM), reinforcement learning and speech: they need little
  that the examples above don't already need.
- Fine-tuning Qwen3.5: its linear attention has no gradients.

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
