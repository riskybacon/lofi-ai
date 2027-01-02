"""
Compares Tensor with PyTorch on random programs.

A program creates a few tensors, applies random operations to them, and calls backward(). It runs in
PyTorch while it is created. run_programs.cpp then runs the same instructions with Tensor. The
extents, values, gradients and errors must be the same.

Usage: python3 compare_random_programs.py PATH_TO_RUN_PROGRAMS [SEED] [NUMBER_OF_PROGRAMS] [--gpu]

With --gpu, PyTorch also runs on the GPU, and only operations that have kernels are used. It has to be the same
device, because 0 * NaN is NaN in a matmul on the GPU, but can be 0 on the CPU.
"""
import random
import subprocess
import sys
from collections import Counter

import torch
import torch.nn.functional as F

MAX_RANK = 5
MAX_SIZE = 500
MAX_VALUE = 1e4  # Larger values would make rounding errors visible

# PyTorch copies elements in these cases. Here it is an error, see PYTORCH.md.
ERRORS_ON_PURPOSE = ("BLAS can't read", "without copying the elements")


def numbers(values):
    return " ".join(repr(value) for value in values)


def extents(shape):
    return numbers([len(shape), *shape])


def elements(tensor):
    return numbers(tensor.detach().reshape(-1).tolist())


class Program:
    def __init__(self):
        self.tensors = []
        self.instructions = []
        self.expected = []  # The name and the tensor for each result, or None for an error
        self.leaves = []
        self.retained = []
        # PyTorch loses a part of the gradient if a view with retain_grad() is changed, so don't combine these
        self.changes_in_place = random.random() < 0.3

        for _ in range(random.randint(1, 3)):
            self.create([random.randint(1, 4) for _ in range(random.randint(1, 3))])
        for _ in range(random.randint(2, 12)):
            self.add_random_operation()
            if self.changes_in_place and random.random() < 0.3:
                self.change_in_place()
        if random.random() < 0.05:
            self.add_wrong_operation()
        else:
            self.compare_gradients()

    def create(self, shape):
        tensor = torch.randn(shape).requires_grad_()
        tensor.grad = torch.zeros(shape)  # Otherwise two gradients can use the same memory
        self.append(tensor, f"create {extents(shape)} {elements(tensor)}")
        self.leaves.append(len(self.tensors) - 1)
        return len(self.tensors) - 1

    def append(self, tensor, instruction):
        self.tensors.append(tensor)
        self.instructions.append(instruction)

    def add_random_operation(self):
        # Prefer the last tensor, so that there are long chains of operations
        i = len(self.tensors) - 1 if random.random() < 0.6 else random.randrange(len(self.tensors))
        x = self.tensors[i]
        name = random.choice(OPERATIONS)
        result = getattr(self, name)(x)
        if result is None:
            return

        out, arguments = result
        values = out.detach().abs()
        if out.dim() > MAX_RANK or out.numel() > MAX_SIZE or (values.isfinite() & (values > MAX_VALUE)).any():
            return
        self.append(out, f"{name} {i} {arguments}")

        if name in VIEWS and not self.changes_in_place and random.random() < 0.2:
            out.retain_grad()
            self.instructions.append(f"retain_grad {len(self.tensors) - 1}")
            self.retained.append(len(self.tensors) - 1)

    # Operations. Each returns the result and the arguments after the first tensor, or None if x doesn't fit.

    def slice(self, x):
        ranges = []
        for size in x.shape[: random.randint(0, x.dim())]:
            start = random.randrange(size)
            ranges.append((start, random.randint(start + 1, size)))
        bounds = [bound for start_stop in ranges for bound in start_stop]
        return x[tuple(slice(*r) for r in ranges)], numbers([len(ranges), *bounds])

    def view(self, x):
        shape, size = [], x.numel()
        while size > 1 and len(shape) < 3:
            shape.append(random.choice([n for n in range(1, size + 1) if size % n == 0]))
            size //= shape[-1]
        shape += [size] * (size > 1)
        try:
            return x.view(shape), extents(shape)
        except RuntimeError:  # Would need a copy
            return None

    def broadcast(self, x):
        shape = [size if size > 1 else random.randint(1, 3) for size in x.shape]
        shape = [random.randint(1, 3)] * random.randint(0, 1) + shape
        return x.expand(shape), extents(shape)

    def squeeze(self, x):
        axis = self.random_axis(x)
        return None if axis is None else (x.squeeze(axis), axis)

    def select(self, x):
        axis = self.random_axis(x)
        if axis is None:
            return None
        index = random.randrange(x.shape[axis])
        return x.select(axis, index), f"{axis} {index}"

    def transpose(self, x):
        axis = self.random_axis(x)
        if axis is None:
            return None
        other = self.random_axis(x)
        return x.transpose(axis, other), f"{axis} {other}"

    def add(self, x):
        return self.with_tensor(x, torch.add)

    def subtract(self, x):
        return self.with_tensor(x, torch.sub)

    def multiply(self, x):
        return self.with_tensor(x, torch.mul)

    def divide(self, x):
        return self.with_tensor(x, torch.div, lambda y: not is_near_zero(y))

    def matmul(self, x):
        # With more dimensions, PyTorch can make a copy, and then it doesn't notice changes of the original
        max_dim = 2 if self.changes_in_place else MAX_RANK
        if not 2 <= x.dim() <= max_dim:
            return None
        fitting = [
            i
            for i, y in enumerate(self.tensors)
            if 2 <= y.dim() <= max_dim
            and y.shape[-2] == x.shape[-1]
            and can_broadcast(x.shape[:-2], y.shape[:-2])
        ]
        if fitting and random.random() < 0.6:
            i = random.choice(fitting)
        else:
            i = self.create([*random.choice([[], x.shape[:-2]]), x.shape[-1], random.randint(1, 4)])
        return x @ self.tensors[i], i

    def conv2d(self, x):
        if not 1 <= x.dim() <= 4 or not x.isfinite().all():  # BLAS skips some zeros, and 0 * NaN is then 0
            return None
        # Dimensions of size 1 make images of any tensor
        shape = list(x.shape)
        while len(shape) < 4:
            shape.insert(random.randint(0, len(shape)), 1)
        window = [random.randint(1, min(3, size)) for size in shape[2:]]
        i = self.create([random.randint(1, 3), shape[1], *window])
        return F.conv2d(x.clone().view(shape), self.tensors[i]), f"{i} {extents(shape)}"

    def matmul_add(self, x):
        result = self.matmul(x)
        if result is None:
            return None
        product, i = result
        # The last tensor can be broadcast to the product, but not the other way around
        fitting = [j for j, z in enumerate(self.tensors) if can_broadcast(z.shape, product.shape, product.shape)]
        if fitting and random.random() < 0.6:
            j = random.choice(fitting)
        else:
            j = self.create([random.choice([1, size]) for size in product.shape[random.randint(0, product.dim()) :]])
        return product + self.tensors[j], f"{i} {j}"

    def add_number(self, x):
        return with_number(x, lambda x, number: x + number)

    def multiply_number(self, x):
        return with_number(x, lambda x, number: x * number)

    def divide_number(self, x):
        return with_number(x, lambda x, number: x / number)

    def number_subtract(self, x):
        return with_number(x, lambda x, number: number - x)

    def number_divide(self, x):
        # PyTorch computes 1 / x first and only needs that for the gradient, so it allows more changes
        if self.changes_in_place or is_near_zero(x):
            return None
        return with_number(x, lambda x, number: number / x)

    def pow(self, x):
        if is_near_zero(x):
            return None
        exponents = [0.5, 1.0, 2.0, 3.0, -1.0]
        if not self.changes_in_place:  # PyTorch also refuses changes if the exponent is 0
            exponents.append(0.0)
        exponent = random.choice(exponents)
        return x.pow(exponent), exponent

    def exp(self, x):
        return x.exp(), ""

    def log(self, x):
        return None if is_near_zero(x) else (x.log(), "")

    def tanh(self, x):
        return x.tanh(), ""

    def erf(self, x):
        return x.erf(), ""

    def relu(self, x):
        return F.relu(x), ""

    def gelu(self, x):
        return F.gelu(x), ""

    def silu(self, x):
        return F.silu(x), ""

    # Conversions to another element type and back
    def through_float(self, x):
        return x.to(torch.float32).to(torch.float64), ""

    def through_float16(self, x):
        return x.to(torch.float16).to(torch.float64), ""

    def through_bfloat16(self, x):
        return x.to(torch.float32).to(torch.bfloat16).to(torch.float32).to(torch.float64), ""

    def copy(self, x):
        return x.clone(), ""

    def sum_all(self, x):
        return x.sum(), ""

    def mean_all(self, x):
        return x.mean(), ""

    def sum(self, x):
        return self.along_axis(x, lambda axis, keepdim: x.sum(axis, keepdim=keepdim))

    def mean(self, x):
        return self.along_axis(x, lambda axis, keepdim: x.mean(axis, keepdim=keepdim))

    def max(self, x):
        return self.along_axis(x, lambda axis, keepdim: x.max(axis, keepdim=keepdim).values)

    def softmax(self, x):
        axis = self.random_axis(x)
        return None if axis is None else (x.softmax(axis), axis)

    def log_softmax(self, x):
        axis = self.random_axis(x)
        return None if axis is None else (x.log_softmax(axis), axis)

    def standardize(self, x):
        axis = self.random_axis(x)
        if axis is None or self.changes_in_place:  # The version in PyTorch needs other values for the gradient
            return None
        mean = x.mean(axis, keepdim=True)
        variance = x.var(axis, keepdim=True, unbiased=False)
        return (x - mean) / (variance + 0.01).sqrt(), axis

    def index(self, x):
        min_dim = 1 if self.changes_in_place else 0  # Without dimensions, the result is a view in PyTorch
        max_dim = MAX_RANK - 1 - x.dim()
        if x.dim() == 0 or max_dim < min_dim:
            return None
        shape = [random.randint(1, 3) for _ in range(random.randint(min_dim, max_dim))]
        index = torch.randint(0, x.shape[0], shape)
        return x[index], f"{extents(shape)} {elements(index)}"

    def gather(self, x):
        axis = self.random_axis(x)
        if axis is None or self.changes_in_place:  # PyTorch refuses changes, although it doesn't need the values
            return None
        shape = [random.randint(1, 3 if i == axis else size) for i, size in enumerate(x.shape)]
        index = torch.randint(0, x.shape[axis], shape)
        return x.gather(axis, index), f"{axis} {extents(shape)} {elements(index)}"

    def cross_entropy(self, x):
        if x.dim() != 2:
            return None
        labels = torch.randint(0, x.shape[1], [x.shape[0]])
        return F.cross_entropy(x, labels), f"{extents(labels.shape)} {elements(labels)}"

    # Helpers for the operations

    @staticmethod
    def random_axis(x):
        return random.randrange(x.dim()) if x.dim() > 0 else None

    def with_tensor(self, x, func, condition=lambda y: True):
        fitting = [i for i, y in enumerate(self.tensors) if can_broadcast(x.shape, y.shape) and condition(y)]
        if not fitting:
            return None
        i = random.choice(fitting)
        return func(x, self.tensors[i]), i

    def along_axis(self, x, func):
        axis = self.random_axis(x)
        if axis is None:
            return None
        keepdim = random.choice([False, True])
        return func(axis, keepdim), f"{axis} {int(keepdim)}"

    # The end of a program

    def change_in_place(self):
        i = random.randrange(len(self.tensors))
        x = self.tensors[i]
        if any(stride == 0 and size > 1 for stride, size in zip(x.stride(), x.shape)):
            return  # Repeated elements can't change
        with torch.no_grad():
            kind = random.choice(["fill_in_place", "multiply_in_place", "add_in_place"])
            if kind == "fill_in_place":
                x.fill_(1.5)
                argument = 1.5
            elif kind == "multiply_in_place":
                x.mul_(0.5)
                argument = 0.5
            else:
                fitting = [j for j, y in enumerate(self.tensors) if can_broadcast(x.shape, y.shape, x.shape)]
                argument = random.choice(fitting)
                x.add_(self.tensors[argument].clone())  # PyTorch refuses other views of the same elements
        self.instructions.append(f"{kind} {i} {argument}")

    def add_wrong_operation(self):
        """The extents don't fit, so both must refuse this"""
        i = self.create([2, 3])
        j = self.create([2, 4])
        self.instructions.append(f"{random.choice([name for name in ['add', 'multiply', 'matmul'] if name in OPERATIONS])} {i} {j}")
        self.expected.append(None)

    def compare_gradients(self):
        for i, x in enumerate(self.tensors):
            self.instructions.append(f"print_values {i}")
            self.expected.append(("values", x.detach().clone().cpu()))

        for repeat in range(random.randint(1, 3)):
            i = len(self.tensors) - 1 if repeat == 0 else random.randrange(len(self.tensors))
            gradient = torch.randn(self.tensors[i].shape)
            self.instructions.append(f"backward {i} {elements(gradient)}")
            try:
                self.tensors[i].backward(gradient, retain_graph=True)
            except RuntimeError as error:
                assert "modified by an inplace operation" in str(error), error
                self.expected.append(None)
                return

            # Only new tensors add up the gradients of several calls. This is a difference on purpose.
            for j in self.leaves + (self.retained if repeat == 0 else []):
                x = self.tensors[j]
                self.instructions.append(f"print_gradient {j}")
                self.expected.append(("gradient", torch.zeros(x.shape).cpu() if x.grad is None else x.grad.clone().cpu()))


# The names are also the names of the instructions. Views and matmul are more likely, because they are the hardest.
VIEWS = ["slice", "view", "broadcast", "squeeze", "select", "transpose"]
OPERATIONS = VIEWS * 3 + ["matmul"] * 5 + ["matmul_add"] * 3 + ["conv2d"]
OPERATIONS += ["add", "subtract", "multiply", "divide", "pow", "exp", "log", "copy"]
OPERATIONS += ["tanh", "erf", "relu", "gelu", "silu"]
OPERATIONS += ["add_number", "multiply_number", "divide_number", "number_subtract", "number_divide"]
OPERATIONS += ["sum", "mean", "max", "sum_all", "mean_all", "softmax", "log_softmax", "standardize"]
OPERATIONS += ["index", "gather", "cross_entropy"]
OPERATIONS += ["through_float", "through_float16", "through_bfloat16"]


NOT_ON_GPU = ["through_float", "through_float16", "through_bfloat16"]


def with_number(x, func):
    number = round(random.uniform(0.5, 2), 3)
    return func(x, number), number


def is_near_zero(x):
    """
    Whether some values could be 0 without rounding errors, like the sum of standardized values.

    Dividing by them or taking their logarithm would give completely different results.
    """
    return bool((x.detach().abs() < 1e-6).any())


def can_broadcast(a, b, expected=None):
    try:
        shape = torch.broadcast_shapes(a, b)
    except RuntimeError:
        return False
    return expected is None or shape == expected


def is_same(line, expected):
    """Whether a line of the output, such as `values 2 1 3 0.5 1 2`, contains the expected tensor"""
    name, tensor = expected
    actual_name, rank, *rest = line.split()
    shape = [int(size) for size in rest[: int(rank)]]
    if actual_name != name or shape != list(tensor.shape):
        return False
    actual = torch.tensor([float(value) for value in rest[int(rank) :]], device="cpu").reshape(shape)
    return torch.allclose(actual, tensor, rtol=1e-7, atol=1e-9, equal_nan=True)


def check(program, lines):
    """
    Compare the output of a program with the results of PyTorch.

    Returns None if they are the same, the message of an error that is there on purpose, or raises an AssertionError
    """
    for i, expected in enumerate(program.expected):
        line = lines[i] if i < len(lines) else "nothing"
        if line.startswith("error"):
            if expected is None:
                return None
            for message in ERRORS_ON_PURPOSE:
                if message in line:
                    return message
        assert expected is not None, f"expected an error, got: {line}"
        assert not line.startswith("error") and line != "nothing", f"expected {expected[0]}, got: {line}"
        assert is_same(line, expected), f"expected: {expected[0]} {expected[1].tolist()}\ngot: {line}"
    return None


def main():
    arguments = [argument for argument in sys.argv[1:] if argument != "--gpu"]
    if "--gpu" in sys.argv:
        if not torch.cuda.is_available():
            print("PyTorch can't use a GPU")
            return 77
        torch.set_default_device("cuda")
        OPERATIONS[:] = [name for name in OPERATIONS if name not in NOT_ON_GPU]
    executable = arguments[0]
    seed = int(arguments[1]) if len(arguments) > 1 else 1
    num_programs = int(arguments[2]) if len(arguments) > 2 else 2000

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)

    programs = [Program() for _ in range(num_programs)]
    text = "".join("program\n" + "\n".join(program.instructions) + "\n" for program in programs)
    result = subprocess.run([executable], input=text, stdout=subprocess.PIPE, text=True)
    if result.returncode == 77:
        print("There is no GPU")
        return 77
    result.check_returncode()
    outputs = result.stdout.split("program\n")[1:]
    assert len(outputs) == num_programs

    num_different = 0
    refused = Counter()
    for i, (program, lines) in enumerate(zip(programs, outputs)):
        try:
            message = check(program, lines.splitlines())
        except AssertionError as error:
            num_different += 1
            if num_different == 1:
                print(f"program {i} is different:", *program.instructions, error, "", sep="\n")
            continue
        if message:
            refused[message] += 1

    print(f"{num_programs} programs with seed {seed}, {num_different} are different")
    print(f"errors on purpose: {dict(refused)}")
    used = Counter(line.split()[0] for program in programs for line in program.instructions)
    print("instructions:", ", ".join(f"{name} {count}" for name, count in used.most_common()))

    # With too many errors, this would no longer test much
    return 1 if num_different > 0 or refused.total() > 0.1 * num_programs else 0


if __name__ == "__main__":
    sys.exit(main())
