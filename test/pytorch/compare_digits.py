"""
Trains the model of examples/digits.hpp with Tensor and with PyTorch, and compares them after each step.

Both get the same start values and images. PyTorch uses its own convolution, pooling and SGD, so a mistake in any of
them, or in a gradient, shows up as a different loss. The images are random numbers, and the model is smaller than in
the example.

Usage: python3 compare_digits.py PATH_TO_TRAIN_DIGITS
"""
import sys

import torch
import torch.nn.functional as F

from compare_training import compare, numbers

CHANNELS, HIDDEN = 4, 16
NUM_STEPS = 30
BATCH_SIZE = 8
LEARNING_RATE = 0.05
MOMENTUM = 0.9


def main():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)

    lines = torch.nn.Conv2d(1, CHANNELS, 3)
    shapes = torch.nn.Conv2d(CHANNELS, 2 * CHANNELS, 3)
    hidden = torch.nn.Linear(2 * CHANNELS * 12 * 12, HIDDEN)
    digits = torch.nn.Linear(HIDDEN, 10)
    parameters = [p for layer in (lines, shapes, hidden, digits) for p in layer.parameters()]
    # The weight of our linear layers has a column for each result, and in PyTorch it has a row
    ours = lambda: [p.T if p.dim() == 2 else p for p in parameters]

    config = [CHANNELS, HIDDEN, NUM_STEPS, BATCH_SIZE, LEARNING_RATE, MOMENTUM]
    program = [" ".join(map(str, config))] + [numbers(p) for p in ours()]
    optimizer = torch.optim.SGD(parameters, lr=LEARNING_RATE, momentum=MOMENTUM)
    losses = []
    patterns = torch.randn(10, 1, 28, 28)  # Each label has its own, so that there is something to learn
    for _ in range(NUM_STEPS):
        labels = torch.randint(10, (BATCH_SIZE,))
        images = patterns[labels] + torch.randn(BATCH_SIZE, 1, 28, 28)
        program += [numbers(images), numbers(labels)]

        x = F.max_pool2d(F.relu(shapes(F.relu(lines(images)))), 2)
        loss = F.cross_entropy(digits(F.relu(hidden(x.flatten(1)))), labels)
        losses.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return compare(sys.argv[1], program, losses, ours())


if __name__ == "__main__":
    sys.exit(main())
