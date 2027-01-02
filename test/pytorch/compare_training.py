"""
Trains the same small GPT with Tensor and with PyTorch, and compares them after each step.

Both get the same start values and batches. PyTorch uses its own layer norm, attention, GELU, cross
entropy and AdamW, so a mistake in any of them, or in a gradient, shows up as a different loss.

Every second step has dropout. Masks calculates which numbers it drops, in the same way as Tensor.

Usage: python3 compare_training.py PATH_TO_TRAIN_GPT TEXT_FILE [NUMBER_OF_STEPS]
"""
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

VOCAB_SIZE, CONTEXT_SIZE, CHANNELS, HEADS, LAYERS = 27, 16, 32, 4, 2
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.1
DROPOUT = 0.1
MAX_NORM = 1.0  # Some gradients are longer, and some aren't
TOLERANCE = 1e-9  # In double precision, only rounding errors are left


def start_values():
    """All parameters, in the order of Gpt::parameters()"""
    weight = lambda *shape: torch.randn(shape) * 0.02
    linear = lambda n_in, n_out: [weight(n_in, n_out), torch.zeros(n_out)]
    norm = lambda: [torch.ones(CHANNELS), torch.zeros(CHANNELS)]

    parameters = [weight(VOCAB_SIZE, CHANNELS), weight(CONTEXT_SIZE, CHANNELS)]
    for _ in range(LAYERS):
        parameters += norm() + linear(CHANNELS, 3 * CHANNELS) + linear(CHANNELS, CHANNELS)
        parameters += norm() + linear(CHANNELS, 4 * CHANNELS) + linear(4 * CHANNELS, CHANNELS)
    parameters += norm() + linear(CHANNELS, VOCAB_SIZE)
    return [p.requires_grad_() for p in parameters]


class Masks:
    """Makes the same masks for dropout as Tensor, with keys from a std::mt19937"""

    def __init__(self, seed):
        self.gen = np.random.RandomState(seed)

    def __call__(self, x):
        key = self.gen.randint(2**32, size=2, dtype=np.uint32).astype(np.uint64)[::-1].copy()
        low, shift = np.uint64(0xFFFFFFFF), np.uint64(32)
        zeros = np.zeros((x.numel() + 3) // 4, np.uint64)
        c = [np.arange(len(zeros), dtype=np.uint64), zeros, zeros, zeros]
        for _ in range(10):  # Philox, see lofi/shared/random.hpp
            a, b = np.uint64(0xD2511F53) * c[0], np.uint64(0xCD9E8D57) * c[2]
            c = [(b >> shift) ^ c[1] ^ key[0], b & low, (a >> shift) ^ c[3] ^ key[1], a & low]
            key = (key + np.array([0x9E3779B9, 0xBB67AE85], np.uint64)) & low
        kept = np.stack(c, 1).reshape(-1)[: x.numel()] >= int(DROPOUT * 2**32)
        return x * torch.from_numpy(kept).view(x.shape) / (1 - DROPOUT)


def attention_with_dropout(q, k, v, dropout):
    """PyTorch's own attention can only drop other numbers"""
    later = torch.ones(CONTEXT_SIZE, CONTEXT_SIZE, dtype=torch.bool).triu(1)
    scores = (q @ k.mT / q.shape[-1] ** 0.5).masked_fill(later, -torch.inf)
    return dropout(scores.softmax(-1)) @ v


def gpt_loss(parameters, tokens, next_tokens, masks=None):
    remaining = iter(parameters)
    norm = lambda x: F.layer_norm(x, (CHANNELS,), next(remaining), next(remaining))
    linear = lambda x: x @ next(remaining) + next(remaining)
    split_heads = lambda x: x.view(*tokens.shape, HEADS, -1).transpose(1, 2)

    dropout = masks or (lambda x: x)

    h = dropout(next(remaining)[tokens] + next(remaining))
    for _ in range(LAYERS):
        q, k, v = [split_heads(x) for x in linear(norm(h)).split(CHANNELS, dim=2)]
        if masks:
            collected = attention_with_dropout(q, k, v, dropout)
        else:
            collected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + dropout(linear(collected.transpose(1, 2).reshape(h.shape)))
        h = h + dropout(linear(F.gelu(linear(norm(h)))))
    return F.cross_entropy(linear(norm(h)).flatten(0, 1), next_tokens.flatten())


def numbers(tensor):
    return " ".join(repr(value) for value in tensor.reshape(-1).tolist())


def compare(path, program, losses, parameters):
    """
    Run the same training with Tensor, and compare the losses and the trained parameters

    Returns the exit code of the test.
    """
    result = subprocess.run([path], input="\n".join(program), capture_output=True, text=True)
    if result.returncode == 77:
        print("There is no GPU")
        return 77
    result.check_returncode()
    actual = torch.tensor([float(line) for line in result.stdout.split()])
    expected = torch.tensor(losses)
    expected_parameters = torch.cat([p.detach().flatten() for p in parameters])

    loss_error = (actual[: len(losses)] - expected).abs().max().item()
    parameter_error = (actual[len(losses) :] - expected_parameters).abs().max().item()
    print(f"{len(losses)} steps, {len(expected_parameters)} parameters, loss {losses[0]:.4f} to {losses[-1]:.4f}")
    print(f"largest difference: loss {loss_error:.1e}, parameters {parameter_error:.1e}")
    return 0 if max(loss_error, parameter_error) < TOLERANCE else 1


def main():
    path, text_file = sys.argv[1:3]
    num_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)

    # The letters are 1 to 26, and everything else is 0
    with open(text_file) as file:
        text = torch.tensor([max(0, ord(c) - 96) if c <= "z" else 0 for c in file.read().lower()])

    parameters = start_values()
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    config = [VOCAB_SIZE, CONTEXT_SIZE, CHANNELS, HEADS, LAYERS, DROPOUT, num_steps, BATCH_SIZE, LEARNING_RATE,
              WEIGHT_DECAY, MAX_NORM]
    program = [" ".join(map(str, config))] + [numbers(p) for p in parameters]

    losses = []
    num_clipped = 0
    masks = Masks(0)
    for step in range(num_steps):
        starts = torch.randint(len(text) - CONTEXT_SIZE, (BATCH_SIZE, 1))
        pieces = text[starts + torch.arange(CONTEXT_SIZE + 1)]
        tokens, next_tokens = pieces[:, :-1], pieces[:, 1:]
        program += [numbers(tokens), numbers(next_tokens)]

        loss = gpt_loss(parameters, tokens, next_tokens, masks if step % 2 == 1 else None)
        losses.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        num_clipped += (torch.nn.utils.clip_grad_norm_(parameters, MAX_NORM) > MAX_NORM).item()
        optimizer.step()

    print(f"{num_clipped} gradients were too long")
    return compare(path, program, losses, parameters)


if __name__ == "__main__":
    sys.exit(main())
