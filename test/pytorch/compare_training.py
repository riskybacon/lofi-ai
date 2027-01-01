"""
Trains the same small GPT with Tensor and with PyTorch, and compares them after each step.

Both get the same start values and batches. PyTorch uses its own layer norm, attention, GELU, cross
entropy and AdamW, so a mistake in any of them, or in a gradient, shows up as a different loss.

Usage: python3 compare_training.py PATH_TO_TRAIN_GPT TEXT_FILE [NUMBER_OF_STEPS]
"""
import subprocess
import sys

import torch
import torch.nn.functional as F

VOCAB_SIZE, CONTEXT_SIZE, CHANNELS, HEADS, LAYERS = 27, 16, 32, 4, 2
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.1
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


def gpt_loss(parameters, tokens, next_tokens):
    remaining = iter(parameters)
    norm = lambda x: F.layer_norm(x, (CHANNELS,), next(remaining), next(remaining))
    linear = lambda x: x @ next(remaining) + next(remaining)
    split_heads = lambda x: x.view(*tokens.shape, HEADS, -1).transpose(1, 2)

    h = next(remaining)[tokens] + next(remaining)
    for _ in range(LAYERS):
        q, k, v = [split_heads(x) for x in linear(norm(h)).split(CHANNELS, dim=2)]
        collected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + linear(collected.transpose(1, 2).reshape(h.shape))
        h = h + linear(F.gelu(linear(norm(h))))
    return F.cross_entropy(linear(norm(h)).flatten(0, 1), next_tokens.flatten())


def numbers(tensor):
    return " ".join(repr(value) for value in tensor.reshape(-1).tolist())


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
    config = [VOCAB_SIZE, CONTEXT_SIZE, CHANNELS, HEADS, LAYERS, num_steps, BATCH_SIZE, LEARNING_RATE,
              WEIGHT_DECAY, MAX_NORM]
    program = [" ".join(map(str, config))] + [numbers(p) for p in parameters]

    expected = []
    num_clipped = 0
    for _ in range(num_steps):
        starts = torch.randint(len(text) - CONTEXT_SIZE, (BATCH_SIZE, 1))
        pieces = text[starts + torch.arange(CONTEXT_SIZE + 1)]
        tokens, next_tokens = pieces[:, :-1], pieces[:, 1:]
        program += [numbers(tokens), numbers(next_tokens)]

        loss = gpt_loss(parameters, tokens, next_tokens)
        expected.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        num_clipped += (torch.nn.utils.clip_grad_norm_(parameters, MAX_NORM) > MAX_NORM).item()
        optimizer.step()

    result = subprocess.run([path], input="\n".join(program), capture_output=True, text=True)
    if result.returncode == 77:
        print("There is no GPU")
        return 77
    result.check_returncode()
    actual = torch.tensor([float(line) for line in result.stdout.split()])
    losses, actual_parameters = actual[:num_steps], actual[num_steps:]
    expected = torch.tensor(expected)
    expected_parameters = torch.cat([p.detach().flatten() for p in parameters])

    loss_error = (losses - expected).abs().max().item()
    parameter_error = (actual_parameters - expected_parameters).abs().max().item()
    print(f"{num_steps} steps, {len(expected_parameters)} parameters, loss {expected[0]:.4f} to {expected[-1]:.4f}")
    print(f"{num_clipped} gradients were too long")
    print(f"largest difference: loss {loss_error:.1e}, parameters {parameter_error:.1e}")
    return 0 if max(loss_error, parameter_error) < TOLERANCE else 1


if __name__ == "__main__":
    sys.exit(main())
