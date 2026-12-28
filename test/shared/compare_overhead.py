"""
Checks that kernels with tiles need about as many instructions as the same kernels by hand.

It counts the instructions in the PTX that nvcc writes for overhead.cpp. This isn't the speed, but a
tile that the compiler can't simplify is easy to see: it needs function calls, memory on the stack or
many times more instructions.

Usage: python3 compare_overhead.py COMMAND... where the command prints the PTX of overhead.cpp
"""
import re
import subprocess
import sys

MAX_RATIO = 1.25


def main():
    ptx = subprocess.run(sys.argv[1:], capture_output=True, text=True, check=True).stdout
    kernels = {}
    for name, body in re.findall(r"\.entry (\w+)\(.*?\n\{(.*?)\n\}", ptx, re.DOTALL):
        lines = [line.strip() for line in body.splitlines()]
        kernels[name] = [line for line in lines if line.endswith(";") and not line.startswith(".")]
        if "__local_depot" in body or any(line.startswith("call") for line in lines):
            print(f"{name} uses the stack or calls functions")
            kernels[name] *= 100

    names = [name.removesuffix("_with_tiles") for name in kernels if name.endswith("_with_tiles")]
    if not names:
        sys.exit("found no kernels")
    failed = False
    for name in names:
        tiles, by_hand = len(kernels[f"{name}_with_tiles"]), len(kernels[f"{name}_by_hand"])
        print(f"{name}: {tiles} instructions with tiles, {by_hand} by hand")
        failed = failed or tiles > MAX_RATIO * by_hand
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
