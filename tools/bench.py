"""Benchmark the shipped allocation record on a small and a large table.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
    python tools/bench.py --scale both
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from memoryfit import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.90
SIZE_MAX = 96
TOL = 0.10

BPP = (1, 2, 4, 8, 16, 12, 6, 3)
SIDES = (256, 512, 1024, 2048)

SCENES = {
    "small": {"rows": 80, "queries": 60, "mip_choices": (1,), "array_choices": (1,)},
    "large": {"rows": 280, "queries": 200, "mip_choices": (1, 2, 4, 8), "array_choices": (1, 2, 4, 8)},
}


def make_textures(seed, rows=260, queries=180, mip_choices=(1, 2, 4, 8), array_choices=(1, 2, 4, 8)):
    """Deterministic texture table: honest allocation sizes in bytes."""
    rng = random.Random(seed)

    def size_of(fmt, width, height, mips, array):
        return int(round(width * height * BPP[fmt] * array * (1.0 + 0.75 * (mips - 1))))

    samples = []
    for index in range(rows):
        fmt = rng.randrange(8)
        width = rng.choice(SIDES)
        height = rng.choice(SIDES)
        mips = rng.choice(list(mip_choices))
        array = rng.choice(list(array_choices))
        samples.append((index + 1, fmt, width, height, mips, array,
                        size_of(fmt, width, height, mips, array)))
    probes = []
    for index in range(queries):
        fmt = rng.randrange(8)
        width = rng.choice(SIDES)
        height = rng.choice(SIDES)
        mips = rng.choice(list(mip_choices))
        array = rng.choice(list(array_choices))
        probes.append((index + 1, fmt, width, height, mips, array))
    truth = [size_of(fmt, width, height, mips, array) for _t, fmt, width, height, mips, array in probes]
    return samples, probes, truth


def size_quality(preds, truth, tol=TOL):
    if len(preds) != len(truth) or not truth:
        return 0.0
    total = 0.0
    for pred, real in zip(preds, truth):
        real = max(float(real), 1.0)
        total += max(0.0, 1.0 - abs(float(pred) - real) / (tol * real))
    return total / len(truth)


def run(scale, seed):
    options = dict(SCENES[scale])
    samples, probes, truth = make_textures(seed, **options)
    data = serialize(fit(samples))
    quality = size_quality(score(deserialize(data), probes), truth)
    passed = quality >= QUALITY_MIN and len(data) <= SIZE_MAX
    print(
        "scale=%-5s rows=%3d probes=%3d quality=%.4f (min %.2f) size=%3d bytes (max %d) pass=%s"
        % (scale, options["rows"], options["queries"], quality, QUALITY_MIN, len(data), SIZE_MAX, passed)
    )
    return passed


def main(argv=None):
    parser = argparse.ArgumentParser(description="allocation size benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    return 0 if all(run(scale, args.seed) for scale in scales) else 1


if __name__ == "__main__":
    sys.exit(main())