"""Public acceptance tests for sec20-gpu-memory-budget (multi-objective)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
for _candidate in (
    _HERE.parents[1] / "src",
    _HERE.parents[2] / "sec20-gpu-memory-budget" / "src",
):
    if (_candidate / "memoryfit" / "__init__.py").is_file():
        sys.path.insert(0, str(_candidate))
        break

import memoryfit as mod  # noqa: E402

QUALITY_MIN = 0.90
SIZE_MAX = 96
TOL = 0.10

BPP = (1, 2, 4, 8, 16, 12, 6, 3)
SIDES = (256, 512, 1024, 2048)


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


def _evaluate(seed, **kwargs):
    samples, probes, truth = make_textures(seed, **kwargs)
    model = mod.fit(samples)
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, probes)
    assert len(preds) == len(probes)
    assert all(int(value) > 0 for value in preds)
    assert mod.score(restored, probes) == preds
    return size_quality(preds, truth), len(data), samples, probes, truth, model, restored


def _check(seed, **kwargs):
    quality, size, samples, probes, truth = _evaluate(seed, **kwargs)[:5]
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX
    return quality, size


def test_public_mip_chains():
    quality, size = _check(101, rows=280, queries=200)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def test_public_roundtrip_keeps_sizes():
    quality, size, samples, probes, truth, model, restored = _evaluate(113, rows=260, queries=180)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX
    assert mod.score(restored, probes) == mod.score(model, probes)


def test_public_bytes_are_stable():
    quality, size, samples, probes, truth, model, restored = _evaluate(127, rows=300, queries=190)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX
    assert mod.serialize(restored) == mod.serialize(model)


def test_public_two_tables():
    for seed, kwargs in (
        (139, {"rows": 240, "queries": 170, "mip_choices": (1, 2, 4), "array_choices": (1, 2)}),
        (149, {"rows": 320, "queries": 210, "mip_choices": (1, 4, 8), "array_choices": (1, 4, 8)}),
    ):
        quality, size = _evaluate(seed, **kwargs)[:2]
        assert quality >= QUALITY_MIN
        assert size <= SIZE_MAX


def test_public_deep_arrays():
    quality, size = _check(157, rows=280, queries=200, array_choices=(2, 4, 8))
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX