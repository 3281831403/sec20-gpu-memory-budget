"""Allocation sizes kept as one byte-per-pixel cost per texture format.

The record carries a single cost per format, taken as the middle of the
measured size over the pixel count.  Everything that a texture asks for beyond
a single plain level is left out of the estimate.
"""

from __future__ import annotations

import struct

HEADER = b"GM1"
FORMATS = 8
QUANT = 16


def fit(samples):
    buckets = {}
    for _texture, fmt, width, height, _mips, array, size in samples:
        fmt = int(fmt)
        base = float(width) * float(height) * float(array)
        if base <= 0.0:
            continue
        buckets.setdefault(fmt, []).append(float(size) / base)
    rates = []
    for fmt in range(FORMATS):
        values = sorted(buckets.get(fmt, []))
        if values:
            rates.append(int(round(values[len(values) // 2] * QUANT)))
        else:
            rates.append(0)
    return {"rates": rates}


def score(model, queries):
    rates = model["rates"]
    out = []
    for _texture, fmt, width, height, _mips, array in queries:
        base = int(width) * int(height) * int(array)
        out.append(int(round(rates[int(fmt)] * base / QUANT)))
    return out


def serialize(model):
    body = bytearray()
    body.extend(HEADER)
    for rate in model["rates"]:
        body.extend(struct.pack(">H", rate))
    return bytes(body)


def deserialize(data):
    data = bytes(data)
    if len(data) != len(HEADER) + 2 * FORMATS or not data.startswith(HEADER):
        raise ValueError("bad allocation record")
    rates = []
    pos = len(HEADER)
    for _ in range(FORMATS):
        rates.append(struct.unpack(">H", data[pos:pos + 2])[0])
        pos += 2
    return {"rates": rates}