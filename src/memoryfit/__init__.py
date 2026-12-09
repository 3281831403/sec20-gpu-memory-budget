"""Allocation sizes as a per-format byte rate with a per-format mip factor.

A texture allocation grows with the pixel count and the array layers, and a
whole mip chain scales it by a factor that is linear in the level count.
The record therefore keeps, for each texture format, a linear rate
``alpha + beta * mips`` (bytes per pixel for a full chain), so the estimate is

    width * height * array * (alpha[fmt] + beta[fmt] * mips)

which keeps deep mip chains and wide arrays inside the same few bytes
instead of growing the record with the scene.
"""

from __future__ import annotations

import struct

HEADER = b"GM2"
FORMATS = 8
SCALE = 1024
_DENOM = SCALE


def _quantize(value):
    return max(0, min(0xFFFF, int(round(float(value) * SCALE))))


def _fit_line(points):
    """Least-squares alpha + beta * mips through (mips, rate) points."""
    n = float(len(points))
    sx = sum(m for m, _r in points)
    sy = sum(r for _m, r in points)
    sxx = sum(m * m for m, _r in points)
    sxy = sum(m * r for m, r in points)
    denom = n * sxx - sx * sx
    if denom <= 0.0:
        return None
    beta = (n * sxy - sx * sy) / denom
    alpha = (sy - beta * sx) / n
    return alpha, beta


def fit(samples):
    per_fmt = {fmt: [] for fmt in range(FORMATS)}
    for row in samples:
        _texture, fmt, width, height, mips, array, size = row
        fmt = int(fmt)
        if fmt < 0 or fmt >= FORMATS:
            continue
        base = float(width) * float(height) * float(array)
        if base <= 0.0:
            continue
        per_fmt[fmt].append((float(mips), float(size) / base))

    lines = {}
    for fmt in range(FORMATS):
        points = per_fmt[fmt]
        if len(points) >= 2 and len({m for m, _r in points}) >= 2:
            line = _fit_line(points)
            if line is not None:
                lines[fmt] = line

    # Typical mip slope relative to the intercept, for formats whose samples
    # only cover a single mip level (or none at all).
    slopes = sorted(b / a for a, b in lines.values() if a > 0.0)
    rel_slope = slopes[len(slopes) // 2] if slopes else 0.0
    alphas = sorted(a for a, _b in lines.values() if a > 0.0)
    fallback_alpha = alphas[len(alphas) // 2] if alphas else 4.0

    alpha_q = []
    beta_q = []
    for fmt in range(FORMATS):
        if fmt in lines:
            alpha, beta = lines[fmt]
        elif per_fmt[fmt]:
            # Only one mip level observed: keep the observed rate and borrow
            # the shared mip shape to reach other level counts.
            rates = sorted(r for _m, r in per_fmt[fmt])
            med = rates[len(rates) // 2]
            level = per_fmt[fmt][0][0]
            alpha = med / (1.0 + rel_slope * level) if rel_slope > 0.0 else med
            beta = alpha * rel_slope
        else:
            alpha = fallback_alpha
            beta = fallback_alpha * rel_slope
        alpha_q.append(_quantize(alpha))
        beta_q.append(_quantize(beta))
    return {"alpha": alpha_q, "beta": beta_q}


def score(model, queries):
    alpha = model["alpha"]
    beta = model["beta"]
    out = []
    for _texture, fmt, width, height, mips, array in queries:
        base = int(width) * int(height) * int(array)
        fmt = int(fmt)
        rate = int(alpha[fmt]) + int(beta[fmt]) * int(mips)
        if rate <= 0:
            rate = 1
        num = base * rate
        out.append(max(1, (num + _DENOM // 2) // _DENOM))
    return out


def serialize(model):
    body = bytearray()
    body.extend(HEADER)
    for fmt in range(FORMATS):
        body.extend(struct.pack(">HH", int(model["alpha"][fmt]), int(model["beta"][fmt])))
    return bytes(body)


def deserialize(data):
    data = bytes(data)
    if len(data) != len(HEADER) + 4 * FORMATS or not data.startswith(HEADER):
        raise ValueError("bad allocation record")
    alpha = []
    beta = []
    pos = len(HEADER)
    for _ in range(FORMATS):
        a, b = struct.unpack(">HH", data[pos:pos + 4])
        alpha.append(a)
        beta.append(b)
        pos += 4
    return {"alpha": alpha, "beta": beta}
