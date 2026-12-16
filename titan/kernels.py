"""Portable numerical kernels and scaled low-precision storage."""

from dataclasses import dataclass

import numpy as np


def softmax(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def rmsnorm(x, weight, eps=1e-5):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * weight


def rope(x, pos, theta=10000.0):
    """Split-half rotary embedding as used by the Llama checkpoint layout."""
    d = x.shape[-1]
    if d % 2:
        raise ValueError("odd head width")
    angles = np.asarray(pos, dtype=np.float32)[..., None, None] * np.power(
        np.float32(theta), -np.arange(0, d, 2, dtype=np.float32) / d
    )
    a, b = np.split(x, 2, axis=-1)
    c, s = np.cos(angles), np.sin(angles)
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


def online_attention(q, pages, causal_start=None):
    """Q [T,H,D], pages of K,V [P,G,D]. Only one score tile is resident."""
    t, h, d = q.shape
    m = np.full((h, t, 1), -np.inf, dtype=q.dtype)
    normalizer = np.zeros_like(m)
    acc = np.zeros((h, t, d), dtype=q.dtype)
    offset = 0
    for k, v in pages:
        if k.shape != v.shape or k.shape[2] != d or h % k.shape[1] or len(k) == 0:
            raise ValueError("invalid KV tile")
        repeats = h // k.shape[1]
        keys = np.repeat(k, repeats, axis=1).transpose(1, 2, 0)
        values = np.repeat(v, repeats, axis=1).transpose(1, 0, 2)
        score = q.transpose(1, 0, 2) @ keys / np.sqrt(np.float32(d))
        if causal_start is not None:
            if causal_start < 0:
                raise ValueError("invalid start")
            mask = np.arange(len(k)) + offset > np.arange(t)[:, None] + causal_start
            score = np.where(mask, -np.inf, score)
        top = np.maximum(m, score.max(-1, keepdims=True))
        alpha = np.exp(m - top)
        p = np.exp(score - top)
        acc = acc * alpha + p @ values
        normalizer = normalizer * alpha + p.sum(-1, keepdims=True)
        m = top
        offset += len(k)
    if not offset:
        raise ValueError("empty KV")
    return (acc / normalizer).transpose(1, 0, 2)


def flash_attention(q, k, v, tile=64, causal=True):
    if tile < 1 or len(q) != len(k) or k.shape != v.shape:
        raise ValueError("expected self attention and a positive tile")
    result = []
    for i in range(0, len(q), tile):
        end = i + tile if causal else len(k)
        pages = ((k[j : j + tile], v[j : j + tile]) for j in range(0, end, tile))
        result.append(online_attention(q[i : i + tile], pages, i if causal else None))
    return np.concatenate(result)


def _levels(bits):
    # Positive finite encodings in ascending bit order. E4M3FN reserves 0x7f.
    if bits not in (4, 8):
        raise ValueError("choose E2M1 or E4M3FN")
    mant, bias, maxcode = (1, 1, 7) if bits == 4 else (3, 7, 126)
    codes = np.arange(maxcode + 1)
    e = codes >> mant
    f = (codes % (1 << mant)) / (1 << mant)
    return ((f + (e != 0)) * np.exp2(np.maximum(e, 1) - bias)).astype("f")


@dataclass
class Packed:
    payload: np.ndarray
    scale: np.ndarray
    shape: tuple
    bits: int

    def unpack(self):
        codes = self.payload
        if self.bits == 4:
            codes = np.stack((codes & 15, codes >> 4), axis=1).ravel()[
                : np.prod(self.shape)
            ]
        sign = 1 << (self.bits - 1)
        values = _levels(self.bits)[codes & (sign - 1)] * np.where(
            codes & sign, -1.0, 1.0
        ).astype("f")
        return values.reshape(self.shape) * self.scale


def pack(x, bits=4):
    """Per-row FP32 scale, round-to-nearest-even, low nibble first."""
    x = np.asarray(x, dtype="f")
    if not np.isfinite(x).all():
        raise ValueError("finite input required")
    table = _levels(bits)
    peak = np.abs(x).max(-1, keepdims=True)
    scale = np.where(
        peak == 0, 1, np.maximum(peak / table[-1], np.finfo("f").smallest_subnormal)
    )
    y = np.abs(x / scale)
    hi = np.searchsorted(table, y).clip(1, len(table) - 1)
    left, right = y - table[hi - 1], table[hi] - y
    code = np.where(
        (left < right) | ((left == right) & (hi % 2 == 1)), hi - 1, hi
    ).astype("u1")
    code |= np.signbit(x).astype("u1") << (bits - 1)
    code = code.ravel()
    if bits == 4:
        code = np.pad(code, (0, len(code) % 2))
        code = code[::2] | (code[1::2] << 4)
    return Packed(code, scale, x.shape, bits)


def moe(x, router, experts, k=2):
    """Top-k routing, gather per expert, weighted scatter-add."""
    if k < 1 or k > len(experts) or router.shape[1] != len(experts):
        raise ValueError("invalid expert count")
    scores = x @ router
    ids = np.argsort(-scores, axis=-1, kind="stable")[:, :k]
    probs = softmax(np.take_along_axis(scores, ids, axis=-1))
    out = np.zeros_like(x)
    for expert, fn in enumerate(experts):
        row, col = np.where(ids == expert)
        if len(row):
            out[row] += fn(x[row]) * probs[row, col, None]
    return out, ids
