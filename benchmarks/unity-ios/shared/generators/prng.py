"""Deterministic cross-language 32-bit PRNG (SplitMix32 + Xoshiro128++).

Identical unsigned 32-bit integer arithmetic is trivial to replicate bit-for-bit in
Python, Swift (`UInt32`), and C# (`uint`).
"""

from __future__ import annotations

MASK32 = 0xFFFFFFFF


def _u32(value: int) -> int:
    return value & MASK32


def _rotl32(x: int, k: int) -> int:
    return ((x << k) | (x >> (32 - k))) & MASK32


def splitmix32(state: int) -> tuple[int, int]:
    """Return (next_state, output) using SplitMix32."""
    state = _u32(state + 0x9E3779B9)
    z = state
    z = _u32((z ^ (z >> 16)) * 0x85EBCA6B)
    z = _u32((z ^ (z >> 13)) * 0xC2B2AE35)
    z = _u32(z ^ (z >> 16))
    return state, z


class Xoshiro128PlusPlus:
    """Deterministic 32-bit PRNG matching Swift/C# implementations bit-for-bit."""

    def __init__(self, seed: int) -> None:
        s = _u32(seed)
        s, s0 = splitmix32(s)
        s, s1 = splitmix32(s)
        s, s2 = splitmix32(s)
        _, s3 = splitmix32(s)
        if (s0 | s1 | s2 | s3) == 0:
            s0 = 0x12345678
        self.s = [s0, s1, s2, s3]

    def next_u32(self) -> int:
        s0, s1, s2, s3 = self.s
        result = _u32(_rotl32(_u32(s0 + s3), 7) + s0)
        t = _u32(s1 << 9)
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = _rotl32(s3, 11)
        self.s = [s0, s1, s2, s3]
        return result

    def next_f32(self) -> float:
        """Return uniform float in [0.0, 1.0) with 24-bit mantissa precision."""
        return (self.next_u32() >> 8) / 16777216.0

    def uniform(self, low: float, high: float) -> float:
        return low + (high - low) * self.next_f32()
