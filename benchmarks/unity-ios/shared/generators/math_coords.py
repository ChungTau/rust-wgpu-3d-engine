"""Canonical coordinate-system, matrix, and camera trajectory math.

Canonical engine coordinates (matching `crates/engine-core/src/coords.rs` and `camera.rs`):
  - World space: Right-handed, +Y up, +X right, camera forward -Z
  - Matrices: 4x4 column-major stored as 16 floats [c0r0..c0r3, c1r0..c1r3, ...]
  - Clip space: Depth in [0, 1], NDC y up
  - Winding: Counter-clockwise (CCW) front faces
  - Texture UV: Top-left origin (u right, v down)

Unity coordinates:
  - World space: Left-handed, +Y up, +X right, +Z forward
  - Winding: Clockwise (CW) front faces
  - Texture UV: Bottom-left origin (v_unity = 1.0 - v_engine)
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Vec3 = tuple[float, float, float]
Vec4 = tuple[float, float, float, float]
Mat4 = list[float]  # 16 floats, column-major


def vec3_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec3_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vec3_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def vec3_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec3_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vec3_len(a: Vec3) -> float:
    return math.sqrt(vec3_dot(a, a))


def vec3_norm(a: Vec3) -> Vec3:
    length = vec3_len(a)
    if length < 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / length, a[1] / length, a[2] / length)


def mat4_identity() -> Mat4:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def mat4_translation(x: float, y: float, z: float) -> Mat4:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        x, y, z, 1.0,
    ]


def mat4_scale(sx: float, sy: float, sz: float) -> Mat4:
    return [
        sx, 0.0, 0.0, 0.0,
        0.0, sy, 0.0, 0.0,
        0.0, 0.0, sz, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def mat4_rotation_y(angle_rad: float) -> Mat4:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return [
        c, 0.0, -s, 0.0,
        0.0, 1.0, 0.0, 0.0,
        s, 0.0, c, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def mat4_rotation_x(angle_rad: float) -> Mat4:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, c, s, 0.0,
        0.0, -s, c, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def mat4_mul(a: Sequence[float], b: Sequence[float]) -> Mat4:
    """Multiply two column-major 4x4 matrices (A * B)."""
    out = [0.0] * 16
    for col in range(4):
        for row in range(4):
            out[col * 4 + row] = sum(a[k * 4 + row] * b[col * 4 + k] for k in range(4))
    return out


def mat4_mul_vec4(m: Sequence[float], v: Vec4) -> Vec4:
    return (
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
        m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
    )


def perspective_rh_zo(fov_y_rad: float, aspect: float, near: float, far: float) -> Mat4:
    """Right-handed perspective projection with depth in [0, 1], matching glam::camera::rh::proj::directx."""
    f = 1.0 / math.tan(fov_y_rad * 0.5)
    nf = 1.0 / (near - far)
    return [
        f / aspect, 0.0, 0.0, 0.0,
        0.0, f, 0.0, 0.0,
        0.0, 0.0, far * nf, -1.0,
        0.0, 0.0, near * far * nf, 0.0,
    ]


def look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Mat4:
    """Right-handed view matrix (world -> view), camera looks down -Z."""
    f = vec3_norm(vec3_sub(target, eye))
    s = vec3_norm(vec3_cross(f, up))
    u = vec3_cross(s, f)
    return [
        s[0], u[0], -f[0], 0.0,
        s[1], u[1], -f[1], 0.0,
        s[2], u[2], -f[2], 0.0,
        -vec3_dot(s, eye), -vec3_dot(u, eye), vec3_dot(f, eye), 1.0,
    ]


def rh_to_lh_point(p: Vec3) -> Vec3:
    """Convert right-handed (+Y up, -Z forward) point to Unity left-handed (+Y up, +Z forward)."""
    return (p[0], p[1], -p[2])


def rh_to_lh_normal(n: Vec3) -> Vec3:
    return (n[0], n[1], -n[2])


def rh_to_lh_uv(uv: tuple[float, float]) -> tuple[float, float]:
    """Convert top-left UV origin to Unity bottom-left UV origin."""
    return (uv[0], 1.0 - uv[1])


def rh_to_lh_matrix(m_rh: Sequence[float]) -> Mat4:
    """Convert RH column-major matrix to Unity LH column-major matrix via S * M * S (S = diag(1,1,-1,1))."""
    s = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, -1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    return mat4_mul(s, mat4_mul(m_rh, s))


def flip_triangle_winding(indices: Sequence[int]) -> list[int]:
    """Flip CCW <-> CW triangle index winding."""
    if len(indices) % 3 != 0:
        raise ValueError(f"Index count {len(indices)} is not divisible by 3")
    out = list(indices)
    for i in range(0, len(out), 3):
        out[i + 1], out[i + 2] = out[i + 2], out[i + 1]
    return out


def rh_to_lh_camera(eye: Vec3, target: Vec3, up: Vec3) -> tuple[Vec3, Vec3, Vec3]:
    return (rh_to_lh_point(eye), rh_to_lh_point(target), rh_to_lh_normal(up))


def srgb_to_linear_channel(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb_channel(c: float) -> float:
    c = max(0.0, min(1.0, c))
    if c <= 0.0031308:
        return c * 12.92
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def evaluate_camera_path(
    keyframes: Sequence[dict],
    time_s: float,
    loop_duration_s: float,
) -> tuple[Vec3, Vec3, Vec3]:
    """Deterministically evaluate eye, target, up along a piecewise smoothstep keyframe path."""
    if not keyframes:
        raise ValueError("keyframes must be non-empty")
    if len(keyframes) == 1 or loop_duration_s <= 0.0:
        kf = keyframes[0]
        return tuple(kf["eye"]), tuple(kf["target"]), tuple(kf["up"])  # type: ignore[return-value]

    t = math.fmod(max(0.0, time_s), loop_duration_s)
    # Keyframes are sorted by t ascending.
    if t <= keyframes[0]["t"]:
        kf = keyframes[0]
        return tuple(kf["eye"]), tuple(kf["target"]), tuple(kf["up"])  # type: ignore[return-value]

    for idx in range(len(keyframes) - 1):
        a = keyframes[idx]
        b = keyframes[idx + 1]
        if a["t"] <= t <= b["t"]:
            span = b["t"] - a["t"]
            alpha = smoothstep((t - a["t"]) / span) if span > 1e-9 else 0.0
            eye = (
                a["eye"][0] + (b["eye"][0] - a["eye"][0]) * alpha,
                a["eye"][1] + (b["eye"][1] - a["eye"][1]) * alpha,
                a["eye"][2] + (b["eye"][2] - a["eye"][2]) * alpha,
            )
            target = (
                a["target"][0] + (b["target"][0] - a["target"][0]) * alpha,
                a["target"][1] + (b["target"][1] - a["target"][1]) * alpha,
                a["target"][2] + (b["target"][2] - a["target"][2]) * alpha,
            )
            up_raw = (
                a["up"][0] + (b["up"][0] - a["up"][0]) * alpha,
                a["up"][1] + (b["up"][1] - a["up"][1]) * alpha,
                a["up"][2] + (b["up"][2] - a["up"][2]) * alpha,
            )
            return eye, target, vec3_norm(up_raw)

    last = keyframes[-1]
    return tuple(last["eye"]), tuple(last["target"]), tuple(last["up"])  # type: ignore[return-value]
