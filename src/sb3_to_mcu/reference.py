"""NumPy reference implementation of the exported policy.

It mirrors the generated C code operation by operation (float32 everywhere), so it can be
used to check the C output and to compare against Stable-Baselines3's own ``predict``.
"""

from __future__ import annotations

import numpy as np

from .extract import PolicySpec
from .quantize import QuantizedLayer


def activate(x: np.ndarray, name: str) -> np.ndarray:
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "tanh":
        return np.tanh(x)
    if name == "elu":
        return np.where(x > 0, x, np.expm1(x))
    if name == "leaky_relu":
        return np.where(x > 0, x, 0.01 * x)
    if name == "sigmoid":
        with np.errstate(over="ignore"):
            return 1.0 / (1.0 + np.exp(-x))
    if name == "silu":
        with np.errstate(over="ignore"):
            return x / (1.0 + np.exp(-x))
    return x


def forward(spec: PolicySpec, obs: np.ndarray, quantized: list[QuantizedLayer] | None = None) -> np.ndarray:
    """Return the final action(s) for a batch of observations, shape (N, obs_dim)."""
    x = np.asarray(obs, dtype=np.float32).reshape(-1, spec.obs_dim)
    if spec.normalizer is not None:
        n = spec.normalizer
        x = np.clip((x - n.mean) * n.scale, -n.clip, n.clip).astype(np.float32)
    for i, layer in enumerate(spec.layers):
        if quantized is not None:
            q = quantized[i]
            w = q.weight_q.astype(np.float32) * q.scale[:, None]
        else:
            w = layer.weight
        x = activate(x @ w.T + layer.bias, layer.activation).astype(np.float32)
    if spec.action_kind == "discrete":
        return np.argmax(x, axis=1)
    if spec.squash:
        a = np.tanh(x)
        return (spec.action_low + 0.5 * (a + 1.0) * (spec.action_high - spec.action_low)).astype(np.float32)
    if spec.clip:
        return np.clip(x, spec.action_low, spec.action_high).astype(np.float32)
    return x
