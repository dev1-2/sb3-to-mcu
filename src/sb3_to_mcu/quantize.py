"""Weight-only int8 quantization (symmetric, one scale per output neuron).

Weights shrink 4x in flash while activations stay float32, which keeps the accuracy loss
small for the tiny MLPs typically used for control.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .extract import PolicySpec


@dataclass
class QuantizedLayer:
    weight_q: np.ndarray  # int8, shape (out, in)
    scale: np.ndarray  # float32, shape (out,)


def quantize_spec(spec: PolicySpec) -> list[QuantizedLayer]:
    out = []
    for layer in spec.layers:
        w = layer.weight
        max_abs = np.max(np.abs(w), axis=1)
        scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
        out.append(QuantizedLayer(weight_q=q, scale=scale))
    return out
