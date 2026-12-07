"""sb3-to-mcu: export Stable-Baselines3 policies to dependency-free C for microcontrollers."""

__version__ = "0.1.0"

from .extract import ConversionError, PolicySpec, load_policy  # noqa: E402
from .codegen import generate_header  # noqa: E402

__all__ = ["ConversionError", "PolicySpec", "load_policy", "generate_header", "convert", "__version__"]


def convert(model_path, out_path, name="policy", vecnormalize=None, int8=False):
    """Convert ``model_path`` (SB3 .zip) to a C header at ``out_path``. Returns the PolicySpec."""
    from pathlib import Path

    from .quantize import quantize_spec

    spec = load_policy(model_path, vecnormalize)
    q = quantize_spec(spec) if int8 else None
    Path(out_path).write_text(generate_header(spec, name=name, quantized=q, source=Path(model_path).name))
    return spec
