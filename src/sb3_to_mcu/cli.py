"""Command line interface: ``sb3-to-mcu model.zip -o policy.h``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .codegen import flash_bytes, generate_header, sanitize_name
from .extract import ConversionError, load_policy
from .quantize import quantize_spec
from .reference import forward


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sb3-to-mcu",
        description="Export a Stable-Baselines3 policy (PPO, A2C, SAC, TD3, DDPG) to a single "
        "dependency-free C header for microcontrollers (ESP32, STM32, RP2040, Arduino, ...).",
    )
    p.add_argument("model", help="trained model .zip saved with model.save(...)")
    p.add_argument("-o", "--output", help="output header (default: <name>.h)")
    p.add_argument("-n", "--name", default="policy", help="C identifier prefix (default: policy)")
    p.add_argument("--vecnormalize", metavar="PKL", help="VecNormalize stats saved with env.save(...); bakes "
                   "observation normalization into the header so you can pass raw sensor values")
    p.add_argument("--int8", action="store_true", help="store weights as int8 (about 4x less flash)")
    p.add_argument("--verify", type=int, nargs="?", const=1000, default=None, metavar="N",
                   help="compile the header on this machine and compare against SB3 on N random "
                   "observations (default N: 1000)")
    p.add_argument("--no-sb3-check", action="store_true", help="with --verify, only compare against the "
                   "built-in NumPy reference (skips loading the model in SB3)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    name = sanitize_name(args.name)
    out = Path(args.output or f"{name}.h")

    try:
        spec = load_policy(args.model, args.vecnormalize)
    except (ConversionError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    quant = quantize_spec(spec) if args.int8 else None
    out.write_text(generate_header(spec, name=name, quantized=quant, source=Path(args.model).name))

    arch = " -> ".join([str(spec.obs_dim)] + [str(l.n_out) for l in spec.layers])
    print(f"wrote {out}")
    print(f"  family   : {spec.family}   network: {arch}")
    print(f"  weights  : {'int8' if args.int8 else 'float32'}   params: {spec.n_params}   "
          f"MACs/step: {spec.n_macs}   flash: ~{flash_bytes(spec, bool(args.int8)) / 1024:.1f} KiB")
    if spec.normalizer is not None:
        print("  includes VecNormalize observation normalization (pass raw observations)")
    for note in spec.notes:
        print(f"  note: {note}")

    if args.verify:
        from gymnasium import spaces
        from stable_baselines3.common.save_util import load_from_zip_file

        from .verify import verify

        data, _, _ = load_from_zip_file(args.model, device="cpu", load_data=True, print_system_info=False)
        obs_space = data["observation_space"]
        assert isinstance(obs_space, spaces.Box)
        try:
            res = verify(out, spec, name, args.model, obs_space, lambda o: forward(spec, o, quant),
                         n=args.verify, vecnormalize=args.vecnormalize, check_sb3=not args.no_sb3_check)
        except RuntimeError as e:
            print(f"verification failed: {e}", file=sys.stderr)
            return 3
        print(res.summary())
        if args.int8 and res.max_err_sb3 is not None:
            print("  (int8 differs from SB3 by quantization error; compare with a float32 export)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
