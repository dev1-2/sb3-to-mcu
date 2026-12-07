"""Compile the generated header on the host and check it against Python.

Two comparisons are made on random observations drawn from the observation space:

* C header  vs. the NumPy reference (catches code-generation bugs)
* C header  vs. Stable-Baselines3 ``model.predict(deterministic=True)`` (end-to-end check)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .codegen import sanitize_name
from .extract import PolicySpec

HARNESS = r"""
#include <stdio.h>
#include "{header}"
int main(void) {{
    int n;
    if (scanf("%d", &n) != 1) return 1;
    float obs[{P}_OBS_DIM];
    for (int k = 0; k < n; ++k) {{
        for (int i = 0; i < {P}_OBS_DIM; ++i) if (scanf("%f", &obs[i]) != 1) return 2;
#if {P}_DISCRETE
        printf("%d\n", {p}_act(obs));
#else
        float a[{P}_ACT_DIM];
        {p}_act(obs, a);
        for (int i = 0; i < {P}_ACT_DIM; ++i) printf("%.9g%c", a[i], i + 1 == {P}_ACT_DIM ? '\n' : ' ');
#endif
    }}
    return 0;
}}
"""


@dataclass
class VerifyResult:
    n: int
    max_err_reference: float
    max_err_sb3: Optional[float]
    discrete_mismatches_sb3: Optional[int]
    compiler: str

    def summary(self) -> str:
        lines = [f"verified on {self.n} random observations with {self.compiler}"]
        lines.append(f"  C vs NumPy reference : max abs error {self.max_err_reference:.3g}")
        if self.max_err_sb3 is not None:
            lines.append(f"  C vs SB3 predict()   : max abs error {self.max_err_sb3:.3g}")
        if self.discrete_mismatches_sb3 is not None:
            lines.append(f"  C vs SB3 predict()   : {self.discrete_mismatches_sb3} / {self.n} actions differ")
        return "\n".join(lines)


def find_compiler() -> Optional[str]:
    for cc in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if cc and shutil.which(cc):
            return cc
    return None


def sample_observations(spec: PolicySpec, obs_space, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    low = np.asarray(obs_space.low, dtype=np.float64)
    high = np.asarray(obs_space.high, dtype=np.float64)
    if spec.normalizer is not None:
        std = np.sqrt(spec.normalizer.var)
        centre = spec.normalizer.mean
        x = rng.normal(centre, std * 1.5 + 1e-3, size=(n, spec.obs_dim))
    else:
        x = rng.normal(0.0, 1.0, size=(n, spec.obs_dim))
    finite_low, finite_high = np.isfinite(low), np.isfinite(high)
    x = np.where(finite_low & finite_high, rng.uniform(np.where(finite_low, low, 0), np.where(finite_high, high, 1), size=x.shape), x)
    return x.astype(np.float32)


def run_header(header_path: Path, spec: PolicySpec, name: str, obs: np.ndarray, cc: str) -> np.ndarray:
    p = sanitize_name(name)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(header_path, tmp / header_path.name)
        (tmp / "harness.c").write_text(HARNESS.format(header=header_path.name, p=p, P=p.upper()))
        exe = tmp / "harness"
        cmd = [cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(exe), str(tmp / "harness.c"), "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError("Generated header failed to compile:\n" + res.stderr)
        payload = f"{len(obs)}\n" + "\n".join(" ".join(f"{v:.9g}" for v in row) for row in obs) + "\n"
        run = subprocess.run([str(exe)], input=payload, capture_output=True, text=True, check=True)
    rows = [line.split() for line in run.stdout.strip().splitlines()]
    if spec.action_kind == "discrete":
        return np.array([int(r[0]) for r in rows])
    return np.array(rows, dtype=np.float64)


def sb3_predict(model_path: str, obs: np.ndarray, vecnormalize: Optional[str]) -> np.ndarray:
    """Ground truth from Stable-Baselines3 itself."""
    import pickle

    from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
    from stable_baselines3.common.save_util import load_from_zip_file

    data, _, _ = load_from_zip_file(model_path, device="cpu", load_data=True, print_system_info=False)
    cls_name = str(data.get("policy_class", ""))
    order = [SAC, TD3, DDPG, PPO, A2C]
    if "ActorCriticPolicy" in cls_name:
        order = [PPO, A2C]
    elif "SACPolicy" in cls_name:
        order = [SAC]
    elif "TD3Policy" in cls_name:
        order = [TD3, DDPG]
    model = None
    for cls in order:
        try:
            model = cls.load(model_path, device="cpu")
            break
        except Exception:  # noqa: BLE001 - try the next algorithm
            continue
    if model is None:
        raise RuntimeError("Could not load the model with Stable-Baselines3 for verification.")
    x = obs.astype(np.float32)
    if vecnormalize:
        with open(vecnormalize, "rb") as f:
            vn = pickle.load(f)
        x = vn.normalize_obs(x)
    actions, _ = model.predict(x, deterministic=True)
    return np.asarray(actions)


def verify(
    header_path: Path,
    spec: PolicySpec,
    name: str,
    model_path: str,
    obs_space,
    reference_actions_fn,
    n: int = 1000,
    vecnormalize: Optional[str] = None,
    check_sb3: bool = True,
) -> VerifyResult:
    cc = find_compiler()
    if cc is None:
        raise RuntimeError("No C compiler found (set CC or install gcc/clang) - skipping verification.")
    obs = sample_observations(spec, obs_space, n)
    c_out = run_header(Path(header_path), spec, name, obs, cc)
    ref = reference_actions_fn(obs)
    if spec.action_kind == "discrete":
        err_ref = float(np.sum(c_out != ref))
    else:
        err_ref = float(np.max(np.abs(c_out - ref)))
    err_sb3 = mism = None
    if check_sb3:
        truth = sb3_predict(model_path, obs, vecnormalize)
        if spec.action_kind == "discrete":
            mism = int(np.sum(c_out.reshape(-1) != truth.reshape(-1)))
        else:
            err_sb3 = float(np.max(np.abs(c_out - truth.reshape(c_out.shape))))
    return VerifyResult(n=n, max_err_reference=err_ref, max_err_sb3=err_sb3, discrete_mismatches_sb3=mism, compiler=cc)
