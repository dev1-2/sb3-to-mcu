"""Read a Stable-Baselines3 model zip and turn its actor into a plain, framework-free description.

We deliberately do *not* instantiate the SB3 algorithm. Instead we read the saved
``data`` + ``policy`` state dict directly. That keeps loading fast, works without
the training environment, and makes the mapping from tensors to C arrays explicit.
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

SUPPORTED_ACTIVATIONS = ("relu", "tanh", "elu", "leaky_relu", "sigmoid", "silu", "identity")

# Default activation of each SB3 policy family (used when policy_kwargs does not override it).
DEFAULT_ACTIVATION = {"actor_critic": "tanh", "sac": "relu", "td3": "relu"}


class ConversionError(ValueError):
    """Raised when a model uses a feature that cannot be exported faithfully."""


@dataclass
class Layer:
    weight: np.ndarray  # shape (out, in), float32
    bias: np.ndarray  # shape (out,), float32
    activation: str  # applied *after* this layer

    @property
    def n_in(self) -> int:
        return int(self.weight.shape[1])

    @property
    def n_out(self) -> int:
        return int(self.weight.shape[0])


@dataclass
class Normalizer:
    """Observation normalization from a VecNormalize stats file."""

    mean: np.ndarray
    var: np.ndarray
    epsilon: float
    clip: float

    @property
    def scale(self) -> np.ndarray:
        return (1.0 / np.sqrt(self.var + self.epsilon)).astype(np.float32)


@dataclass
class PolicySpec:
    family: str  # "actor_critic" | "sac" | "td3"
    obs_dim: int
    layers: List[Layer]
    action_kind: str  # "box" | "discrete"
    act_dim: int  # number of action values (box) or number of discrete choices
    # Box post-processing. Exactly one of these applies:
    squash: bool = False  # tanh -> rescale to [low, high]
    clip: bool = False  # clip to [low, high]
    action_low: Optional[np.ndarray] = None
    action_high: Optional[np.ndarray] = None
    normalizer: Optional[Normalizer] = None
    notes: List[str] = field(default_factory=list)

    @property
    def max_width(self) -> int:
        return max([self.obs_dim] + [l.n_out for l in self.layers])

    @property
    def n_params(self) -> int:
        return sum(l.weight.size + l.bias.size for l in self.layers)

    @property
    def n_macs(self) -> int:
        return sum(l.weight.size for l in self.layers)


def _activation_name(fn) -> str:
    """Map a torch activation class (or instance) from policy_kwargs to our names."""
    if fn is None:
        return ""
    name = getattr(fn, "__name__", type(fn).__name__).lower()
    table = {
        "relu": "relu",
        "tanh": "tanh",
        "elu": "elu",
        "leakyrelu": "leaky_relu",
        "sigmoid": "sigmoid",
        "silu": "silu",
        "identity": "identity",
    }
    if name not in table:
        raise ConversionError(
            f"Activation '{name}' is not supported yet. Supported: {', '.join(SUPPORTED_ACTIVATIONS)}"
        )
    return table[name]


def _sequential_layers(state: dict, prefix: str) -> List[tuple]:
    """Collect Linear layers stored as ``{prefix}{index}.weight`` in index order."""
    pattern = re.compile(re.escape(prefix) + r"(\d+)\.weight$")
    idx = sorted(int(m.group(1)) for k in state for m in [pattern.match(k)] if m)
    out = []
    for i in idx:
        w = state[f"{prefix}{i}.weight"]
        b = state[f"{prefix}{i}.bias"]
        out.append((w.detach().cpu().numpy().astype(np.float32), b.detach().cpu().numpy().astype(np.float32)))
    return out


def _single(state: dict, name: str) -> tuple:
    return (
        state[f"{name}.weight"].detach().cpu().numpy().astype(np.float32),
        state[f"{name}.bias"].detach().cpu().numpy().astype(np.float32),
    )


def load_normalizer(path: str | Path) -> Normalizer:
    """Load observation statistics from a VecNormalize ``.pkl`` saved with ``env.save(...)``."""
    with open(path, "rb") as f:
        vn = pickle.load(f)
    if not getattr(vn, "norm_obs", True):
        raise ConversionError("This VecNormalize file has norm_obs=False, so there is nothing to export.")
    rms = vn.obs_rms
    if isinstance(rms, dict):
        raise ConversionError("Dict observation spaces are not supported.")
    return Normalizer(
        mean=np.asarray(rms.mean, dtype=np.float32).reshape(-1),
        var=np.asarray(rms.var, dtype=np.float32).reshape(-1),
        epsilon=float(vn.epsilon),
        clip=float(vn.clip_obs),
    )


def load_policy(model_path: str | Path, vecnormalize: str | Path | None = None) -> PolicySpec:
    """Extract the deterministic actor of an SB3 model (PPO, A2C, SAC, TD3, DDPG)."""
    from gymnasium import spaces
    from stable_baselines3.common.save_util import load_from_zip_file

    data, params, _ = load_from_zip_file(str(model_path), device="cpu", print_system_info=False)
    if params is None or "policy" not in params:
        raise ConversionError("No policy weights found in this file. Is it a Stable-Baselines3 model zip?")
    state = params["policy"]
    kwargs = dict(data.get("policy_kwargs") or {})
    obs_space = data["observation_space"]
    act_space = data["action_space"]

    if not isinstance(obs_space, spaces.Box) or len(obs_space.shape) != 1:
        raise ConversionError(
            f"Only flat Box observation spaces are supported (got {obs_space}). "
            "Image (CNN) and Dict observations are not exported."
        )
    obs_dim = int(obs_space.shape[0])

    if any(k.startswith("features_extractor.") and "weight" in k for k in state):
        raise ConversionError("Custom/learned feature extractors are not supported, only MlpPolicy.")
    if kwargs.get("features_extractor_class") not in (None,) and "Flatten" not in str(
        kwargs.get("features_extractor_class")
    ):
        raise ConversionError("Only the default FlattenExtractor is supported.")

    # --- identify the policy family from the stored tensors -------------------------------
    if "actor.latent_pi.0.weight" in state or "actor.mu.weight" in state:
        family = "sac"
        hidden = _sequential_layers(state, "actor.latent_pi.")
        head = _single(state, "actor.mu")
        output_activation = "identity"  # tanh squash happens in post-processing
    elif "actor.mu.0.weight" in state:
        family = "td3"
        seq = _sequential_layers(state, "actor.mu.")
        hidden, head = seq[:-1], seq[-1]
        output_activation = "identity"  # final Tanh handled by squash step
    elif "action_net.weight" in state:
        family = "actor_critic"
        if any(k.startswith("mlp_extractor.shared_net.") for k in state):
            hidden = _sequential_layers(state, "mlp_extractor.shared_net.")
            hidden += _sequential_layers(state, "mlp_extractor.policy_net.")
        else:
            hidden = _sequential_layers(state, "mlp_extractor.policy_net.")
        head = _single(state, "action_net")
        output_activation = "identity"
    else:
        raise ConversionError("Unrecognised policy layout. Supported: PPO, A2C, SAC, TD3, DDPG (MlpPolicy).")

    act_name = _activation_name(kwargs.get("activation_fn")) or DEFAULT_ACTIVATION[family]

    layers = [Layer(w, b, act_name) for (w, b) in hidden]
    layers.append(Layer(head[0], head[1], output_activation))

    # sanity: shapes chain together
    n = obs_dim
    for i, l in enumerate(layers):
        if l.n_in != n:
            raise ConversionError(f"Layer {i} expects {l.n_in} inputs but receives {n}.")
        n = l.n_out

    notes: List[str] = []
    spec_kwargs = {}
    if isinstance(act_space, spaces.Box):
        if len(act_space.shape) != 1:
            raise ConversionError("Only 1-D Box action spaces are supported.")
        low = np.asarray(act_space.low, dtype=np.float32)
        high = np.asarray(act_space.high, dtype=np.float32)
        squash = family in ("sac", "td3") or bool(kwargs.get("squash_output", False))
        if family == "actor_critic" and kwargs.get("use_sde") and not kwargs.get("squash_output"):
            notes.append("gSDE policy: exported deterministic mean action (same as predict(deterministic=True)).")
        spec_kwargs = dict(
            action_kind="box",
            act_dim=int(act_space.shape[0]),
            squash=squash,
            clip=not squash,
            action_low=low,
            action_high=high,
        )
        if squash and (not np.all(np.isfinite(low)) or not np.all(np.isfinite(high))):
            raise ConversionError("Squashed policies need finite action bounds.")
    elif isinstance(act_space, spaces.Discrete):
        if family != "actor_critic":
            raise ConversionError("Discrete actions are only valid for PPO/A2C.")
        spec_kwargs = dict(action_kind="discrete", act_dim=int(act_space.n))
        if int(getattr(act_space, "start", 0)) != 0:
            notes.append(f"Discrete space starts at {act_space.start}; add it to the returned index.")
    else:
        raise ConversionError(f"Action space {act_space} is not supported (Box and Discrete are).")

    if layers[-1].n_out != spec_kwargs["act_dim"]:
        raise ConversionError("Output layer size does not match the action space.")

    normalizer = load_normalizer(vecnormalize) if vecnormalize else None
    if normalizer is not None and normalizer.mean.shape[0] != obs_dim:
        raise ConversionError("VecNormalize statistics do not match the observation size.")

    return PolicySpec(family=family, obs_dim=obs_dim, layers=layers, normalizer=normalizer, notes=notes, **spec_kwargs)
