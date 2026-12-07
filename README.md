<div align="center">

# sb3-to-mcu

**Run your Stable-Baselines3 policy on a $4 microcontroller. One command, one header file, zero dependencies.**

[![CI](https://github.com/dev1-2/sb3-to-mcu/actions/workflows/ci.yml/badge.svg)](https://github.com/dev1-2/sb3-to-mcu/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/sb3-to-mcu)](https://pypi.org/project/sb3-to-mcu/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![C99](https://img.shields.io/badge/output-C99%20%2F%20C%2B%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)

<img src="https://raw.githubusercontent.com/dev1-2/sb3-to-mcu/main/docs/demo.gif" alt="sb3-to-mcu demo: export, verify and int8 quantization" width="820" />

</div>

```bash
pip install sb3-to-mcu
sb3-to-mcu model.zip --vecnormalize vecnormalize.pkl -o policy.h --verify
```

```text
wrote policy.h
  family   : actor_critic   network: 3 -> 64 -> 64 -> 1
  weights  : float32   params: 4481   MACs/step: 4352   flash: ~17.5 KiB
  includes VecNormalize observation normalization (pass raw observations)
verified on 1000 random observations with cc
  C vs NumPy reference : max abs error 3.58e-07
  C vs SB3 predict()   : max abs error 2.98e-07
```

```c
#include "policy.h"

float obs[POLICY_OBS_DIM];      // raw sensor values, same order as in training
float action[POLICY_ACT_DIM];
policy_act(obs, action);        // == model.predict(obs, deterministic=True)
```

---

## Why

You trained a robot controller in simulation. Now it has to run on the robot.

Stable-Baselines3 does not ship an exporter for other frameworks. Its docs point you to
ONNX or TorchScript, which pull a full runtime onto the device, and they warn that the
exported graph **does not include the action post-processing** (clipping or unscaling).
`VecNormalize` statistics live in a separate pickle and are easy to forget. Each of these
mistakes gives you a policy that compiles, runs and quietly does the wrong thing.

`sb3-to-mcu` handles all of it and then **proves it**: `--verify` compiles the generated C on
your machine and compares it with `model.predict(...)` from SB3 itself.

| Detail that breaks hand-written ports | sb3-to-mcu |
| --- | --- |
| `VecNormalize` mean, variance, epsilon and `clip_obs` | baked into the header (`--vecnormalize`) |
| SAC / TD3 / DDPG: `tanh` squash + rescale to `[low, high]` | ✅ |
| PPO / A2C continuous: clip to the action bounds | ✅ |
| PPO with gSDE and `squash_output=True` | ✅ |
| Discrete actions: argmax over logits | ✅ |
| Custom `net_arch` and `activation_fn` (ReLU, Tanh, ELU, LeakyReLU, Sigmoid, SiLU) | ✅ |
| Weights in flash, not RAM | `const` / `PROGMEM` on AVR |
| Output identical to SB3 | checked with `--verify` |

## What you get

A single C99 header that also compiles as C++ (Arduino, ESP-IDF, PlatformIO, STM32Cube, Pico SDK):

- no `malloc`, no libraries besides `<math.h>`
- weights as `static const` arrays, which end up in flash
- `policy_act()` for the final action, `policy_forward()` for raw network outputs
- `POLICY_OBS_DIM`, `POLICY_ACT_DIM`, `POLICY_DISCRETE` macros
- optional **int8 weight quantization** (`--int8`): about 4x less flash, activations stay float32

## Flash size and int8 accuracy

Measured with `1/sqrt(fan_in)`-scaled weights on 2000 observations. Int8 error is given as a
percentage of the action range.

| Policy | Network | MACs / step | float32 | int8 | int8 mean error | int8 max error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Hexapod gait (PPO) | 29 → 64 → 64 → 18 | 7,104 | 28.5 KiB | 8.2 KiB | 0.12 % | 1.17 % |
| Pendulum (PPO default) | 3 → 64 → 64 → 1 | 4,352 | 17.5 KiB | 5.3 KiB | 0.13 % | 0.25 % |
| Pendulum (SAC default) | 3 → 256 → 256 → 1 | 66,560 | 262.0 KiB | 69.0 KiB | 0.17 % | 1.14 % |
| Pendulum (TD3 default) | 3 → 400 → 300 → 1 | 121,500 | 477.4 KiB | 124.1 KiB | 0.21 % | 0.73 % |

> Tip: the SB3 defaults for SAC and TD3 are large. For small boards, train with
> `policy_kwargs=dict(net_arch=[64, 64])`.

On-device timings are not published yet. If you run the Arduino example on your board,
please open an issue with the numbers and they will be added here.

## Usage

```text
sb3-to-mcu MODEL.zip [-o policy.h] [-n NAME] [--vecnormalize STATS.pkl] [--int8] [--verify [N]]
```

| Option | Meaning |
| --- | --- |
| `-o, --output` | output file (default `<name>.h`) |
| `-n, --name` | prefix for all C identifiers, so several policies can live in one firmware |
| `--vecnormalize` | stats saved with `env.save("vecnormalize.pkl")` |
| `--int8` | int8 weights with one scale per neuron |
| `--verify [N]` | compile with `cc`/`gcc`/`clang` and compare against SB3 on N random observations |
| `--no-sb3-check` | with `--verify`, compare only against the built-in NumPy reference |

Python API:

```python
from sb3_to_mcu import convert

spec = convert("model.zip", "policy.h", vecnormalize="vecnormalize.pkl", int8=False)
print(spec.n_params, spec.n_macs)
```

Full walkthrough (train → export → verify): [`examples/train_and_export.py`](examples/train_and_export.py).
Microcontroller sketch: [`examples/arduino_policy`](examples/arduino_policy/arduino_policy.ino).

## Claude Code / agent skill

[`skills/sb3-to-mcu/SKILL.md`](skills/sb3-to-mcu/SKILL.md) teaches coding agents (Claude Code and
other tools that read the Agent Skills format) to deploy policies with this tool instead of
hand-writing inference code. Copy the folder into `~/.claude/skills/`.

## Supported

| | Supported | Not (yet) |
| --- | --- | --- |
| Algorithms | PPO, A2C, SAC, TD3, DDPG | RecurrentPPO, sb3-contrib algorithms |
| Policy | `MlpPolicy` (any `net_arch`) | `CnnPolicy`, `MultiInputPolicy` |
| Observations | 1-D `Box` | images, `Dict`, `Discrete` |
| Actions | 1-D `Box`, `Discrete` | `MultiDiscrete`, `MultiBinary` |

Unsupported models fail with a clear error message instead of producing a broken header.

## How it works

1. Reads the SB3 `.zip` directly (`data` + policy `state_dict`) without instantiating the
   algorithm, so you do not need the training environment.
2. Identifies the actor (`mlp_extractor.policy_net` + `action_net`, `actor.latent_pi` + `actor.mu`,
   or `actor.mu`) and the activation from `policy_kwargs`.
3. Emits C that mirrors a NumPy reference implementation operation by operation.
4. `--verify` compiles the header with `-Wall -Wextra -Werror` and checks it against both the
   reference and `model.predict(deterministic=True)`.

The test suite covers 9 policy configurations × float32/int8, VecNormalize, C++ compilation
and rejection of unsupported models.

## Origin

Built while getting a [six-legged robot](https://github.com/dev1-2/Hexapod) to run its
PPO-trained gait directly on an ESP32-S3.

## License

MIT
