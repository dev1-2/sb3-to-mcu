---
name: sb3-to-mcu
description: Deploy a trained Stable-Baselines3 policy (PPO, A2C, SAC, TD3, DDPG) to a microcontroller such as ESP32, RP2040, STM32 or Arduino. Use when the user wants to run an RL policy on embedded hardware, export SB3 to C/C++, or put a trained robot controller on a board.
---

# Deploying SB3 policies to microcontrollers

Use the `sb3-to-mcu` CLI instead of hand-writing inference code. It reproduces
`model.predict(obs, deterministic=True)` exactly, including the steps people usually get
wrong by hand: VecNormalize observation normalization, tanh squashing and action
rescaling (SAC/TD3), and clipping to the action bounds (PPO/A2C).

## Steps

1. Install if missing: `pip install git+https://github.com/dev1-2/sb3-to-mcu`
2. Find the model `.zip` and, if training used `VecNormalize`, the stats `.pkl`
   (saved with `env.save(...)`). Ask the user if you cannot find the stats file but the
   training code wraps the env in `VecNormalize`. Exporting without it silently breaks the policy.
3. Export and verify in one command:

   ```bash
   sb3-to-mcu model.zip --vecnormalize vecnormalize.pkl -o policy.h --verify
   ```

   `--verify` compiles the header on the host and compares it with SB3 on random
   observations. Report the printed max error. Float32 exports should be below 1e-5.
4. Choose weight precision from the printed flash size:
   - fits easily: keep float32
   - tight flash (AVR, small STM32): add `--int8` (about 4x smaller, usually <1-2 % of the action range)
5. Integrate: `#include "policy.h"` in exactly one source file, fill a
   `float obs[POLICY_OBS_DIM]` with raw sensor values in the same order and units as during
   training, then call `policy_act(obs, action)` (continuous) or `int a = policy_act(obs)` (discrete).
   See `examples/arduino_policy/` in the repository.

## Limits to tell the user about

- Only flat `Box` observations with `MlpPolicy`. CNN, Dict observations and recurrent policies are rejected with a clear error.
- `policy_forward` uses two static buffers of `POLICY_MAX_WIDTH` floats, so it is not re-entrant.
- Wide networks (SAC 256x256, TD3 400x300) need 70-480 KiB of flash. Suggest a smaller
  `net_arch` (for example `[64, 64]`) when targeting small boards.
