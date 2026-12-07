// Run a Stable-Baselines3 policy on a microcontroller (ESP32, RP2040, STM32, Teensy, AVR, ...).
//
// 1. On your PC:  sb3-to-mcu model.zip -o policy.h --verify
// 2. Copy policy.h next to this sketch and upload.
//
// The header is plain C99 with weights in flash (PROGMEM on AVR). No allocations, no libraries.

#include "policy.h"

static float obs[POLICY_OBS_DIM];
#if !POLICY_DISCRETE
static float action[POLICY_ACT_DIM];
#endif

void readSensors(float *o) {
  // Replace with your IMU / encoders / analog reads, in the SAME order and units as in training.
  for (int i = 0; i < POLICY_OBS_DIM; ++i) o[i] = 0.0f;
}

void setup() {
  Serial.begin(115200);
}

void loop() {
  readSensors(obs);
  unsigned long t0 = micros();
#if POLICY_DISCRETE
  int a = policy_act(obs);
  unsigned long dt = micros() - t0;
  Serial.print("inference us: ");
  Serial.print(dt);
  Serial.print("  action: ");
  Serial.println(a);
#else
  policy_act(obs, action);
  unsigned long dt = micros() - t0;
  Serial.print("inference us: ");
  Serial.print(dt);
  Serial.print("  action[0]: ");
  Serial.println(action[0], 4);
  // e.g. servo.writeMicroseconds(1500 + 500 * action[0]);
#endif
  delay(20);  // 50 Hz control loop
}
