/* Build:  sb3-to-mcu model.zip -o policy.h && cc -O2 -std=c99 main.c -lm -o demo && ./demo */
#include <stdio.h>
#include "policy.h"

int main(void) {
    float obs[POLICY_OBS_DIM] = {0};   /* fill with your raw sensor values */
#if POLICY_DISCRETE
    printf("action: %d\n", policy_act(obs));
#else
    float action[POLICY_ACT_DIM];
    policy_act(obs, action);
    for (int i = 0; i < POLICY_ACT_DIM; ++i) printf("action[%d] = %f\n", i, action[i]);
#endif
    return 0;
}
