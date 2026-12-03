/* Use the generated network as-is. Zephyr times out inference in the caller. */
#include "mxc.h"
#include "cnn.h"
#undef CNN_INFERENCE_TIMER
#undef CNN_START
#undef CNN_COMPLETE
#define CNN_START MXC_GPIO_OutClr(MXC_GPIO2, MXC_GPIO_PIN_1)
#define CNN_COMPLETE MXC_GPIO_OutSet(MXC_GPIO2, MXC_GPIO_PIN_1)
#include "../cnn.c"
