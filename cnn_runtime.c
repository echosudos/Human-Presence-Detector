/* Compile the selected generated network once for either firmware build.
 * It normally pulses the green LED around every inference, including the
 * self-test. The application owns that LED and updates it after a decision. */
#include "mxc.h"
#include <cnn.h>
#undef CNN_START
#undef CNN_COMPLETE
#define CNN_START ((void)0)
#define CNN_COMPLETE ((void)0)

#ifdef __ZEPHYR__
/* The RTOS waits on an interrupt with a timeout. MSDK uses the generated timer. */
#undef CNN_INFERENCE_TIMER
#endif
#include <cnn.c>
