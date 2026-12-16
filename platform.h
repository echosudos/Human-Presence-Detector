#pragma once

#include <stdbool.h>
#include <stdint.h>

#define CAPTURE_PERIOD_MS        200u
#define INPUT_TO_LED_DEADLINE_MS 200u

// Board-specific setup, green occupancy indicator, and completion waits.
void platform_set_presence(bool present);
void platform_init(void);
void platform_sleep_ms(uint32_t ms);
bool platform_wait_cnn(void);
bool platform_wait_frame(int channel);

#ifdef __ZEPHYR__
// Zephyr RTOS pipeline entry point and application hooks implemented in main.c.
void platform_run_rtos(int camera_channel);
int detector_run_inference(const uint8_t *rgb565_frame);
void detector_halt_error(const char *stage, int code);
#endif
