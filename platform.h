#pragma once

#include <stdbool.h>
#include <stdint.h>

// Board-specific setup, green occupancy indicator, and completion waits.
void platform_set_presence(bool present);
void platform_init(void);
void platform_sleep_ms(uint32_t ms);
bool platform_wait_cnn(void);
bool platform_wait_frame(int channel);
