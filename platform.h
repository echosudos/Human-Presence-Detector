#pragma once

#include <stdbool.h>
#include <stdint.h>

void platform_init(void);
void platform_sleep_ms(uint32_t ms);
bool platform_wait_cnn(void);
bool platform_wait_frame(int channel);
