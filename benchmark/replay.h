#pragma once

#include <stddef.h>
#include <stdint.h>

typedef int (*inference_fn)(const uint8_t *frame, uint32_t *elapsed_us);

void replay_test_set(uint8_t *frame, size_t frame_bytes, inference_fn infer);
unsigned detector_peak_index(int peak);
