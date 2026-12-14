#pragma once

#include <stdint.h>

#include <model/presence_output.h>

// Original 64x48 bundles predate the input dimensions in the model header.
#ifndef PRESENCE_INPUT_WIDTH
#define PRESENCE_INPUT_WIDTH 64
#define PRESENCE_INPUT_HEIGHT 48
#endif
#define INPUT_WIDTH PRESENCE_INPUT_WIDTH
#define INPUT_HEIGHT PRESENCE_INPUT_HEIGHT
#define HEATMAP_CELLS ((INPUT_WIDTH / 8) * (INPUT_HEIGHT / 8))

// The OV7692 sends the high byte first. Expand RGB565 by zero-filling
// the low channel bits, then center each byte like the training input.
static inline uint32_t camera_pixel(const uint8_t *pixel)
{
    uint32_t rgb565 = ((uint32_t)pixel[0] << 8) | pixel[1];
    uint32_t r = (rgb565 >> 8) & 0xf8;
    uint32_t g = (rgb565 >> 3) & 0xfc;
    uint32_t b = (rgb565 << 3) & 0xf8;
    return (r | (g << 8) | (b << 16)) ^ 0x00808080u;
}

// The CFS unloader zero-extends each 8-bit CNN output into a 16-bit slot.
static inline int signed_cell(uint16_t slot)
{
    int byte = slot & 0xff;
    return byte < 128 ? byte : byte - 256;
}
