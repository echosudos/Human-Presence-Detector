/******************************************************************************
 *
 * Copyright (C) 2022-2023 Maxim Integrated Products, Inc. (now owned by 
 * Analog Devices, Inc.),
 * Copyright (C) 2023-2024 Analog Devices, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 ******************************************************************************/

#include <stdio.h>
#include <stdint.h>

#include "board.h"
#include "camera.h"
#include "cnn.h"
#include "dma.h"
#include "mxc.h"
#include "model/presence_output.h"
#include "presence.h"
#include "sampledata.h"

#define CNN_INPUT ((volatile uint32_t *)0x50400000u)
#define INPUT_PIXELS (INPUT_WIDTH * INPUT_HEIGHT)

static const uint32_t self_test_input[] = SAMPLE_INPUT_0;
static _Alignas(uint32_t) uint16_t heatmap[HEATMAP_CELLS];

_Static_assert(sizeof(heatmap) == CNN_NUM_OUTPUTS * sizeof(uint32_t), "CNN unload size");
_Static_assert(sizeof(self_test_input) == INPUT_PIXELS * sizeof(uint32_t), "CNN input size");

static void stop_with_error(const char *stage, int code)
{
    for (;;) {
        printf("ERROR %s (%d)\r\n", stage, code);
        MXC_Delay(SEC(2));
    }
}

static void infer(void)
{
    uint32_t start = DWT->CYCCNT;
    cnn_start();
    while (!cnn_time) {
        if ((uint32_t)(DWT->CYCCNT - start) >= SystemCoreClock) {
            stop_with_error("CNN timeout", -1);
        }
    }
    cnn_unload((uint32_t *)(void *)heatmap);
}

static void start_accelerator(void)
{
    mxc_gpio_cfg_t boost = {
        .port = MXC_GPIO2, .mask = MXC_GPIO_PIN_5, .pad = MXC_GPIO_PAD_NONE,
        .func = MXC_GPIO_FUNC_OUT, .vssel = MXC_GPIO_VSSEL_VDDIO, .drvstr = MXC_GPIO_DRVSTR_0
    };
    MXC_GPIO_Config(&boost);
    MXC_GPIO_OutSet(boost.port, boost.mask);
    cnn_enable(MXC_S_GCR_PCLKDIV_CNNCLKSEL_PCLK, MXC_S_GCR_PCLKDIV_CNNCLKDIV_DIV1);
    cnn_init();
    cnn_load_weights();
    cnn_load_bias();
    cnn_configure();
    for (unsigned i = 0; i < INPUT_PIXELS; ++i) {
        CNN_INPUT[i] = self_test_input[i];
    }
    infer();
    for (unsigned i = 0; i < HEATMAP_CELLS; ++i) {
        if (signed_cell(heatmap[i]) != expected_heatmap[i]) {
            stop_with_error("CNN self-test cell", (int)i);
        }
    }
    printf("CNN self-test passed\r\n");
}

static int start_camera(void)
{
    Camera_Power(POWER_ON);
    MXC_Delay(MSEC(200));
    int status = camera_init(10000000);
    if (status != STATUS_OK) {
        stop_with_error("OV7692 init", status);
    }
    status = MXC_DMA_Init();
    if (status != E_NO_ERROR) {
        stop_with_error("DMA init", status);
    }
    int channel = MXC_DMA_AcquireChannel();
    if (channel < 0) {
        stop_with_error("DMA channel", channel);
    }
    status = camera_setup(INPUT_WIDTH, INPUT_HEIGHT, PIXFORMAT_RGB565, FIFO_FOUR_BYTE,
                          USE_DMA, channel);
    if (status != STATUS_OK) {
        stop_with_error("OV7692 setup", status);
    }
    return channel;
}

static void load_camera_frame(int channel)
{
    uint8_t *frame;
    uint32_t length, width, height;
    int status = camera_start_capture_image();
    if (status != STATUS_OK) {
        stop_with_error("capture start", status);
    }
    uint32_t start = DWT->CYCCNT;
    while (!camera_is_image_rcv() || !(MXC_DMA->ch[channel].status & MXC_F_DMA_STATUS_CTZ_IF)) {
        if ((uint32_t)(DWT->CYCCNT - start) >= 2u * SystemCoreClock) {
            stop_with_error("camera frame timeout", channel);
        }
    }
    camera_get_image(&frame, &length, &width, &height);
    if (!frame || width != INPUT_WIDTH || height != INPUT_HEIGHT || length != 2 * INPUT_PIXELS) {
        stop_with_error("camera frame size", (int)length);
    }
    for (unsigned i = 0; i < INPUT_PIXELS; ++i) {
        CNN_INPUT[i] = camera_pixel(frame + 2 * i);
    }
}

int main(void)
{
    MXC_ICC_Enable(MXC_ICC0);
    MXC_SYS_Clock_Select(MXC_SYS_CLOCK_IPO);
    SystemCoreClockUpdate();
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    MXC_Delay(SEC(2));
    printf("\r\nMAX78000FTHR EfficientNetV2 human presence\r\n");
    start_accelerator();
    int channel = start_camera();

    for (;;) {
        cnn_init();
        load_camera_frame(channel);
        infer();
        int peak = -128;
        for (unsigned i = 0; i < HEATMAP_CELLS; ++i) {
            int cell = signed_cell(heatmap[i]);
            if (cell > peak) {
                peak = cell;
            }
        }
        printf("%s  peak=%d threshold=%d\r\n",
               peak >= PRESENCE_THRESHOLD ? "HUMAN PRESENT" : "NO HUMAN", peak, PRESENCE_THRESHOLD);
        MXC_Delay(MSEC(200));
    }
}
