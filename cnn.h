/*
 * Copyright (c) 2019-2025 Analog Devices, Inc. All Rights Reserved.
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
 */

/*
 * This header file was automatically @generated for the presence network from a template.
 * Please do not edit; instead, edit the template and regenerate.
 */

#ifndef __CNN_H__
#define __CNN_H__

#include <stdint.h>
typedef int32_t q31_t;
typedef int16_t q15_t;

/* Return codes */
#define CNN_FAIL 0
#define CNN_OK 1

/*
  SUMMARY OF OPS
  Hardware: 55,658,880 ops (55,413,504 macc; 221,184 comp; 24,192 add; 0 mul; 0 bitwise)
    Layer 0 (stem): 794,880 ops (746,496 macc; 48,384 comp; 0 add; 0 mul; 0 bitwise)
    Layer 1 (project1): 221,184 ops (221,184 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 2 (project1_hi): 221,184 ops (221,184 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 3 (expand2): 4,036,608 ops (3,981,312 macc; 55,296 comp; 0 add; 0 mul; 0 bitwise)
    Layer 4 (project2): 884,736 ops (884,736 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 5 (skip3): 0 ops (0 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 6 (expand3): 7,990,272 ops (7,962,624 macc; 27,648 comp; 0 add; 0 mul; 0 bitwise)
    Layer 7 (project3): 884,736 ops (884,736 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 8 (residual3): 13,824 ops (0 macc; 0 comp; 13,824 add; 0 mul; 0 bitwise)
    Layer 9 (route3): 442,368 ops (442,368 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 10 (expand4): 2,011,392 ops (1,990,656 macc; 20,736 comp; 0 add; 0 mul; 0 bitwise)
    Layer 11 (project4): 331,776 ops (331,776 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 12 (skip5): 0 ops (0 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 13 (expand5): 2,992,896 ops (2,985,984 macc; 6,912 comp; 0 add; 0 mul; 0 bitwise)
    Layer 14 (project5): 331,776 ops (331,776 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 15 (residual5): 5,184 ops (0 macc; 0 comp; 5,184 add; 0 mul; 0 bitwise)
    Layer 16 (skip6): 0 ops (0 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 17 (expand6): 2,992,896 ops (2,985,984 macc; 6,912 comp; 0 add; 0 mul; 0 bitwise)
    Layer 18 (project6): 331,776 ops (331,776 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 19 (residual6): 5,184 ops (0 macc; 0 comp; 5,184 add; 0 mul; 0 bitwise)
    Layer 20 (route6): 248,832 ops (248,832 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 21 (head): 2,992,896 ops (2,985,984 macc; 6,912 comp; 0 add; 0 mul; 0 bitwise)
    Layer 22 (refine1): 3,988,224 ops (3,981,312 macc; 6,912 comp; 0 add; 0 mul; 0 bitwise)
    Layer 23 (refine2): 3,988,224 ops (3,981,312 macc; 6,912 comp; 0 add; 0 mul; 0 bitwise)
    Layer 24 (refine3): 3,988,224 ops (3,981,312 macc; 6,912 comp; 0 add; 0 mul; 0 bitwise)
    Layer 25 (refine4): 3,988,224 ops (3,981,312 macc; 6,912 comp; 0 add; 0 mul; 0 bitwise)
    Layer 26 (refine5): 3,988,224 ops (3,981,312 macc; 6,912 comp; 0 add; 0 mul; 0 bitwise)
    Layer 27 (refine6): 3,988,224 ops (3,981,312 macc; 6,912 comp; 0 add; 0 mul; 0 bitwise)
    Layer 28 (refine7): 3,988,224 ops (3,981,312 macc; 6,912 comp; 0 add; 0 mul; 0 bitwise)
    Layer 29 (heatmap): 6,912 ops (6,912 macc; 0 comp; 0 add; 0 mul; 0 bitwise)

  RESOURCE USAGE
  Weight memory: 401,968 bytes out of 442,368 bytes total (90.9%)
  Bias memory:   1,073 bytes out of 2,048 bytes total (52.4%)
*/

/* Number of outputs for this network */
#define CNN_NUM_OUTPUTS 54

/* Use this timer to time the inference */
#define CNN_INFERENCE_TIMER MXC_TMR0

/* Port pin actions used to signal that processing is active */

#define CNN_START LED_On(1)
#define CNN_COMPLETE LED_Off(1)
#define SYS_START LED_On(0)
#define SYS_COMPLETE LED_Off(0)

/* Run software SoftMax on unloaded data */
void softmax_q17p14_q15(const q31_t * vec_in, const uint16_t dim_vec, q15_t * p_out);
/* Shift the input, then calculate SoftMax */
void softmax_shift_q17p14_q15(q31_t * vec_in, const uint16_t dim_vec, uint8_t in_shift, q15_t * p_out);

/* Stopwatch - holds the runtime when accelerator finishes */
extern volatile uint32_t cnn_time;

/* Custom memcopy routines used for weights and data */
void memcpy32(uint32_t *dst, const uint32_t *src, int n);
void memcpy32_const(uint32_t *dst, int n);

/* Enable clocks and power to accelerator, enable interrupt */
int cnn_enable(uint32_t clock_source, uint32_t clock_divider);

/* Disable clocks and power to accelerator */
int cnn_disable(void);

/* Perform minimum accelerator initialization so it can be configured */
int cnn_init(void);

/* Configure accelerator for the given network */
int cnn_configure(void);

/* Load accelerator weights */
int cnn_load_weights(void);

/* Verify accelerator weights (debug only) */
int cnn_verify_weights(void);

/* Load accelerator bias values (if needed) */
int cnn_load_bias(void);

/* Start accelerator processing */
int cnn_start(void);

/* Force stop accelerator */
int cnn_stop(void);

/* Continue accelerator after stop */
int cnn_continue(void);

/* Unload results from accelerator */
int cnn_unload(uint32_t *out_buf);

/* Turn on the boost circuit */
int cnn_boost_enable(mxc_gpio_regs_t *port, uint32_t pin);

/* Turn off the boost circuit */
int cnn_boost_disable(mxc_gpio_regs_t *port, uint32_t pin);

#endif // __CNN_H__
