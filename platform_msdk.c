#include "mxc.h"
#include "camera.h"
#include "cnn.h"
#include "platform.h"

void platform_init(void)
{
    LED_Off(LED_GREEN);
    MXC_ICC_Enable(MXC_ICC0);
    MXC_SYS_Clock_Select(MXC_SYS_CLOCK_IPO);
    SystemCoreClockUpdate();
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

void platform_set_presence(bool present)
{
    if (present) {
        LED_On(LED_GREEN);
    } else {
        LED_Off(LED_GREEN);
    }
}

void platform_sleep_ms(uint32_t ms)
{
    MXC_Delay(MSEC(ms));
}

bool platform_wait_cnn(void)
{
    uint32_t start = DWT->CYCCNT;
    while (!cnn_time) {
        if ((uint32_t)(DWT->CYCCNT - start) >= SystemCoreClock) {
            return false;
        }
    }
    return true;
}

bool platform_wait_frame(int channel)
{
    uint32_t start = DWT->CYCCNT;
    while (!camera_is_image_rcv() || !(MXC_DMA->ch[channel].status & MXC_F_DMA_STATUS_CTZ_IF)) {
        if ((uint32_t)(DWT->CYCCNT - start) >= 2u * SystemCoreClock) {
            return false;
        }
    }
    return true;
}
