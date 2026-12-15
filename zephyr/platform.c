#include <zephyr/device.h>
#include <zephyr/drivers/i2c.h>
#include <zephyr/irq.h>
#include <zephyr/kernel.h>

#include "mxc.h"
#include "camera.h"
#include "platform.h"

/* One outstanding inference and one frame at most. A completion is remembered
 * even when its interrupt arrives before the detector thread starts waiting. */
static K_SEM_DEFINE(cnn_done, 0, 1);
static K_SEM_DEFINE(frame_done, 0, 1);

extern void CNN_ISR(void);
extern void camera_irq_handler(void);

static void cnn_complete(const void *arg)
{
    ARG_UNUSED(arg);
    CNN_ISR();
    k_sem_give(&cnn_done);
}

static void camera_complete(const void *arg)
{
    ARG_UNUSED(arg);
    camera_irq_handler();
    if (camera_is_image_rcv()) {
        k_sem_give(&frame_done);
    }
}

/* ADI registers these two callbacks during initialization. The vectors
 * themselves are installed by Zephyr at link time. */
void presence_connect_irq(IRQn_Type irq, void (*callback)(void))
{
    if ((irq == CNN_IRQn && callback == CNN_ISR) ||
        (irq == PCIF_IRQn && callback == camera_irq_handler)) {
        NVIC_ClearPendingIRQ(irq);
        irq_enable(irq);
    } else {
        k_panic();
    }
}

void platform_init(void)
{
    IRQ_CONNECT(CNN_IRQn, 2, cnn_complete, NULL, 0);
    IRQ_CONNECT(PCIF_IRQn, 2, camera_complete, NULL, 0);
    SystemCoreClockUpdate();
    MXC_SYS_ClockEnable(MXC_SYS_PERIPH_CLOCK_DMA);
    MXC_SYS_Reset_Periph(MXC_SYS_RESET0_DMA);

    /* Drive the active-low occupancy LED high (off) until the first live decision. */
    const mxc_gpio_cfg_t green = {
        .port = MXC_GPIO2, .mask = MXC_GPIO_PIN_1, .func = MXC_GPIO_FUNC_OUT,
        .pad = MXC_GPIO_PAD_NONE, .vssel = MXC_GPIO_VSSEL_VDDIOH,
        .drvstr = MXC_GPIO_DRVSTR_0
    };
    MXC_GPIO_OutSet(green.port, green.mask);
    MXC_GPIO_Config(&green);
}

void platform_set_presence(bool present)
{
    if (present) {
        MXC_GPIO_OutClr(MXC_GPIO2, MXC_GPIO_PIN_1);
    } else {
        MXC_GPIO_OutSet(MXC_GPIO2, MXC_GPIO_PIN_1);
    }
}

void platform_sleep_ms(uint32_t ms)
{
    k_msleep(ms);
}

bool platform_wait_cnn(void)
{
    return k_sem_take(&cnn_done, K_SECONDS(1)) == 0;
}

bool platform_wait_frame(int channel)
{
    k_timepoint_t deadline = sys_timepoint_calc(K_SECONDS(2));
    if (k_sem_take(&frame_done, sys_timepoint_timeout(deadline)) != 0) {
        return false;
    }
    /* Frame-end and the final DMA write can occur in either order. */
    while (!(MXC_DMA->ch[channel].status & MXC_F_DMA_STATUS_CTZ_IF)) {
        if (sys_timepoint_expired(deadline)) {
            return false;
        }
        k_msleep(1);
    }
    return true;
}

/* Short delays clock the sensor's SCCB bus. Longer ones settle the sensor. */
int __wrap_MXC_Delay(uint32_t us)
{
    if (us < 1000) {
        k_busy_wait(us);
    } else {
        k_usleep(us);
    }
    return 0;
}

/* MAX20303 LDO2 supplies the OV7692 with 2.8 V. This is the command
 * sequence from the Feather BSP, issued through Zephyr's I2C driver. */
int Camera_Power(int on)
{
    static const struct i2c_dt_spec pmic = I2C_DT_SPEC_GET(DT_NODELABEL(camera_pmic));
    enum {
        AP_DATA_OUT = 0x0f, AP_COMMAND = 0x17, AP_RESPONSE = 0x18,
        LDO2_2V8 = 0x13, CONFIGURE_LDO2 = 0x42
    };
    const uint8_t ldo2_data[] = {AP_DATA_OUT, on ? 1 : 0, LDO2_2V8};
    uint8_t response;
    int64_t uptime = k_uptime_get();

    /* MAX20303 1.8 V pull-up supply takes ~180 ms after cold power-up to settle. */
    if (uptime < 200) {
        k_msleep((int32_t)(200 - uptime));
    }
    if (!device_is_ready(pmic.bus)) {
        int init_err = device_init(pmic.bus);
        if (init_err && init_err != -EALREADY) {
            return init_err;
        }
    }
    if (!i2c_is_ready_dt(&pmic)) {
        return -ENODEV;
    }
    int err = i2c_write_dt(&pmic, ldo2_data, sizeof(ldo2_data));
    if (err) {
        return err;
    }
    err = i2c_reg_write_byte_dt(&pmic, AP_COMMAND, CONFIGURE_LDO2);
    if (err) {
        return err;
    }
    k_msleep(10);
    err = i2c_reg_read_byte_dt(&pmic, AP_RESPONSE, &response);
    if (err) {
        return err;
    }
    return response == CONFIGURE_LDO2 ? 0 : -EIO;
}
