#include <stdio.h>
#include <string.h>

#include <zephyr/device.h>
#include <zephyr/drivers/i2c.h>
#include <zephyr/irq.h>
#include <zephyr/kernel.h>
#include <zephyr/linker/linker-defs.h>
#include <zephyr/sys/atomic.h>

#include "mxc.h"
#include "camera.h"
#include "platform.h"
#include "presence.h"

#define NUM_FRAME_BUFFERS 2
#define FRAME_BYTES       (2u * INPUT_WIDTH * INPUT_HEIGHT)

#define ACTUATOR_PRIO   1
#define SENSOR_PRIO     2
#define INFERENCE_PRIO  3
#define LOGGER_PRIO     7

#define ACTUATOR_STACK_SIZE   416
#define SENSOR_STACK_SIZE     616
#define INFERENCE_STACK_SIZE  616
#define LOGGER_STACK_SIZE     824

#define CONFIRM_FRAMES 5

enum occupancy { PRESENCE_PENDING, PRESENCE_EMPTY, PRESENCE_OCCUPIED };

struct presence_filter {
    enum occupancy state;
    enum occupancy candidate;
    uint8_t streak;
    uint32_t first_release_cyc;
};

/* Only the inference task updates this state, once per processed frame. */
static bool update_presence(struct presence_filter *filter, int peak, uint32_t release_cyc)
{
    enum occupancy raw = peak >= PRESENCE_THRESHOLD ? PRESENCE_OCCUPIED : PRESENCE_EMPTY;
    if (raw != filter->candidate) {
        filter->candidate = raw;
        filter->first_release_cyc = release_cyc;
        filter->streak = 1;
    } else if (filter->streak < CONFIRM_FRAMES) {
        filter->streak++;
    }

    if (filter->streak == CONFIRM_FRAMES && raw != filter->state) {
        filter->state = raw;
        return true;
    }
    return false;
}

/* One outstanding inference and one frame at most. A completion is remembered
 * even when its interrupt arrives before the waiting thread blocks. */
static K_SEM_DEFINE(cnn_done, 0, 1);
static K_SEM_DEFINE(frame_done, 0, 1);
static K_SEM_DEFINE(release_sem, 0, 1);
static K_MUTEX_DEFINE(led_mutex);

typedef struct {
    uint8_t buf_idx;
    uint32_t seq_id;
    uint32_t t_release_cyc;
    uint32_t t_isr_cyc;
    uint32_t t_ready_cyc;
} frame_desc_t;

typedef struct {
    uint32_t seq_id;
    int peak;
    enum occupancy state;
    uint8_t streak;
    bool confirmed_now;
    uint32_t t_release_cyc;
    uint32_t first_release_cyc;
    uint32_t t_isr_cyc;
    uint32_t t_ready_cyc;
    uint32_t infer_us;
} decision_msg_t;

typedef struct {
    uint32_t seq_id;
    int peak;
    enum occupancy state;
    uint8_t streak;
    bool deadline_miss;
    uint32_t confirm_us;
    uint32_t release_to_led_us;
    uint32_t isr_to_ready_us;
    uint32_t infer_us;
    uint32_t skipped_frames;
    uint32_t overruns;
    uint32_t deadline_misses;
} log_msg_t;

static uint8_t frame_pool[NUM_FRAME_BUFFERS][FRAME_BYTES];

K_MSGQ_DEFINE(free_buf_q, sizeof(uint8_t), NUM_FRAME_BUFFERS, 4);
K_MSGQ_DEFINE(ready_frame_q, sizeof(frame_desc_t), NUM_FRAME_BUFFERS, 4);
K_MSGQ_DEFINE(decision_q, sizeof(decision_msg_t), 2, 4);
K_MSGQ_DEFINE(log_q, sizeof(log_msg_t), 8, 4);

static K_THREAD_STACK_DEFINE(actuator_stack, ACTUATOR_STACK_SIZE);
static K_THREAD_STACK_DEFINE(sensor_stack, SENSOR_STACK_SIZE);
static K_THREAD_STACK_DEFINE(inference_stack, INFERENCE_STACK_SIZE);
static K_THREAD_STACK_DEFINE(logger_stack, LOGGER_STACK_SIZE);

static struct k_thread actuator_thread;
static struct k_thread sensor_thread;
static struct k_thread inference_thread;
static struct k_thread logger_thread;
static k_tid_t main_thread;

static int cam_channel = -1;
static volatile uint32_t scheduled_release_cyc;
static volatile uint32_t last_frame_isr_cyc;

static atomic_t capture_busy = ATOMIC_INIT(0);
static atomic_t rtos_halted = ATOMIC_INIT(0);
static atomic_t skipped_frames = ATOMIC_INIT(0);
static atomic_t overrun_count = ATOMIC_INIT(0);
static atomic_t deadline_miss_count = ATOMIC_INIT(0);
static atomic_t dropped_logs = ATOMIC_INIT(0);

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
        last_frame_isr_cyc = k_cycle_get_32();
        k_sem_give(&frame_done);
    }
}

static void release_timer_expiry(struct k_timer *timer)
{
    ARG_UNUSED(timer);
    if (atomic_get(&rtos_halted) != 0) {
        return;
    }
    if (k_sem_count_get(&release_sem) != 0 || atomic_get(&capture_busy) != 0) {
        atomic_inc(&overrun_count);
        return;
    }
    scheduled_release_cyc = k_cycle_get_32();
    k_sem_give(&release_sem);
}

static K_TIMER_DEFINE(release_timer, release_timer_expiry, NULL);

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
    k_mutex_lock(&led_mutex, K_FOREVER);
    if (present) {
        MXC_GPIO_OutClr(MXC_GPIO2, MXC_GPIO_PIN_1);
    } else {
        MXC_GPIO_OutSet(MXC_GPIO2, MXC_GPIO_PIN_1);
    }
    k_mutex_unlock(&led_mutex);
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

static void sensor_task_fn(void *p1, void *p2, void *p3)
{
    ARG_UNUSED(p1);
    ARG_UNUSED(p2);
    ARG_UNUSED(p3);

    uint32_t seq_id = 0;

    for (;;) {
        k_sem_take(&release_sem, K_FOREVER);
        uint32_t t_release = scheduled_release_cyc;

        uint8_t buf_idx;
        if (k_msgq_get(&free_buf_q, &buf_idx, K_NO_WAIT) != 0) {
            atomic_inc(&skipped_frames);
            continue;
        }

        atomic_set(&capture_busy, 1);
        /* Discard any stale frame-end completion before starting a new capture. */
        k_sem_reset(&frame_done);

        int status = camera_start_capture_image();
        if (status != STATUS_OK) {
            atomic_set(&rtos_halted, 1);
            k_timer_stop(&release_timer);
            detector_halt_error("capture start", status);
        }

        if (!platform_wait_frame(cam_channel)) {
            atomic_set(&rtos_halted, 1);
            k_timer_stop(&release_timer);
            detector_halt_error("camera frame timeout", cam_channel);
        }

        uint8_t *frame = NULL;
        uint32_t length = 0, width = 0, height = 0;
        camera_get_image(&frame, &length, &width, &height);
        if (!frame || width != INPUT_WIDTH || height != INPUT_HEIGHT || length != FRAME_BYTES) {
            atomic_set(&rtos_halted, 1);
            k_timer_stop(&release_timer);
            detector_halt_error("camera frame size", (int)length);
        }

        /* Copy out of the single SDK DMA buffer only after frame-end and CTZ_IF. */
        memcpy(frame_pool[buf_idx], frame, FRAME_BYTES);
        uint32_t t_ready = k_cycle_get_32();
        atomic_set(&capture_busy, 0);

        frame_desc_t desc = {
            .buf_idx = buf_idx,
            .seq_id = ++seq_id,
            .t_release_cyc = t_release,
            .t_isr_cyc = last_frame_isr_cyc,
            .t_ready_cyc = t_ready,
        };

        if (k_msgq_put(&ready_frame_q, &desc, K_NO_WAIT) != 0) {
            k_msgq_put(&free_buf_q, &buf_idx, K_FOREVER);
            atomic_inc(&skipped_frames);
        }
    }
}

/* Exclude camera capture and queue wait from RGB565-to-score latency. */
static int timed_inference(const uint8_t *frame, uint32_t *elapsed_us)
{
    k_sem_reset(&cnn_done);
    uint32_t start = k_cycle_get_32();
    int peak = detector_run_inference(frame);
    *elapsed_us = k_cyc_to_us_near32(k_cycle_get_32() - start);
    return peak;
}

static void inference_task_fn(void *p1, void *p2, void *p3)
{
    ARG_UNUSED(p1);
    ARG_UNUSED(p2);
    ARG_UNUSED(p3);

    struct presence_filter filter = {0};
    for (;;) {
        frame_desc_t desc;
        k_msgq_get(&ready_frame_q, &desc, K_FOREVER);

        uint32_t infer_us;
        int peak = timed_inference(frame_pool[desc.buf_idx], &infer_us);

        /* Return buffer immediately after CNN input SRAM is loaded and run. */
        uint8_t buf_idx = desc.buf_idx;
        k_msgq_put(&free_buf_q, &buf_idx, K_FOREVER);

        bool confirmed = update_presence(&filter, peak, desc.t_release_cyc);
        decision_msg_t decision = {
            .seq_id = desc.seq_id,
            .peak = peak,
            .state = filter.state,
            .streak = filter.streak,
            .confirmed_now = confirmed,
            .t_release_cyc = desc.t_release_cyc,
            .first_release_cyc = filter.first_release_cyc,
            .t_isr_cyc = desc.t_isr_cyc,
            .t_ready_cyc = desc.t_ready_cyc,
            .infer_us = infer_us,
        };

        if (k_msgq_put(&decision_q, &decision, K_NO_WAIT) != 0) {
            /* Drop oldest stale decision so actuator sees the freshest frame. */
            decision_msg_t stale;
            (void)k_msgq_get(&decision_q, &stale, K_NO_WAIT);
            (void)k_msgq_put(&decision_q, &decision, K_NO_WAIT);
        }
    }
}

static void actuator_task_fn(void *p1, void *p2, void *p3)
{
    ARG_UNUSED(p1);
    ARG_UNUSED(p2);
    ARG_UNUSED(p3);

    for (;;) {
        decision_msg_t decision;
        k_msgq_get(&decision_q, &decision, K_FOREVER);

        platform_set_presence(decision.state == PRESENCE_OCCUPIED);
        uint32_t t_led = k_cycle_get_32();

        uint32_t rel_to_led_us = k_cyc_to_us_near32(t_led - decision.t_release_cyc);
        bool miss = rel_to_led_us > (INPUT_TO_LED_DEADLINE_MS * 1000u);
        if (miss) {
            atomic_inc(&deadline_miss_count);
        }

        log_msg_t log_msg = {
            .seq_id = decision.seq_id,
            .peak = decision.peak,
            .state = decision.state,
            .streak = decision.streak,
            .confirm_us = decision.confirmed_now
                ? k_cyc_to_us_near32(t_led - decision.first_release_cyc) : 0,
            .deadline_miss = miss,
            .release_to_led_us = rel_to_led_us,
            .isr_to_ready_us = k_cyc_to_us_near32(decision.t_ready_cyc - decision.t_isr_cyc),
            .infer_us = decision.infer_us,
            .skipped_frames = (uint32_t)atomic_get(&skipped_frames),
            .overruns = (uint32_t)atomic_get(&overrun_count),
            .deadline_misses = (uint32_t)atomic_get(&deadline_miss_count),
        };

        if (k_msgq_put(&log_q, &log_msg, K_NO_WAIT) != 0) {
            atomic_inc(&dropped_logs);
        }
    }
}

static void print_thread_stack_usage(const char *name, k_tid_t tid, size_t total)
{
    size_t unused = 0;
    if (k_thread_stack_space_get(tid, &unused) == 0) {
        size_t used = total - unused;
        printf("  stack %-9s: %u / %u bytes used (%u free)\r\n",
               name, (unsigned)used, (unsigned)total, (unsigned)unused);
    }
}

typedef struct {
    uint64_t total_us;
    uint32_t count;
    uint32_t min_us;
    uint32_t max_us;
} latency_stats_t;

static void record_latency(latency_stats_t *stats, uint32_t us)
{
    stats->min_us = stats->count ? MIN(stats->min_us, us) : us;
    stats->max_us = MAX(stats->max_us, us);
    stats->total_us += us;
    stats->count++;
}

static void print_metrics(const char *source, const latency_stats_t *stats)
{
    unsigned mean = (stats->total_us + stats->count / 2) / stats->count;
    printf("%s n=%u infer_mean_us=%u infer_min_us=%u infer_max_us=%u "
           "ram_bytes=%u/%u flash_bytes=%u/%u\r\n",
           source, (unsigned)stats->count, mean, (unsigned)stats->min_us,
           (unsigned)stats->max_us, (unsigned)(uintptr_t)_image_ram_size,
           CONFIG_SRAM_SIZE * 1024u, (unsigned)(uintptr_t)_flash_used,
           CONFIG_FLASH_SIZE * 1024u);
}

static void logger_task_fn(void *p1, void *p2, void *p3)
{
    ARG_UNUSED(p1);
    ARG_UNUSED(p2);
    ARG_UNUSED(p3);

    latency_stats_t stats = {0};

    for (;;) {
        log_msg_t msg;
        k_msgq_get(&log_q, &msg, K_FOREVER);

        static const char *const states[] = {
            [PRESENCE_PENDING] = "PENDING",
            [PRESENCE_EMPTY] = "NO HUMAN",
            [PRESENCE_OCCUPIED] = "HUMAN PRESENT",
        };
        printf("%s  seq=%u peak=%d thr=%d lat_us=%u (isr_ready=%u infer=%u) skip=%u ovr=%u miss=%u"
               " raw=%d streak=%u/%u confirm_us=%u%s\r\n",
               states[msg.state],
               (unsigned)msg.seq_id,
               msg.peak,
               PRESENCE_THRESHOLD,
               (unsigned)msg.release_to_led_us,
               (unsigned)msg.isr_to_ready_us,
               (unsigned)msg.infer_us,
               (unsigned)msg.skipped_frames,
               (unsigned)msg.overruns,
               (unsigned)msg.deadline_misses,
               msg.peak >= PRESENCE_THRESHOLD,
               (unsigned)msg.streak, CONFIRM_FRAMES,
               (unsigned)msg.confirm_us,
               msg.deadline_miss ? " [DEADLINE MISS]" : "");

        record_latency(&stats, msg.infer_us);
        if (stats.count == 25) {
            print_metrics("LIVE", &stats);
            stats = (latency_stats_t){0};
            printf("STACK HWM @seq=%u (dropped_logs=%u):\r\n",
                   (unsigned)msg.seq_id, (unsigned)atomic_get(&dropped_logs));
            print_thread_stack_usage("actuator", &actuator_thread, ACTUATOR_STACK_SIZE);
            print_thread_stack_usage("sensor", &sensor_thread, SENSOR_STACK_SIZE);
            print_thread_stack_usage("inference", &inference_thread, INFERENCE_STACK_SIZE);
            print_thread_stack_usage("logger", &logger_thread, LOGGER_STACK_SIZE);
            print_thread_stack_usage("main", main_thread, CONFIG_MAIN_STACK_SIZE);
        }
    }
}

void platform_run_rtos(int camera_channel)
{
    cam_channel = camera_channel;
    main_thread = k_current_get();

    for (uint8_t i = 0; i < NUM_FRAME_BUFFERS; ++i) {
        k_msgq_put(&free_buf_q, &i, K_FOREVER);
    }

    k_tid_t tid_act = k_thread_create(&actuator_thread, actuator_stack,
                                      K_THREAD_STACK_SIZEOF(actuator_stack),
                                      actuator_task_fn, NULL, NULL, NULL,
                                      ACTUATOR_PRIO, 0, K_NO_WAIT);
    k_thread_name_set(tid_act, "actuator");

    k_tid_t tid_sen = k_thread_create(&sensor_thread, sensor_stack,
                                      K_THREAD_STACK_SIZEOF(sensor_stack),
                                      sensor_task_fn, NULL, NULL, NULL,
                                      SENSOR_PRIO, 0, K_NO_WAIT);
    k_thread_name_set(tid_sen, "sensor");

    k_tid_t tid_inf = k_thread_create(&inference_thread, inference_stack,
                                      K_THREAD_STACK_SIZEOF(inference_stack),
                                      inference_task_fn, NULL, NULL, NULL,
                                      INFERENCE_PRIO, 0, K_NO_WAIT);
    k_thread_name_set(tid_inf, "inference");

    k_tid_t tid_log = k_thread_create(&logger_thread, logger_stack,
                                      K_THREAD_STACK_SIZEOF(logger_stack),
                                      logger_task_fn, NULL, NULL, NULL,
                                      LOGGER_PRIO, 0, K_NO_WAIT);
    k_thread_name_set(tid_log, "logger");

    printf("RTOS started: period=%ums deadline=%ums\r\n",
           CAPTURE_PERIOD_MS, INPUT_TO_LED_DEADLINE_MS);

    k_timer_start(&release_timer, K_MSEC(CAPTURE_PERIOD_MS), K_MSEC(CAPTURE_PERIOD_MS));

    for (;;) {
        k_sleep(K_FOREVER);
    }
}
