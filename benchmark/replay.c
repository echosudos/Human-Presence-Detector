#include <stdio.h>
#include <string.h>

#include <zephyr/drivers/uart.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/byteorder.h>
#include <zephyr/sys/crc.h>

#include "presence.h"
#include "replay.h"
#include "zephyr/metrics.h"

/* Only main owns the console and frame pool during boot replay. */
static bool read_uart(uint8_t *data, size_t size, k_timepoint_t deadline)
{
    const struct device *uart = DEVICE_DT_GET(DT_CHOSEN(zephyr_console));
    for (size_t i = 0; i < size; ++i) {
        while (uart_poll_in(uart, &data[i]) != 0) {
            if (sys_timepoint_expired(deadline)) {
                return false;
            }
            k_usleep(100);
        }
    }
    return true;
}

void replay_test_set(uint8_t *frame, size_t frame_bytes, inference_fn infer)
{
    uint8_t header[6];
    printf("TEST window width=%u height=%u threshold=%d\r\n",
           INPUT_WIDTH, INPUT_HEIGHT, PRESENCE_THRESHOLD);
    if (!read_uart(header, sizeof(header), sys_timepoint_calc(K_SECONDS(1))) ||
        memcmp(header, "TEST", 4) != 0) {
        return;
    }

    unsigned count = sys_get_le16(header + 4);
    if (!count) {
        return;
    }
    latency_stats_t stats = {0};
    unsigned tp = 0, tn = 0, fp = 0, fn = 0;
    printf("TEST ready n=%u\r\n", count);
    for (unsigned i = 1; i <= count; ++i) {
        uint8_t label, checksum[4];
        k_timepoint_t deadline = sys_timepoint_calc(K_SECONDS(5));
        if (!read_uart(&label, 1, deadline) || label > 1 ||
            !read_uart(frame, frame_bytes, deadline) ||
            !read_uart(checksum, sizeof(checksum), deadline) ||
            crc32_ieee_update(crc32_ieee(&label, 1), frame, frame_bytes) != sys_get_le32(checksum)) {
            printf("TEST aborted seq=%u (timeout, label or CRC error)\r\n", i);
            return;
        }
        uint32_t us;
        int peak = infer(frame, &us);
        bool present = peak >= PRESENCE_THRESHOLD;
        record_latency(&stats, us);
        tp += present && label;
        tn += !present && !label;
        fp += present && !label;
        fn += !present && label;
        unsigned cell = detector_peak_index(peak);
        printf("TEST seq=%u label=%u predicted=%u peak=%d infer_us=%u col=%u row=%u\r\n",
               i, label, present, peak, (unsigned)us,
               cell % (INPUT_WIDTH / 8), cell / (INPUT_WIDTH / 8));
    }
    unsigned accuracy = ((tp + tn) * 10000u + count / 2) / count;
    printf("TEST accuracy=%u.%02u%% correct=%u/%u tp=%u tn=%u fp=%u fn=%u\r\n",
           accuracy / 100, accuracy % 100, tp + tn, count, tp, tn, fp, fn);
    print_metrics("TEST", &stats);
}
