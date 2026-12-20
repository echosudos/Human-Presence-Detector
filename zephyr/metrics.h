#pragma once

#include <stdint.h>
#include <stdio.h>

#include <zephyr/linker/linker-defs.h>
#include <zephyr/sys/util.h>

typedef struct {
    uint64_t total_us;
    uint32_t count;
    uint32_t min_us;
    uint32_t max_us;
} latency_stats_t;

static inline void record_latency(latency_stats_t *stats, uint32_t us)
{
    stats->min_us = stats->count ? MIN(stats->min_us, us) : us;
    stats->max_us = MAX(stats->max_us, us);
    stats->total_us += us;
    stats->count++;
}

static inline void print_metrics(const char *source, const latency_stats_t *stats)
{
    unsigned mean = (stats->total_us + stats->count / 2) / stats->count;
    printf("%s n=%u infer_mean_us=%u infer_min_us=%u infer_max_us=%u "
           "ram_bytes=%u/%u flash_bytes=%u/%u\r\n",
           source, (unsigned)stats->count, mean, (unsigned)stats->min_us,
           (unsigned)stats->max_us, (unsigned)(uintptr_t)_image_ram_size,
           CONFIG_SRAM_SIZE * 1024u, (unsigned)(uintptr_t)_flash_used,
           CONFIG_FLASH_SIZE * 1024u);
}
