// On-demand single-thread CPU pulses for measuring laptop thermal dynamics.
#import <Foundation/NSProcessInfo.h>

#include <mach/mach_time.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

enum { PULSE_US = 400000, CHECK_US = 20000, MAX_DUTY_PERMILLE = 650 };

static uint64_t nanoseconds(clockid_t clock) {
    struct timespec value;
    clock_gettime(clock, &value);
    return (uint64_t)value.tv_sec * 1000000000 + value.tv_nsec;
}

int main(void) {
    if (pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) != 0) return 2;
    mach_timebase_info_data_t timebase;
    if (mach_timebase_info(&timebase) != KERN_SUCCESS) return 2;
    uint64_t pulse_ticks = (uint64_t)PULSE_US * 1000 * timebase.denom / timebase.numer;
    uint64_t check_ticks = (uint64_t)CHECK_US * 1000 * timebase.denom / timebase.numer;
    setvbuf(stdout, NULL, _IOLBF, 0);
    puts("READY 1");
    NSProcessInfo *info = [NSProcessInfo processInfo];
    volatile uint64_t counter = 1;
    char line[64];
    while (fgets(line, sizeof(line), stdin) != NULL) {
        unsigned int sequence;
        int duty;
        char extra;
        if (sscanf(line, "%u %d %c", &sequence, &duty, &extra) != 2
            || duty < 0 || duty > MAX_DUTY_PERMILLE) {
            fputs("INVALID\n", stdout);
            return 2;
        }

        uint64_t start = mach_absolute_time();
        uint64_t cpu_start = nanoseconds(CLOCK_THREAD_CPUTIME_ID);
        uint64_t deadline = start + pulse_ticks;
        uint64_t next_check = start;
        uint64_t cpu_budget = (uint64_t)PULSE_US * (unsigned int)duty;
        while (true) {
            uint64_t now = mach_absolute_time();
            if (now >= next_check) {
                if (info.thermalState != NSProcessInfoThermalStateNominal || info.lowPowerModeEnabled) {
                    printf("HALT %u %ld\n", sequence, (long)info.thermalState);
                    return 3;
                }
                next_check = now + check_ticks;
            }
            if (now >= deadline || nanoseconds(CLOCK_THREAD_CPUTIME_ID) - cpu_start >= cpu_budget) break;
            for (unsigned int i = 0; i < 128; ++i) counter = counter * 3 + 1;
        }
        mach_wait_until(deadline);
        uint64_t elapsed = (mach_absolute_time() - start) * timebase.numer / timebase.denom;
        uint64_t cpu = nanoseconds(CLOCK_THREAD_CPUTIME_ID) - cpu_start;
        printf("DONE %u %llu %llu\n", sequence, (unsigned long long)elapsed, (unsigned long long)cpu);
    }
    return 0;
}
