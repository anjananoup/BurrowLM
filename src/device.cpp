// RAM / GPU discovery used for automatic RAM-vs-VRAM placement.

#include "internal.hpp"

#include <ggml-backend.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

#if defined(_WIN32)
#  include <windows.h>
#elif defined(__APPLE__)
#  include <TargetConditionals.h>
#  include <mach/mach.h>
#  include <sys/sysctl.h>
#  if TARGET_OS_IPHONE
#    include <os/proc.h>
#  endif
#else
#  include <unistd.h>
#endif

namespace burrowlm {

void query_ram(int64_t & total, int64_t & available) {
    total = 0;
    available = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        total     = int64_t(st.ullTotalPhys);
        available = int64_t(st.ullAvailPhys);
    }
#elif defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) total = int64_t(mem);
#  if TARGET_OS_IPHONE
    // iOS kills apps above a per-process limit far below physical RAM.
    if (__builtin_available(iOS 13.0, *)) {
        available = int64_t(os_proc_available_memory());
    }
#  endif
    if (available == 0) {
        vm_size_t page = 0;
        host_page_size(mach_host_self(), &page);
        vm_statistics64_data_t vm{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) == KERN_SUCCESS) {
            available = int64_t(vm.free_count + vm.inactive_count + vm.purgeable_count) * int64_t(page);
        }
    }
#else // Linux, Android
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof line, f)) {
            long long kb = 0;
            if (sscanf(line, "MemTotal: %lld kB", &kb) == 1) total = kb * 1024;
            else if (sscanf(line, "MemAvailable: %lld kB", &kb) == 1) available = kb * 1024;
        }
        fclose(f);
    }
    if (total == 0) {
        long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && page > 0) total = int64_t(pages) * page;
    }
    if (available == 0) available = total / 2;
#endif
}

void query_device(brw_device_info & info) {
    memset(&info, 0, sizeof info);
    query_ram(info.ram_total_bytes, info.ram_available_bytes);

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        info.gpu_count++;
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        if (int64_t(free) > info.vram_free_bytes) {
            info.vram_free_bytes  = int64_t(free);
            info.vram_total_bytes = int64_t(total);
            const char * desc = ggml_backend_dev_description(dev);
            snprintf(info.gpu_name, sizeof info.gpu_name, "%s", desc ? desc : ggml_backend_dev_name(dev));
#if defined(__APPLE__) || defined(__ANDROID__)
            info.gpu_unified_memory = true;
#else
            info.gpu_unified_memory = (type == GGML_BACKEND_DEVICE_TYPE_IGPU);
#endif
        }
    }
}

} // namespace burrowlm
