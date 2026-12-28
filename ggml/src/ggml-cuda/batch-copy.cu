#include "batch-copy.cuh"
#include "common-context.cuh"
#include "common-math.cuh"

#include <algorithm>
#include <array>
#include <climits>
#include <mutex>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct ggml_cuda_batch_copy_descriptor {
    const unsigned char * src;
    unsigned char * dst;
    size_t size;
};

static __global__ void ggml_cuda_batch_copy_kernel(const ggml_cuda_batch_copy_descriptor * copies, size_t count) {
    // Blocks along y cooperate on each descriptor.
    const size_t index = blockIdx.x;
    if (index >= count) {
        return;
    }
    const size_t first = (size_t) blockIdx.y * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.y * blockDim.x;
    const auto copy = copies[index];
    // Use 16-, 8-, 4-, or 2-byte copies when both pointers meet that alignment; threads copy separate chunks.
    const uintptr_t alignment = (uintptr_t) copy.src | (uintptr_t) copy.dst;
    size_t tail = 0;
    if (alignment % 16 == 0) {
        for (size_t i = first; i < copy.size / 16; i += stride) {
            ggml_cuda_memcpy_1<16>(copy.dst + 16*i, copy.src + 16*i);
        }
        tail = copy.size / 16 * 16;
    } else if (alignment % 8 == 0) {
        for (size_t i = first; i < copy.size / 8; i += stride) {
            ggml_cuda_memcpy_1<8>(copy.dst + 8*i, copy.src + 8*i);
        }
        tail = copy.size / 8 * 8;
    } else if (alignment % 4 == 0) {
        for (size_t i = first; i < copy.size / 4; i += stride) {
            ggml_cuda_memcpy_1<4>(copy.dst + 4*i, copy.src + 4*i);
        }
        tail = copy.size / 4 * 4;
    } else if (alignment % 2 == 0) {
        for (size_t i = first; i < copy.size / 2; i += stride) {
            ggml_cuda_memcpy_1<2>(copy.dst + 2*i, copy.src + 2*i);
        }
        tail = copy.size / 2 * 2;
    }
    // Copy trailing bytes, or the entire range when no wider alignment is available.
    for (size_t i = tail + first; i < copy.size; i += stride) {
        ggml_cuda_memcpy_1<1>(copy.dst + i, copy.src + i);
    }
}

struct ggml_cuda_batch_copy_active_range {
    uintptr_t begin;
    uintptr_t end;
};

static std::mutex & ggml_cuda_batch_copy_active_mutex() {
    static std::mutex mutex;
    return mutex;
}

static std::vector<ggml_cuda_batch_copy_active_range> & ggml_cuda_batch_copy_active_ranges() {
    static std::vector<ggml_cuda_batch_copy_active_range> ranges;
    return ranges;
}

static ggml_cuda_batch_copy_active_range ggml_cuda_batch_copy_page_range(uintptr_t begin, size_t size) {
    // Round to 64 KiB so concurrent threads on the same OS page cannot race on cudaHostRegister/Unregister.
    constexpr uintptr_t page_mask = 65536 - 1;
    const uintptr_t end = begin + size;
    const uintptr_t aligned_begin = begin & ~page_mask;
    const uintptr_t aligned_end = end <= UINTPTR_MAX - page_mask ? (end + page_mask) & ~page_mask : UINTPTR_MAX;
    return {aligned_begin, aligned_end};
}

static bool ggml_cuda_batch_copy_overlaps_active_locked(const ggml_cuda_batch_copy_active_range & range) {
    for (const auto & r : ggml_cuda_batch_copy_active_ranges()) {
        if (range.begin < r.end && r.begin < range.end) {
            return true;
        }
    }
    return false;
}

static void ggml_cuda_batch_copy_erase_active(const ggml_cuda_batch_copy_active_range & range) {
    std::lock_guard<std::mutex> lock(ggml_cuda_batch_copy_active_mutex());
    auto & ranges = ggml_cuda_batch_copy_active_ranges();
    for (auto it = ranges.begin(); it != ranges.end(); ++it) {
        if (it->begin == range.begin && it->end == range.end) {
            ranges.erase(it);
            return;
        }
    }
}

static bool ggml_cuda_batch_copy_is_writable_host(void * ptr) {
    unsigned int flags = 0;
    if (cudaHostGetFlags(&flags, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
#if CUDART_VERSION >= 11010
    if ((flags & cudaHostRegisterReadOnly) != 0) {
        return false;
    }
#endif
    return true;
}

#if defined(GGML_USE_VMM)
static bool ggml_cuda_batch_copy_in_single_range(const void * ptr, size_t size) {
    CUdeviceptr range_start = 0;
    size_t range_size = 0;
    const uintptr_t addr = (uintptr_t) ptr;
    return cuPointerGetAttribute(&range_start, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, (CUdeviceptr) addr) == CUDA_SUCCESS &&
           cuPointerGetAttribute(&range_size, CU_POINTER_ATTRIBUTE_RANGE_SIZE, (CUdeviceptr) addr) == CUDA_SUCCESS &&
           addr >= (uintptr_t) range_start &&
           addr - (uintptr_t) range_start <= range_size &&
           size <= range_size - (addr - (uintptr_t) range_start);
}
#endif

static bool ggml_cuda_batch_copy_is_prepinned(
        void * host, size_t size, const void * const * data, const size_t * sizes, size_t n_tensors,
        bool to_host, unsigned char ** out_device) {
    if (!host || size == 0) {
        return false;
    }
    unsigned char * host_end = (unsigned char *) host + size - 1;
    cudaPointerAttributes attr_begin = {};
    cudaPointerAttributes attr_end = {};
    unsigned char * dev_begin = nullptr;
    unsigned char * dev_end = nullptr;
    const bool endpoints_mapped =
        cudaPointerGetAttributes(&attr_begin, host) == cudaSuccess &&
        cudaPointerGetAttributes(&attr_end, host_end) == cudaSuccess &&
        attr_begin.type == cudaMemoryTypeHost &&
        attr_end.type == cudaMemoryTypeHost &&
        cudaHostGetDevicePointer((void **) &dev_begin, host, 0) == cudaSuccess &&
        cudaHostGetDevicePointer((void **) &dev_end, host_end, 0) == cudaSuccess &&
        dev_begin != nullptr &&
        (uintptr_t) dev_end >= (uintptr_t) dev_begin &&
        (uintptr_t) dev_end - (uintptr_t) dev_begin == size - 1;
    if (!endpoints_mapped) {
        (void) cudaGetLastError();
        return false;
    }
    if (to_host && !ggml_cuda_batch_copy_is_writable_host(host)) {
        return false;
    }
#if defined(GGML_USE_VMM)
    // A single contiguous pinned allocation covers every tensor span in [host, host + size).
    if (ggml_cuda_batch_copy_in_single_range(host, size)) {
        *out_device = dev_begin;
        return true;
    }
#endif
    // Verify each tensor span individually when the range is not proven to be one allocation.
    const uintptr_t host_base = (uintptr_t) host;
    const uintptr_t dev_base  = (uintptr_t) dev_begin;
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        void * ptr_begin = const_cast<void *>(data[i]);
        unsigned char * ptr_end = (unsigned char *) ptr_begin + sizes[i] - 1;
        cudaPointerAttributes a0 = {};
        cudaPointerAttributes a1 = {};
        unsigned char * d0 = nullptr;
        unsigned char * d1 = nullptr;
        const bool ok =
            cudaPointerGetAttributes(&a0, ptr_begin) == cudaSuccess &&
            cudaPointerGetAttributes(&a1, ptr_end) == cudaSuccess &&
            a0.type == cudaMemoryTypeHost &&
            a1.type == cudaMemoryTypeHost &&
            cudaHostGetDevicePointer((void **) &d0, ptr_begin, 0) == cudaSuccess &&
            cudaHostGetDevicePointer((void **) &d1, ptr_end, 0) == cudaSuccess &&
            (uintptr_t) d0 == dev_base + ((uintptr_t) ptr_begin - host_base) &&
            (uintptr_t) d1 >= (uintptr_t) d0 &&
            (uintptr_t) d1 - (uintptr_t) d0 == sizes[i] - 1;
        if (!ok) {
            (void) cudaGetLastError();
            return false;
        }
        if (to_host && !ggml_cuda_batch_copy_is_writable_host(ptr_begin)) {
            return false;
        }
#if defined(GGML_USE_VMM)
        if (!ggml_cuda_batch_copy_in_single_range(ptr_begin, sizes[i])) {
            return false;
        }
#endif
    }
    *out_device = dev_begin;
    return true;
}

struct ggml_cuda_batch_copy_mapping {
    void * host = nullptr;
    unsigned char * device = nullptr;
    bool registered = false;
    bool tracked = false;
    ggml_cuda_batch_copy_active_range active_range = {0, 0};

    ggml_cuda_batch_copy_mapping(
            void * host, size_t size, const void * const * data, const size_t * sizes,
            size_t n_tensors, bool to_host) {
        if (!host || size == 0) {
            return;
        }
        const auto page_range = ggml_cuda_batch_copy_page_range((uintptr_t) host, size);
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_batch_copy_active_mutex());
            if (ggml_cuda_batch_copy_overlaps_active_locked(page_range)) {
                return;
            }
            unsigned char * dev_begin = nullptr;
            if (ggml_cuda_batch_copy_is_prepinned(host, size, data, sizes, n_tensors, to_host, &dev_begin)) {
                this->host = host;
                this->device = dev_begin;
                this->registered = false;
                return;
            }
            ggml_cuda_batch_copy_active_ranges().push_back(page_range);
            this->active_range = page_range;
            this->tracked = true;
        }
        const cudaError_t err = cudaHostRegister(host, size, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            ggml_cuda_batch_copy_erase_active(this->active_range);
            this->tracked = false;
            GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
            return;
        }
        this->host = host;
        this->registered = true;
        if (cudaHostGetDevicePointer((void **) &device, host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            device = nullptr;
            return;
        }
    }

    ggml_cuda_batch_copy_mapping(const ggml_cuda_batch_copy_mapping &) = delete;
    ggml_cuda_batch_copy_mapping & operator=(const ggml_cuda_batch_copy_mapping &) = delete;

    ~ggml_cuda_batch_copy_mapping() {
        if (registered && host) {
            // Release only the registration acquired by this object.
            CUDA_CHECK(cudaHostUnregister(host));
        }
        if (tracked) {
            ggml_cuda_batch_copy_erase_active(active_range);
        }
    }
};

struct ggml_cuda_batch_copy_cache_slot {
    std::mutex mutex;
    void * device_ptr = nullptr;
    void * host_ptr = nullptr;
    size_t capacity = 0;
    int physical_device = -1;

    ggml_cuda_batch_copy_cache_slot() = default;
    ggml_cuda_batch_copy_cache_slot(const ggml_cuda_batch_copy_cache_slot &) = delete;
    ggml_cuda_batch_copy_cache_slot & operator=(const ggml_cuda_batch_copy_cache_slot &) = delete;

    ~ggml_cuda_batch_copy_cache_slot() {
        // Ignore teardown errors if the CUDA runtime has already unloaded.
        if (physical_device >= 0) {
            const cudaError_t set_err = cudaSetDevice(physical_device);
            if (set_err == cudaErrorCudartUnloading) {
                device_ptr = nullptr;
                host_ptr = nullptr;
                capacity = 0;
                physical_device = -1;
                return;
            }
            if (set_err != cudaSuccess && set_err != cudaErrorInvalidDevice) {
                (void) cudaGetLastError();
            }
        }
        if (device_ptr) {
            const cudaError_t err = cudaFree(device_ptr);
            if (err != cudaSuccess && err != cudaErrorCudartUnloading && err != cudaErrorInvalidDevice) {
                (void) cudaGetLastError();
            }
            device_ptr = nullptr;
        }
        if (host_ptr) {
            const cudaError_t err = cudaFreeHost(host_ptr);
            if (err != cudaSuccess && err != cudaErrorCudartUnloading && err != cudaErrorInvalidDevice) {
                (void) cudaGetLastError();
            }
            host_ptr = nullptr;
        }
        capacity = 0;
        physical_device = -1;
    }
};

static ggml_cuda_batch_copy_cache_slot & ggml_cuda_batch_copy_cache(int device) {
    static std::array<ggml_cuda_batch_copy_cache_slot, GGML_CUDA_MAX_DEVICES> cache;
    return cache[device];
}

static size_t ggml_cuda_batch_copy_next_capacity(size_t required, size_t current, size_t max_bytes) {
    constexpr size_t page_size = 4096;
    const size_t doubled = current <= max_bytes / 2 ? current * 2 : max_bytes;
    const size_t grown = std::min(max_bytes, std::max(required, doubled));
    const size_t aligned = ((grown + page_size - 1) / page_size) * page_size;
    return std::min(max_bytes, aligned);
}

static bool ggml_cuda_batch_copy_ensure_capacity(
        ggml_cuda_batch_copy_cache_slot & slot, int device, size_t bytes, size_t max_bytes) {
    if (bytes <= slot.capacity) {
        return true;
    }
    const size_t new_cap = ggml_cuda_batch_copy_next_capacity(bytes, slot.capacity, max_bytes);
    ggml_cuda_set_device(device);
    void * new_dev = nullptr;
    void * new_host = nullptr;
    const cudaError_t dev_err = cudaMalloc(&new_dev, new_cap);
    const cudaError_t host_err = dev_err == cudaSuccess
        ? cudaHostAlloc(&new_host, new_cap, cudaHostAllocPortable)
        : dev_err;
    if (dev_err != cudaSuccess || host_err != cudaSuccess) {
        (void) cudaGetLastError();
        if (new_dev) {
            (void) cudaFree(new_dev);
            (void) cudaGetLastError();
        }
        if (new_host) {
            (void) cudaFreeHost(new_host);
            (void) cudaGetLastError();
        }
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of batch copy descriptors: %s\n", __func__,
                       new_cap / 1024.0 / 1024.0,
                       cudaGetErrorString(dev_err != cudaSuccess ? dev_err : host_err));
        return false;
    }
    void * old_dev = slot.device_ptr;
    void * old_host = slot.host_ptr;
    slot.device_ptr = new_dev;
    slot.host_ptr = new_host;
    slot.capacity = new_cap;
    slot.physical_device = ggml_cuda_info().devices[device].physical_device;
    if (old_dev) {
        CUDA_CHECK(cudaFree(old_dev));
    }
    if (old_host) {
        CUDA_CHECK(cudaFreeHost(old_host));
    }
    return true;
}
#endif

static bool ggml_cuda_copy_tensor_n(int device, cudaMemcpyKind direction,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    GGML_UNUSED(direction);
    GGML_UNUSED(tensors);
    GGML_UNUSED(data);
    GGML_UNUSED(offsets);
    GGML_UNUSED(sizes);
    GGML_UNUSED(n_tensors);
    return false;
#else
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const bool to_host = direction == cudaMemcpyDeviceToHost;
    // Provisional dispatch values based on experiments.
    constexpr size_t min_batch_reads = 128;
    constexpr size_t max_kernel_read_bytes = 128 * 1024;
    // Collect destination ranges; repeated sources are allowed.
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    ranges.reserve(n_tensors);
    size_t payload_bytes = 0;
    uintptr_t begin = UINTPTR_MAX;
    uintptr_t end = 0;
    // Number of non-empty reads whose size is at most max_kernel_read_bytes.
    size_t n_reads_small = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        const uintptr_t address = (uintptr_t) data[i];
        GGML_ASSERT(address <= UINTPTR_MAX - sizes[i]);
        GGML_ASSERT(payload_bytes <= SIZE_MAX - sizes[i]);
        payload_bytes += sizes[i];
        n_reads_small += sizes[i] <= max_kernel_read_bytes;
        begin = std::min(begin, address);
        end = std::max(end, address + sizes[i]);
        const uintptr_t destination = to_host ? address : (uintptr_t) tensors[i]->data + offsets[i];
        GGML_ASSERT(destination <= UINTPTR_MAX - sizes[i]);
        ranges.emplace_back(destination, destination + sizes[i]);
    }
    if (ranges.empty()) {
        return true;
    }
    // Total number of non-empty reads.
    const size_t n_reads = ranges.size();
    if (n_reads > SIZE_MAX / sizeof(ggml_cuda_batch_copy_descriptor) || n_reads > INT_MAX) {
        return false;
    }
    if (n_reads < 2 || (n_reads < min_batch_reads && n_reads_small == n_reads)) {
        return false;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        // Preserve the ordered copy path when destinations overlap.
        if (ranges[i].first < ranges[i - 1].second) {
            return false;
        }
    }
    // Limit gaps in the CPU span without underflow when sources overlap.
    if (end - begin > payload_bytes && end - begin - payload_bytes > payload_bytes) {
        return false;
    }
    // Register and map the CPU span for direct kernel access.
    ggml_cuda_batch_copy_mapping mapping((void *) begin, end - begin, data, sizes, n_tensors, to_host);
    if (!mapping.host) {
        return false;
    }
    // Reads selected for the kernel; zero means all reads use DMA.
    size_t n_reads_kernel = mapping.device && n_reads_small >= min_batch_reads ? n_reads_small : 0;
    // Hold the per-device descriptor lock until the final stream synchronization.
    constexpr size_t max_batch_descriptors = 128 * 1024;
    constexpr size_t max_descriptor_bytes = max_batch_descriptors * sizeof(ggml_cuda_batch_copy_descriptor);
    const size_t bytes = std::min(n_reads_kernel, max_batch_descriptors) * sizeof(ggml_cuda_batch_copy_descriptor);
    ggml_cuda_batch_copy_cache_slot * cache_slot = nullptr;
    std::unique_lock<std::mutex> cache_lock;
    if (n_reads_kernel) {
        cache_slot = &ggml_cuda_batch_copy_cache(device);
        cache_lock = std::unique_lock<std::mutex>(cache_slot->mutex);
        if (!ggml_cuda_batch_copy_ensure_capacity(*cache_slot, device, bytes, max_descriptor_bytes)) {
            n_reads_kernel = 0;
            cache_lock.unlock();
        }
    }
    if (n_reads_kernel) {
        auto * copies = static_cast<ggml_cuda_batch_copy_descriptor *>(cache_slot->host_ptr);
        auto * device_copies = static_cast<ggml_cuda_batch_copy_descriptor *>(cache_slot->device_ptr);
        const int threads = 256;
        const size_t nsm = ggml_cuda_info().devices[device].nsm;
        size_t i = 0;
        for (size_t first = 0; first < n_reads_kernel; first += max_batch_descriptors) {
            const size_t n_batch = std::min(n_reads_kernel - first, max_batch_descriptors);
            size_t count = 0;
            for (; i < n_tensors && count < n_batch; ++i) {
                if (sizes[i] == 0 || sizes[i] > max_kernel_read_bytes) {
                    continue;
                }
                auto * host = mapping.device + ((uintptr_t) data[i] - begin);
                auto * tensor = (unsigned char *) tensors[i]->data + offsets[i];
                copies[count++] = {to_host ? tensor : host, to_host ? host : tensor, sizes[i]};
            }
            const size_t blocks_per_copy = std::min<size_t>(UINT16_MAX, std::max<size_t>(1, (nsm + n_batch - 1) / n_batch));
            const dim3 blocks((unsigned int) n_batch, (unsigned int) blocks_per_copy);
            // Stream ordering keeps each kernel ahead of the next descriptor overwrite.
            CUDA_CHECK(cudaMemcpyAsync(device_copies, copies, n_batch * sizeof(copies[0]), cudaMemcpyHostToDevice, cudaStreamPerThread));
            ggml_cuda_batch_copy_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(device_copies, n_batch);
            CUDA_CHECK(cudaGetLastError());
            if (first + n_batch < n_reads_kernel) {
                // Wait before refilling the pinned host descriptor buffer.
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            }
        }
    }
    // Keep the CPU span pinned for DMA too; overlapping destinations already declined above.
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] && (!n_reads_kernel || sizes[i] > max_kernel_read_bytes)) {
            void * host = const_cast<void *>(data[i]);
            void * tensor = (char *) tensors[i]->data + offsets[i];
            CUDA_CHECK(cudaMemcpyAsync(to_host ? host : tensor, to_host ? tensor : host, sizes[i], direction, cudaStreamPerThread));
        }
    }
    // Wait for transfers before releasing the CPU mapping and descriptor buffers.
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
#endif
}

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyDeviceToHost, tensors, data, offsets, sizes, n_tensors);
}

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyHostToDevice, tensors, data, offsets, sizes, n_tensors);
}
