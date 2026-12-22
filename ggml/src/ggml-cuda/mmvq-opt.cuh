#pragma once

#include <algorithm>
#include <cstdint>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ void mmvq_opt_store_dst(
        void * dst, const ggml_type type_dst, const size_t idx, const float val) {
    switch (type_dst) {
        case GGML_TYPE_F32:
            ((float *) dst)[idx] = val;
            break;
        case GGML_TYPE_BF16:
            ((nv_bfloat16 *) dst)[idx] = ggml_cuda_cast<nv_bfloat16>(val);
            break;
        default:
            __trap();
    }
}

template <bool is_nvfp4, bool has_fusion>
static __device__ __forceinline__ float mmvq_opt_apply_epilogue(
        float sum, float sum_gate, const ggml_cuda_mm_fusion_args_device & fusion,
        const bool has_ids, const uint32_t sample_dst, const uint32_t channel_dst,
        const uint32_t channel_x, const uint32_t col, const uint32_t row,
        const uint32_t stride_col_dst, const uint32_t stride_channel_dst, const uint32_t stride_sample_dst) {
    float result = sum;
    if constexpr (has_fusion) {
        const size_t bias_idx = has_ids
            ? (size_t) channel_x * stride_channel_dst + row
            : (size_t) sample_dst * stride_sample_dst + (size_t) channel_dst * stride_channel_dst + (size_t) col * stride_col_dst + row;

        if constexpr (is_nvfp4) {
            if (fusion.x_scale != nullptr) {
                const float * x_scale = (const float *) fusion.x_scale;
                result *= x_scale[has_ids ? channel_x : 0];
            }
        }
        if (fusion.x_bias != nullptr) {
            if (fusion.x_bias_type == GGML_TYPE_BF16) {
                result += ggml_cuda_cast<float>(((const nv_bfloat16 *) fusion.x_bias)[bias_idx]);
            } else {
                result += ((const float *) fusion.x_bias)[bias_idx];
            }
        }
        if (fusion.gate != nullptr) {
            float gate_value = sum_gate;
            if constexpr (is_nvfp4) {
                if (fusion.gate_scale != nullptr) {
                    const float * gate_scale = (const float *) fusion.gate_scale;
                    gate_value *= gate_scale[has_ids ? channel_x : 0];
                }
            }
            if (fusion.gate_bias != nullptr) {
                const float * gate_bias = (const float *) fusion.gate_bias;
                gate_value += gate_bias[bias_idx];
            }
            result = ggml_cuda_op_glu_single(fusion.glu_op, gate_value, result, fusion.glu_limit);
        }
    } else {
        GGML_UNUSED_VARS(sum_gate, fusion, has_ids, sample_dst, channel_dst, channel_x, col, row, stride_col_dst, stride_channel_dst, stride_sample_dst);
    }
    return result;
}

// Pack multiple output rows into one warp when K fits in a sub-warp.
template <ggml_type type, int subw, bool has_fusion>
__launch_bounds__(MMVQ_MAX_BATCH_SIZE * ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mmvq_subwarp_k(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr,
        const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr, const ggml_type type_dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t ncols_dst,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t nchannels_dst, const uint3 nchannels_y, const uint3 channel_ratio,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    constexpr ggml_cuda_mmvq_config config = ggml_cuda_mmvq_get_config(type, 1, GGML_CUDA_MMVQ_K_DEFAULT);
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int qi        = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr       = config.vdr;
    constexpr int tpb       = qi / vdr;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    static_assert(subw >= 2 && subw <= warp_size && (subw & (subw - 1)) == 0, "invalid subw");
    if constexpr (config.type == GGML_TYPE_COUNT || subw < tpb || subw % tpb != 0) {
        NO_DEVICE_CODE;
        GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, type_dst, ncols_x, nrows_x, ncols_dst,
            stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, nchannels_y, channel_ratio,
            stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
            stride_sample_y, stride_sample_dst, ids_stride, qk, qi, vdr);
        return;
    } else {
        const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
        const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
        const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
        void          * GGML_CUDA_RESTRICT dst = dst_ptr;

        constexpr int rows_per_warp = warp_size / subw;
        constexpr ggml_cuda_mmvq_vec_dot_t vec_dot_q_cuda = config.get_vec_dot();
        static_assert(config.type == GGML_TYPE_COUNT || vec_dot_q_cuda != nullptr, "unsupported vdr");

        const uint32_t col            = ncols_dst == 1 ? 0 : threadIdx.y;
        const uint32_t warp_id        = ncols_dst == 1 ? threadIdx.y : 0;
        const uint32_t nwarps_m_block = ncols_dst == 1 ? blockDim.y : 1;
        if (col >= ncols_dst) {
            return;
        }

        const int      lane     = threadIdx.x;
        const int      sub_id   = lane / subw;
        const int      sub_lane = lane % subw;
        const uint32_t row      = (blockIdx.x * nwarps_m_block + warp_id) * rows_per_warp + sub_id;

        const bool     shared_expert = has_fusion && fusion.shared_up != nullptr && blockIdx.y == nchannels_dst;
        const uint32_t channel_dst   = shared_expert ? 0 : blockIdx.y;
        const uint32_t sample_dst    = blockIdx.z;

        bool         use_gate = false;
        const void * vgate    = nullptr;
        if constexpr (has_fusion) {
            if (shared_expert) {
                vx             = fusion.shared_up;
                dst            = fusion.shared_dst;
                stride_col_dst = fusion.shared_stride_col_dst;
            }
            use_gate = fusion.gate != nullptr;
            vgate    = shared_expert ? fusion.shared_gate : fusion.gate;
        }

        ggml_cuda_pdl_sync();

        const bool has_ids = ids != nullptr;
        int32_t  raw_id    = 0;
        uint32_t channel_x = 0;
        uint32_t channel_y = 0;
        uint32_t sample_x  = 0;
        uint32_t sample_y  = 0;

        if (has_ids) {
            raw_id    = shared_expert ? 0 : ids[channel_dst + col * ids_stride];
            channel_x = raw_id >= 0 ? (uint32_t) raw_id : 0;
            channel_y = fastmodulo(channel_dst, nchannels_y);
        } else {
            channel_x = fastdiv(channel_dst, channel_ratio);
            channel_y = channel_dst;
            sample_x  = fastdiv(sample_dst, sample_ratio);
            sample_y  = sample_dst;
        }

        const int blocks_per_row_x = ncols_x / qk;
        const int kqs              = vdr * (sub_lane % tpb);

        float sum      = 0.0f;
        float sum_gate = 0.0f;

        if (row < nrows_x && raw_id >= 0) {
            const block_q8_1 * y = ((const block_q8_1 *) vy) + (size_t) sample_y * stride_sample_y + (size_t) channel_y * stride_channel_y + (size_t) col * stride_col_y;
            const int kbx_offset = sample_x * stride_sample_x + channel_x * stride_channel_x + row * stride_row_x;

            for (int kbx = sub_lane / tpb; kbx < blocks_per_row_x; kbx += subw / tpb) {
                const int kby = kbx * (qk / QK8_1);
                sum += vec_dot_q_cuda(vx, &y[kby], kbx_offset + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sum_gate += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + kbx, kqs);
                    }
                }
            }
        }

        ggml_cuda_pdl_lc();

        // All warp lanes must participate in sub-warp shuffle reduction.
        sum = warp_reduce_sum<subw, subw == warp_size>(sum);
        if constexpr (has_fusion) {
            if (use_gate) {
                sum_gate = warp_reduce_sum<subw, subw == warp_size>(sum_gate);
            }
        }

        if (sub_lane == 0 && row < nrows_x) {
            const float result = raw_id < 0 ? 0.0f : mmvq_opt_apply_epilogue<type == GGML_TYPE_NVFP4, has_fusion>(
                sum, sum_gate, fusion, has_ids, sample_dst, channel_dst, channel_x, col, row,
                stride_col_dst, stride_channel_dst, stride_sample_dst);
            const size_t dst_idx = (size_t) sample_dst * stride_sample_dst + (size_t) channel_dst * stride_channel_dst + (size_t) col * stride_col_dst + row;
            mmvq_opt_store_dst(dst, type_dst, dst_idx, result);
        }

        if constexpr (!has_fusion) {
            GGML_UNUSED_VARS(use_gate, vgate, sum_gate);
        }
    }
}

template <ggml_type type, int subw>
static void mmvq_subwarp_k_launch(
        const void * vx, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device & fusion, void * dst, const ggml_type type_dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t ncols_dst,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t nchannels_dst, const uint3 nchannels_y_fd, const uint3 channel_ratio_fd,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nsamples_dst, const uint3 sample_ratio_fd,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const int tpb, const int warp_size, const int nsm, cudaStream_t stream) {
    static_assert(subw >= 2 && subw <= WARP_SIZE && (subw & (subw - 1)) == 0, "invalid subw");
    if (subw >= tpb && subw <= warp_size) {
        const int      rows_per_warp = warp_size / subw;
        const int64_t  nwarps_m      = ((int64_t) nrows_x + rows_per_warp - 1) / rows_per_warp;
        const uint32_t grid_y        = nchannels_dst + (fusion.shared_up != nullptr);
        const int64_t  total_warps   = nwarps_m * grid_y * nsamples_dst;
        uint32_t       nwarps_block  = 1;
        // Pack multiple warps per block along row at ncols_dst == 1 to avoid the 1-warp/block SM occupancy cap.
        if (ncols_dst == 1) {
            if (nwarps_m >= 4 && total_warps >= 4 * (int64_t) nsm) {
                nwarps_block = 4;
            } else if (nwarps_m >= 2 && total_warps >= 2 * (int64_t) nsm) {
                nwarps_block = 2;
            }
        }
        const uint32_t grid_x = (uint32_t) ((nwarps_m + nwarps_block - 1) / nwarps_block);
        const dim3     block_nums(grid_x, grid_y, nsamples_dst);
        const dim3     block_dims(warp_size, ncols_dst == 1 ? nwarps_block : ncols_dst, 1);
        const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);

        const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                fusion.x_scale != nullptr || fusion.gate_scale != nullptr || fusion.shared_up != nullptr;
        if (has_fusion) {
            ggml_cuda_kernel_launch(mmvq_subwarp_k<type, subw, true>, launch_params,
                vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_dst, nchannels_y_fd, channel_ratio_fd,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
        } else {
            ggml_cuda_kernel_launch(mmvq_subwarp_k<type, subw, false>, launch_params,
                vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_dst, nchannels_y_fd, channel_ratio_fd,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
        }
    } else {
        GGML_UNUSED_VARS(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst,
            stride_row_x, stride_col_y, stride_col_dst,
            nchannels_dst, nchannels_y_fd, channel_ratio_fd,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
            ids_stride, warp_size, nsm, stream);
        GGML_ABORT("unreachable subw");
    }
}

template <ggml_type type, int c_rpb>
__launch_bounds__(MMVQ_MAX_BATCH_SIZE * ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mmvq_split_k_part(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, float * tmp_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t ncols_dst,
        const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t nchannels_dst, const uint3 nchannels_y, const uint3 channel_ratio,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t nsamples_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y,
        const uint32_t ids_stride, const int iters_per_split) {
    constexpr ggml_cuda_mmvq_config config = ggml_cuda_mmvq_get_config(type, 1, GGML_CUDA_MMVQ_K_DEFAULT);
    constexpr int qk                 = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                 = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                = config.vdr;
    constexpr int tpb                = qi / vdr;
    constexpr int warp_size          = ggml_cuda_get_physical_warp_size();

    if constexpr (config.type == GGML_TYPE_COUNT || tpb > warp_size) {
        NO_DEVICE_CODE;
        GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, tmp_ptr, ncols_x, nrows_x, ncols_dst,
            stride_row_x, stride_col_y, nchannels_dst, nchannels_y, channel_ratio,
            stride_channel_x, stride_channel_y, nsamples_dst, sample_ratio, stride_sample_x,
            stride_sample_y, ids_stride, iters_per_split, qk, qi, vdr);
        return;
    } else {
        const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
        const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
        const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
        float         * GGML_CUDA_RESTRICT tmp = tmp_ptr;

        constexpr int blocks_per_iter_1w = warp_size / tpb;

        constexpr ggml_cuda_mmvq_vec_dot_t vec_dot_q_cuda = config.get_vec_dot();
        static_assert(config.type == GGML_TYPE_COUNT || vec_dot_q_cuda != nullptr, "unsupported vdr");

        const uint32_t col = threadIdx.y;
        if (col >= ncols_dst) {
            return;
        }

        const int      lane        = threadIdx.x;
        const uint32_t row0        = c_rpb * blockIdx.x;
        const uint32_t channel_dst = blockIdx.y;
        const uint32_t split_idx   = blockIdx.z / nsamples_dst;
        const uint32_t sample_dst  = blockIdx.z % nsamples_dst;

        ggml_cuda_pdl_sync();

        const bool has_ids = ids != nullptr;
        int32_t  raw_id    = 0;
        uint32_t channel_x = 0;
        uint32_t channel_y = 0;
        uint32_t sample_x  = 0;
        uint32_t sample_y  = 0;

        if (has_ids) {
            raw_id    = ids[channel_dst + col * ids_stride];
            channel_x = raw_id >= 0 ? (uint32_t) raw_id : 0;
            channel_y = fastmodulo(channel_dst, nchannels_y);
        } else {
            channel_x = fastdiv(channel_dst, channel_ratio);
            channel_y = channel_dst;
            sample_x  = fastdiv(sample_dst, sample_ratio);
            sample_y  = sample_dst;
        }

        const int blocks_per_row_x = ncols_x / qk;
        const int kbx_start        = split_idx * iters_per_split * blocks_per_iter_1w;
        const int kbx_end          = min(blocks_per_row_x, kbx_start + iters_per_split * blocks_per_iter_1w);
        const int kqs              = vdr * (lane % tpb);

        float acc[c_rpb] = {0.0f};

        if (raw_id >= 0) {
            const block_q8_1 * y = ((const block_q8_1 *) vy) + (size_t) sample_y * stride_sample_y + (size_t) channel_y * stride_channel_y + (size_t) col * stride_col_y;
            const int kbx_offset = sample_x * stride_sample_x + channel_x * stride_channel_x + row0 * stride_row_x;

            for (int kbx = kbx_start + lane / tpb; kbx < kbx_end; kbx += blocks_per_iter_1w) {
                const int kby = kbx * (qk / QK8_1);
#pragma unroll
                for (int i = 0; i < c_rpb; ++i) {
                    if (i == 0 || row0 + i < nrows_x) {
                        acc[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
                    }
                }
            }
        }

        ggml_cuda_pdl_lc();

#pragma unroll
        for (int i = 0; i < c_rpb; ++i) {
            acc[i] = warp_reduce_sum<warp_size, true>(acc[i]);
        }

        if (lane == 0) {
            float * tmp_col = tmp + ((((size_t) split_idx * nsamples_dst + sample_dst) * nchannels_dst + channel_dst) * ncols_dst + col) * nrows_x + row0;
#pragma unroll
            for (int i = 0; i < c_rpb; ++i) {
                if (i == 0 || row0 + i < nrows_x) {
                    tmp_col[i] = acc[i];
                }
            }
        }
    }
}

// Sum split-K partial results in fixed split order so output is bit-identical across runs.
template <bool is_nvfp4, bool has_fusion>
__launch_bounds__(256, 1)
static __global__ void mmvq_split_k_reduce(
        const float * tmp_ptr, const int32_t * ids_ptr,
        const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr, const ggml_type type_dst,
        const uint32_t total_out, const int split_k,
        const uint32_t nrows_x, const uint32_t ncols_dst, const uint32_t nchannels_dst,
        const uint32_t stride_col_dst, const uint32_t stride_channel_dst, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const float   * GGML_CUDA_RESTRICT tmp = tmp_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr;

    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();

    if (idx >= total_out) {
        return;
    }

    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        sum += tmp[(size_t) s * total_out + idx];
    }

    uint32_t rem = idx;
    const uint32_t row = rem % nrows_x;
    rem /= nrows_x;
    const uint32_t col = rem % ncols_dst;
    rem /= ncols_dst;
    const uint32_t channel_dst = rem % nchannels_dst;
    const uint32_t sample_dst  = rem / nchannels_dst;

    float result = sum;
    if constexpr (has_fusion) {
        const bool has_ids = ids != nullptr;
        const int32_t raw_id = has_ids ? ids[channel_dst + col * ids_stride] : 0;
        if (raw_id < 0) {
            result = 0.0f;
        } else {
            result = mmvq_opt_apply_epilogue<is_nvfp4, true>(
                sum, 0.0f, fusion, has_ids, sample_dst, channel_dst, (uint32_t) raw_id, col, row,
                stride_col_dst, stride_channel_dst, stride_sample_dst);
        }
    } else {
        GGML_UNUSED_VARS(ids, fusion, ids_stride);
    }

    ggml_cuda_pdl_lc();

    const size_t dst_idx = (size_t) sample_dst * stride_sample_dst + (size_t) channel_dst * stride_channel_dst + (size_t) col * stride_col_dst + row;
    mmvq_opt_store_dst(dst, type_dst, dst_idx, result);
}

template <ggml_type type>
static bool mmvq_try_launch_opt(
        ggml_cuda_pool * pool,
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        void * dst, const ggml_type type_dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const uint3 nchannels_y_fd, const uint3 channel_ratio_fd,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const uint3 sample_ratio_fd,
        const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, const int device, const int cc,
        cudaStream_t stream) {
    GGML_UNUSED_VARS(nchannels_x, nchannels_y, nsamples_x);

    if (type_dst != GGML_TYPE_F32 && type_dst != GGML_TYPE_BF16) {
        return false;
    }
    if (fusion.x_bias != nullptr && fusion.x_bias_type != GGML_TYPE_F32 && fusion.x_bias_type != GGML_TYPE_BF16) {
        return false;
    }

    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != WARP_SIZE) {
        return false;
    }
    if (ncols_dst < 1 || ncols_dst > MMVQ_MAX_BATCH_SIZE || nrows_x < 1 || nchannels_dst < 1 || nsamples_dst < 1) {
        return false;
    }
    if (ids != nullptr && nsamples_dst > 1) {
        return false;
    }

    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;

    const ggml_cuda_mmvq_config config_vdr = ggml_cuda_mmvq_get_config(type, 1, GGML_CUDA_MMVQ_K_DEFAULT, cc);
    if (config_vdr.type == GGML_TYPE_COUNT) {
        return false;
    }
    const int vdr = config_vdr.vdr;
    const int tpb = qi / vdr;

    const int blocks_per_row_x = ncols_x / qk;
    if (blocks_per_row_x < 1) {
        return false;
    }

    const int nsm = ggml_cuda_info().devices[device].nsm;

    // Small-K path: sub-warp row packing (and 1-warp zero-shmem fast path at subw == WARP_SIZE).
    if (tpb <= warp_size) {
        const int max_subw = (ids != nullptr && ncols_dst > 1) ? WARP_SIZE / 2 : WARP_SIZE;
        if (blocks_per_row_x * tpb <= max_subw &&
            nchannels_dst + (fusion.shared_up != nullptr) <= 65535 &&
            nsamples_dst <= 65535) {
            const int needed = std::max(2, std::max(tpb, blocks_per_row_x * tpb));
            int subw = 2;
            while (subw < needed) {
                subw *= 2;
            }
            switch (subw) {
                case 2:
                    mmvq_subwarp_k_launch<type, 2>(
                        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst,
                        stride_row_x, stride_col_y, stride_col_dst,
                        nchannels_dst, nchannels_y_fd, channel_ratio_fd,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                        ids_stride, tpb, warp_size, nsm, stream);
                    return true;
                case 4:
                    mmvq_subwarp_k_launch<type, 4>(
                        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst,
                        stride_row_x, stride_col_y, stride_col_dst,
                        nchannels_dst, nchannels_y_fd, channel_ratio_fd,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                        ids_stride, tpb, warp_size, nsm, stream);
                    return true;
                case 8:
                    mmvq_subwarp_k_launch<type, 8>(
                        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst,
                        stride_row_x, stride_col_y, stride_col_dst,
                        nchannels_dst, nchannels_y_fd, channel_ratio_fd,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                        ids_stride, tpb, warp_size, nsm, stream);
                    return true;
                case 16:
                    mmvq_subwarp_k_launch<type, 16>(
                        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst,
                        stride_row_x, stride_col_y, stride_col_dst,
                        nchannels_dst, nchannels_y_fd, channel_ratio_fd,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                        ids_stride, tpb, warp_size, nsm, stream);
                    return true;
                case 32:
                    mmvq_subwarp_k_launch<type, 32>(
                        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst,
                        stride_row_x, stride_col_y, stride_col_dst,
                        nchannels_dst, nchannels_y_fd, channel_ratio_fd,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                        ids_stride, tpb, warp_size, nsm, stream);
                    return true;
                default:
                    break;
            }
        }
    }

    // Narrow-M path: deterministic Split-K across SMs (linear epilogue only).
    if (pool == nullptr || fusion.gate != nullptr || fusion.shared_up != nullptr ||
        fusion.gate_bias != nullptr || fusion.gate_scale != nullptr) {
        return false;
    }

    const int blocks_per_iter_1w = warp_size / tpb;
    if (blocks_per_iter_1w < 1 || blocks_per_row_x < 2 * blocks_per_iter_1w) {
        return false;
    }

    const ggml_cuda_mmvq_k_mode k_mode = ncols_dst == 1 ? ggml_cuda_mmvq_get_k_mode<type>(cc, ncols_x, ids != nullptr) : GGML_CUDA_MMVQ_K_DEFAULT;
    const ggml_cuda_mmvq_config config_orig = ids != nullptr ? ggml_cuda_mmvq_get_config_moe(type, ncols_dst, k_mode, cc) : ggml_cuda_mmvq_get_config(type, ncols_dst, k_mode, cc);
    if (config_orig.type == GGML_TYPE_COUNT || config_orig.nthreads % warp_size != 0) {
        return false;
    }
    const int nwarps_orig = config_orig.nthreads / warp_size;
    const int rpb_orig    = (ids != nullptr && ncols_dst > 1) ? 2 : config_orig.I;
    const int64_t nblocks_orig = (((int64_t) nrows_x + rpb_orig - 1) / rpb_orig) * nchannels_dst * nsamples_dst;
    if (nblocks_orig > nsm / 2) {
        return false;
    }

    const int     rpb_sk    = ncols_dst == 1 ? 1 : 2;
    const int64_t nblocks_m = ((int64_t) nrows_x + rpb_sk - 1) / rpb_sk;
    const int64_t base_grid = nblocks_m * nchannels_dst * nsamples_dst;
    if (base_grid >= 2 * nsm || nchannels_dst > 65535) {
        return false;
    }

    const int max_splits_k  = blocks_per_row_x / blocks_per_iter_1w;
    const int target_splits = (2 * nsm + (int) base_grid - 1) / (int) base_grid;
    int       split_k       = std::min(16, std::min(max_splits_k, target_splits));
    if (split_k < 2) {
        return false;
    }

    const int iters_total     = (blocks_per_row_x + blocks_per_iter_1w - 1) / blocks_per_iter_1w;
    const int iters_per_split = (iters_total + split_k - 1) / split_k;
    split_k                   = (iters_total + iters_per_split - 1) / iters_per_split;
    if (split_k < 2 || split_k < nwarps_orig ||
        base_grid * split_k * ncols_dst <= nblocks_orig * nwarps_orig ||
        (int64_t) split_k * nsamples_dst > 65535) {
        return false;
    }

    const int64_t total_out = (int64_t) nsamples_dst * nchannels_dst * ncols_dst * nrows_x;
    if (total_out <= 0 || total_out > INT32_MAX) {
        return false;
    }

    ggml_cuda_pool_alloc<float> tmp(*pool, (size_t) split_k * (size_t) total_out);

    const dim3 part_grid((uint32_t) nblocks_m, (uint32_t) nchannels_dst, (uint32_t) (split_k * nsamples_dst));
    const dim3 part_block(warp_size, ncols_dst, 1);
    const ggml_cuda_kernel_launch_params part_params(part_grid, part_block, 0, stream);

    if (rpb_sk == 1) {
        ggml_cuda_kernel_launch(mmvq_split_k_part<type, 1>, part_params,
            vx, vy, ids, tmp.get(), ncols_x, nrows_x, ncols_dst,
            stride_row_x, stride_col_y,
            nchannels_dst, nchannels_y_fd, channel_ratio_fd,
            stride_channel_x, stride_channel_y,
            nsamples_dst, sample_ratio_fd,
            stride_sample_x, stride_sample_y,
            ids_stride, iters_per_split);
    } else {
        ggml_cuda_kernel_launch(mmvq_split_k_part<type, 2>, part_params,
            vx, vy, ids, tmp.get(), ncols_x, nrows_x, ncols_dst,
            stride_row_x, stride_col_y,
            nchannels_dst, nchannels_y_fd, channel_ratio_fd,
            stride_channel_x, stride_channel_y,
            nsamples_dst, sample_ratio_fd,
            stride_sample_x, stride_sample_y,
            ids_stride, iters_per_split);
    }

    constexpr int reduce_block_size = 256;
    const dim3 reduce_grid((uint32_t) ((total_out + reduce_block_size - 1) / reduce_block_size), 1, 1);
    const dim3 reduce_block(reduce_block_size, 1, 1);
    const ggml_cuda_kernel_launch_params reduce_params(reduce_grid, reduce_block, 0, stream);

    constexpr bool is_nvfp4   = type == GGML_TYPE_NVFP4;
    const bool     has_fusion = fusion.x_bias != nullptr || (is_nvfp4 && fusion.x_scale != nullptr);
    if (has_fusion) {
        ggml_cuda_kernel_launch(mmvq_split_k_reduce<is_nvfp4, true>, reduce_params,
            tmp.get(), ids, fusion, dst, type_dst, (uint32_t) total_out, split_k,
            nrows_x, ncols_dst, nchannels_dst,
            stride_col_dst, stride_channel_dst, stride_sample_dst, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mmvq_split_k_reduce<false, false>, reduce_params,
            tmp.get(), ids, fusion, dst, type_dst, (uint32_t) total_out, split_k,
            nrows_x, ncols_dst, nchannels_dst,
            stride_col_dst, stride_channel_dst, stride_sample_dst, ids_stride);
    }

    return true;
}

#else

template <ggml_type type>
static bool mmvq_try_launch_opt(
        ggml_cuda_pool * pool,
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        void * dst, const ggml_type type_dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const uint3 nchannels_y_fd, const uint3 channel_ratio_fd,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const uint3 sample_ratio_fd,
        const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, const int device, const int cc,
        cudaStream_t stream) {
    GGML_UNUSED_VARS(pool, vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst,
        stride_row_x, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, nchannels_y_fd, channel_ratio_fd,
        stride_channel_x, stride_channel_y, stride_channel_dst,
        nsamples_x, nsamples_dst, sample_ratio_fd,
        stride_sample_x, stride_sample_y, stride_sample_dst,
        ids_stride, device, cc, stream);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
