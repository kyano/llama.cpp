#pragma once

#include "common-context.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

// quantize register-cached float4 values into q8_1 scratch rows and zero padding blocks
template <typename T, int block_size, int vpt>
static __device__ __forceinline__ void rms_norm_store_q8_1(
        block_q8_1 * q8c, const float4 (&vals)[vpt], const int ncols, const int ncols4, const int tid) {
    static_assert(block_size % 8 == 0, "q8_1 output needs 8 lanes per block");

    // one q8_1 block = 8 float4 on 8 consecutive lanes; ncols4 % 8 == 0, so a group agrees on i < ncols4
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int  i     = tid + k*block_size;
        const bool valid = i < ncols4;

        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            // quantize the value after the cast to T
            v = make_float4(ggml_cuda_cast<float>(ggml_cuda_cast<T>(vals[k].x)), ggml_cuda_cast<float>(ggml_cuda_cast<T>(vals[k].y)),
                            ggml_cuda_cast<float>(ggml_cuda_cast<T>(vals[k].z)), ggml_cuda_cast<float>(ggml_cuda_cast<T>(vals[k].w)));
        }

        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = warp_reduce_max<8>(amax);

        const float d = amax / 127.0f;
        const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
        const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
        const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
        const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

        const int sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

        if (valid) {
            block_q8_1 * b = q8c + i/8;
            char4 qv;
            qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
            ((char4 *) b->qs)[i % 8] = qv;
            if (i % 8 == 0) {
                b->ds = make_half2(d, d * sum);
            }
        }
    }

    // zero padding blocks, as quantize_q8_1 writes them
    for (int ib = ncols/QK8_1 + tid; ib < GGML_PAD(ncols, MATRIX_ROW_PADDING)/QK8_1; ib += block_size) {
        block_q8_1 * b = q8c + ib;
#pragma unroll
        for (int j = 0; j < QK8_1/4; ++j) {
            ((int *) b->qs)[j] = 0;
        }
        b->ds = make_half2(0.0f, 0.0f);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_add_rms_norm_fused(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               add_tensor,
                                     ggml_tensor *               norm_tensor,
                                     ggml_tensor *               mul_tensor);

void ggml_cuda_op_rms_norm_mul_add_rms_norm_mul(ggml_backend_cuda_context & ctx,
                                                ggml_tensor *               norm1_tensor,
                                                ggml_tensor *               mul1_tensor,
                                                ggml_tensor *               add_tensor,
                                                ggml_tensor *               norm2_tensor,
                                                ggml_tensor *               mul2_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
