#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);

// Volta FP16 pipeline helpers for qwen4exp build_hc_mix (Phase 3B)
void ggml_cuda_dsv4_hc_gemm_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w,
        const half * x_f16,
        int64_t n_tokens,
        void * dst,
        bool out_is_f16,
        float alpha_val,
        bool is_hc_up);

bool ggml_cuda_op_dsv4_hc_mix_f16_pipeline(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * rms_norm,
        ggml_tensor * norm_mul,
        const ggml_tensor * w_down_inject,
        ggml_tensor * scale_node,
        const ggml_tensor * w_up,
        ggml_tensor * mixed,
        half * mixed_f16);
