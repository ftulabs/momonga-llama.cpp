#pragma once

struct ggml_tensor;
struct ggml_backend_cuda_context;

bool ggml_cuda_should_use_volta_wmma_moe(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);
void ggml_cuda_mul_mat_id_volta_wmma(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_should_fuse_volta_wmma_moe_glu(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int cc);
void ggml_cuda_mul_mat_id_volta_wmma_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_gate, const ggml_tensor * w_up,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * glu);

void ggml_cuda_moe_grouped_reset_cache(int device);
bool ggml_cuda_should_use_moe_grouped(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);
void ggml_cuda_mul_mat_vec_q_moe_grouped(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const char * prequantized_y);
bool ggml_cuda_should_use_moe_grouped_glu(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu);
void ggml_cuda_mul_mat_vec_q_moe_grouped_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_gate, const ggml_tensor * w_up,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * glu);
