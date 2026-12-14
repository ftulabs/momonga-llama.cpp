#pragma once

struct ggml_tensor;
struct ggml_backend_cuda_context;

bool ggml_cuda_should_use_volta_wmma_moe(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);
void ggml_cuda_mul_mat_id_volta_wmma(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
