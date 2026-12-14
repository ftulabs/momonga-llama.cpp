#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

struct ggml_cuda_norm_direct_cb {
    void * user = nullptr;
    bool (*prepare)(void * user, const ggml_tensor * mul_tensor, half * & out_f16, void * & out_q8_1) = nullptr;
    void (*reset)(void * user) = nullptr;
};

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(
    ggml_backend_cuda_context *     cuda_ctx,
    ggml_cgraph *                   cgraph,
    int                             i,
    const ggml_cuda_norm_direct_cb * direct_cb = nullptr,
    bool *                          out_populated_src1_cache = nullptr);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] reserve the converted copy of producer outputs read by quantized matmuls (called from graph_optimize)
void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] the rows of src1 as type, written by its producer in this evaluation, or nullptr
const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type);
