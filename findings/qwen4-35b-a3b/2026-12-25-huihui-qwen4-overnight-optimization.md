# Huihui-Qwen4-35B-A3B Overnight Optimization (2026-12-25)

Local engineering record for optimizing **Huihui-Qwen4-35B-A3B-abliterated** (`UD-Q4_K_M`, 2 shards, 35.174 GB, `qwen4exp`: 40 layers = 30 GDN + 10 QSA sparse attention + 1 NextN MTP `blk.40`, 256 experts / 8 active, `d=2048`, `ffn=512`, `vocab=248,320`, lazy `IQ4_NL` PLE table) with F16 vision projector (`mmproj-Qwen4-35B-A3B-F16.gguf`) and DFlash2 drafter (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` + `draft-vocab-qwen4-64k.json`) on NVIDIA Jetson AGX Xavier (`sm_72`, CUDA 11.4, 8 SMs @ 1,377 MHz = 11.28 TFLOPS FP16 TC, 109.7-112 GB/s LPDDR4x, 96 KB SMEM / 64 KB regs per SM, 512 KB L2, 30,991 MiB unified memory, 8-core Carmel, `MAXN`).

All experiments used bare-compute prefill (**NO TokenGate**), `NPRED=400`, `temperature=0.25`, `cache_prompt=false` for prefill/TTFT, and live Vision (`ok=True reply='Red'`) verification. All commits are local to the fork (`ftulabs/momonga-llama.cpp`, 13 commits ahead of `origin/master` `76677d7a`, not pushed).

---

## 1. Headline Results: Baseline (`76677d7a`) vs Final HEAD (`90fe32bd`)

Winning runtime configuration (`runbest/run-huihui-qwen4-35b-a3b.sh`):
- Env: `GGML_CUDA_MOE_GROUPED=1 GGML_CUDA_MOE_GROUPED_GLU=1 LLAMA_QWEN4_PLE_FAST=1 LLAMA_SCHED_PER_SIZE=1` (with `GGML_CUDA_DISABLE_GRAPHS` unset)
- Flags: `-c 16384 -fa on -ngl 99 -ncmoe 0 -t 4 -tb 4 -ctk f16 -ctv f16 -ub 2048 -b 2048 --poll 50 --parallel 1 --cache-ram 0 --backend-sampling --load-mode none --spec-type draft-dflash2 -md Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf --spec-draft-ngl 99 --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0.15 --spec-draft-n-ubatch 256 --spec-draft-vocab draft-vocab-qwen4-64k.json`
- Built-in defaults added in `90fe32bd` / `6d99bfae` / `b81dc9c5`: `GGML_CUDA_VOLTA_WMMA_MOE=1`, `GGML_CUDA_VOLTA_WMMA_EXP_ALIGN=1`, `GGML_CUDA_VOLTA_WMMA_Q6K=1`, `GGML_CUDA_VOLTA_WMMA_IQ4XS=1`, `GGML_CUDA_VOLTA_WMMA_GLU=1`, `GGML_CUDA_FUSE_HC_MIX=1`, `GGML_CUDA_FUSE_NORM_GATED=1`, `GGML_CUDA_VOLTA_CUBLAS_ALGOS=1`, `LLAMA_QWEN4_QSA_NGROUP=4`.

### Decode (`NPRED=400`, `T=0.25`, 6 GK/CW prompts)

| Metric | Baseline Plain (`76677d7a`) | Baseline `df2_n2` (`76677d7a`) | Baseline `df2_n3` (`76677d7a`) | Stage 4 `s4f_n3_p0.15_sps1` (`d85d7069`) | Final HEAD (`90fe32bd`) | Delta vs Baseline `df2_n2` / `df2_n3` |
|---|---|---|---|---|---|---|
| Seeded `ALL(6)` (`seed=1234`) | 21.59 | 27.31 | 26.33 | 31.01 | **31.46 tok/s** | **+15.2%** / **+19.5%** |
| Seeded `GK(4)` / `CW(2)` | 21.58 / 21.62 | 27.65 / 26.63 | 26.46 / 26.05 | 31.55 / 29.94 | **31.85 / 30.69 tok/s** | +15.2% / +15.2% |
| Unseeded 3-rep `ALL(6)` (`seed=-1`) | n/a | 28.21 | n/a | 30.64 | **30.05 tok/s** | **+6.5%** |
| Unseeded 3-rep `GK(4)` / `CW(2)` | n/a | 28.63 / 27.36 | n/a | 31.73 / 28.47 | **30.72 / 28.73 tok/s** | +7.3% / +5.0% |
| Verify step time (`n_max=3`) | 46.2 ms (`M=1`) | 72.3-73.0 ms (`M=3`) | 83.8 ms (`M=4`) | 74.0-75.1 ms (`M=4`) | **73.0-74.4 ms** (`M=4`) | **-11.9%** on `n_max=3` |

Per-prompt Final HEAD (`90fe32bd`, `NPRED=400`, `T=0.25`):

| Prompt | Seeded (`seed=1234`) | Seeded acc / mlen / step | Unseeded 3-rep med [min..max] | Unseeded acc / mlen / step |
|---|---|---|---|---|
| `gk_hist` | 30.43 tok/s | 232/495 (0.4687) / 2.38 / 78.1 ms | 31.19 [30.19..33.80] | 0.4563 / 2.34 / 73.8 ms |
| `gk_bio` | 37.30 tok/s | 254/433 (0.5866) / 2.74 / 73.3 ms | 35.99 [35.24..37.95] | 0.5696 / 2.69 / 73.5 ms |
| `prose_vm` | 27.81 tok/s | 207/568 (0.3644) / 2.07 / 74.3 ms | 26.67 [24.46..33.48] | 0.3718 / 2.10 / 74.4 ms |
| `gk_geo` | 31.85 tok/s | 230/502 (0.4582) / 2.35 / 73.7 ms | 29.02 [27.42..29.06] | 0.3753 / 2.11 / 73.9 ms |
| `cw_story` | 28.85 tok/s | 211/562 (0.3754) / 2.12 / 73.2 ms | 29.40 [28.65..29.48] | 0.3946 / 2.17 / 74.1 ms |
| `cw_scene` | 32.53 tok/s | 232/495 (0.4687) / 2.38 / 73.0 ms | 28.05 [26.39..29.49] | 0.3616 / 2.07 / 73.7 ms |

Note: `gk_hist` seeded r1 ran at 78.1 ms (transient first-request clock ramp), while every subsequent seeded/unseeded prompt held 73.0-74.4 ms. `gk_bio` peaked at 37.95 tok/s unseeded (38.62 in Stage 4 unseeded).

### Bare-Compute Prefill & TTFT (NO TokenGate, `cache_prompt=false`, 3 reps)

| Fixture | `prompt_n` | Baseline `df2_n2` warm | Stage 4 (`d85d7069`) warm | Phase 3A (`b81dc9c5`) warm | Phase 3B (`6d99bfae`) warm | Final HEAD (`90fe32bd`) cold / warm | Final prompt / client TTFT | Speedup vs Baseline |
|---|---|---|---|---|---|---|---|---|
| `p2_raw` | 267 | 205.12 tok/s | 244.45 tok/s | 243.33 tok/s | 254.10 tok/s | 223.47 / **253.80 tok/s** | 1,052.0 ms / 1,056.1 ms | **+23.7%** |
| `p2k_raw` | 2,068 | 372.94 tok/s | 422.78 tok/s | 461.30 tok/s | 493.84 tok/s | 468.69 / **506.46 tok/s** | 4,083.3 ms / 4,090.9 ms | **+35.8%** |
| `c8k_raw` | 8,593 | 380.11 tok/s | 412.62 tok/s | 447.24 tok/s | 476.94 tok/s | 500.53 / **501.05 tok/s** | 17,149.9 ms / 17,167.1 ms | **+31.8%** (`-5.46 s`) |

Additional checkpoint: on `p2k` (`pn=1713`, single full ubatch without the 20-token tail chunk of `p2k_raw`), `90fe32bd` measured **526.09 tok/s** (`3,256.1 ms`) under `nsys`.

### Vision, Graph Stability, Perplexity Parity, ServerBench

- **Live Vision (`mmproj-Qwen4-35B-A3B-F16.gguf`):** `ok=True`, `reply='Red'`, `tg=31.56 tok/s`, `acc=21/39`, `prompt_ms=769.9 ms`.
- **Graph Reallocs:** `1 / 0` constant across all 18 unseeded decode requests (`tasks 2640..4173`), `3 / 0` on ServerBench `session_refactoring` (`tasks 4358..4487`), `6 / 0` on `session_needle_retrieval`/`session_agent_cli_tool` (`tasks 4546..4620`); **0 changed-size reallocs** across the entire run.
- **`llama-perplexity` Parity Gate (4 chunks x 2,048 = 8,192 tokens on `FINDINGS.md + OPTIMIZATION-GUIDE.md + JETSON-XAVIER.md`):**
  - All Phase 2-4 kill-switches OFF (`NG=8`): **`PPL = 7.1124 +/- 0.28394`** (66.4 s wall)
  - Final HEAD `90fe32bd` defaults (`NG=4`): **`PPL = 7.0976 +/- 0.28387`** (56.3 s wall, **18% faster** end-to-end eval)
  - Delta: **`-0.0148` (`-0.21%`)**, 19x smaller than standard error `0.2839`.
- **ServerBench (`serverbench_coding_sessions.json`, `--tokengate-k 0 --power`, NO TokenGate):**
  - Replay duration: **47.22 s** (down from 57.07 s on 2026-12-15 AtomicChat)
  - Gross throughput: **14,129 tokens = 299.22 gross tok/s** (up from 247.59 gross tok/s)
  - Power / Energy: **38.08 W mean**, **1,757.37 J total** (0.488 Wh; **8.04 gross tok/J** vs 6.46 previously)
  - Turn latencies: `session_refactoring` t1 TTFT `3.258 s` (TPOT `77.5 ms`), t2/t3 TTFT `0.724/0.745 s` (TPOT `76.9/77.2 ms`); `session_needle_retrieval` (8,662 tok, bare compute) TTFT `17.839 s` (TPOT `95.6 ms`); `session_agent_cli_tool` t1/t2 TTFT `0.588/0.832 s` (TPOT `75.4/77.1 ms`).
  - LQT verdict: **0 / 6 qualified (0.00 LQT/J)** under the external coding SLA (`p90 TTFT <= 6.0 s`, `p90 TPOT <= 45.0 ms`; turn 3.1 also missed `json.loads` substring under the abliterated model's 50-token prompt). Bare-compute 8.6k TTFT and chunked MoE verify TPOT exceed those interactive coding thresholds on 110 GB/s hardware.

---

## 2. Commit Inventory (13 Local Commits Ahead of `origin/master` `76677d7a`)

| Stage | Commit | Summary |
|---|---|---|
| Stage 2 | `9a6a77c1` | `ggml-cuda`: enable Volta `ALGO4` for 4-aligned M in `cublasGemmEx` |
| Stage 2 | `07e0367d` | `ggml-cuda`: tile `ssm_conv_state` fusion for prompt batches (port #34386) |
| Stage 2 | `3982fa1c` | `dflash2`: drop redundant selector broadcast repeats (port #35371) |
| Stage 2 | `3eb06542` | `server`: skip context checkpoints when request sets `cache_prompt=false` |
| Stage 4 | `c551197d` | `ggml-cuda`: add Volta `VDR=8` unique-expert grouped MoE MMVQ |
| Stage 4 | `63d4f840` | `ggml-cuda`: enable Volta `rpb=4`/halve_iters for MMVQ `M=5..8` and MMVF F32 `M<=6` |
| Stage 4 | `d30f7301` | `dflash2`: add env-gated `DFLASH2_DRAFT_TEMP` and `DFLASH2_VITERBI` lattice DP |
| Stage 4 | `146c4f46` | `qwen4exp`: add 40 MiB PLE row cache and batched `io_uring` reader |
| Stage 4 | `011f1e73` | `ggml-cuda`: complete Volta `M=5..6` dispatch for `Q8_0 K<=256` and MMVF F32/BF16 |
| Stage 4 | `d85d7069` | `ggml-cuda`: fuse Volta grouped MoE gate+up+SwiGLU (`smem_r1`) |
| Stage 3A | `b81dc9c5` | `ggml-cuda`: optimize Volta MoE WMMA prefill (expert-aligned tiles, Q6_K/IQ4_XS, fused GLU) |
| Stage 3B | `6d99bfae` | `ggml-cuda`: fuse Volta HC mix FP16 pipeline, GDN `norm_gated`, and `vec4` row copy |
| Stage 3C | `90fe32bd` | `ggml-cuda,qwen4exp`: optimize Volta QSA FlashAttn (`NG=4`, smem `tile_idx`) and GDN `STACK:0` |

---

## 3. Stage Summaries & Key Engineering Details

### Stage 2: Quick Wins & Upstream Ports (`9a6a77c1`..`3eb06542`)
- Enabled Volta `cublasGemmEx` `ALGO4` for 4-aligned `M` (`hc_dn_inj` `260xNx8192` -> `1.550 ms` vs `2.909 ms` DEF, `1.88x`).
- Tiled `ssm_conv_state` fusion for prompt batches (port #34386), dropped redundant DFlash2 selector broadcast repeats (port #35371), and skipped context checkpoints when `cache_prompt=false`.
- `stage2_combined_df2n2` prefill moved `p2k_raw 372.94 -> 380.83`, `c8k_raw 380.11 -> 389.84 tok/s` (decode flat at `27.28`).

### Stage 4: Decode Boosters & DFlash2 Speculation Sweep (`c551197d`..`d85d7069`)
- **Grouped MoE MMVQ (`c551197d`, `d85d7069`):** Replaced per-token redundant expert reads with Volta `VDR=8` unique-expert grouped MoE MMVQ (`GGML_CUDA_MOE_GROUPED=1`) and fused gate+up+SwiGLU (`smem_r1`, `GGML_CUDA_MOE_GROUPED_GLU=1`). At `M=4` verify (`n_max=3`), `stage1_spec_df2_n3` `26.33 tok/s` (`83.8 ms/step`) jumped to **`31.01 tok/s`** seeded / **`30.64 tok/s`** unseeded (`74.0-75.1 ms/step`, **`+17.8%`**, `-9.8 ms/step`).
- **MMVQ/MMVF `M=5..8` (`63d4f840`, `011f1e73`):** Extended Volta `rpb=4`/`halve_iters` (`Q8_0 K<=256`) and MMVF F32/BF16 dispatch up to `M=6..8` to flatten the verify cliff for higher `n_max`.
- **PLE Row Cache (`146c4f46`):** Added 40 MiB direct-mapped PLE row cache + batched `io_uring` reader (`LLAMA_QWEN4_PLE_FAST=1`), eliminating repeated random SSD faults on the lazy `IQ4_NL` PLE table.
- **DFlash2 Sweep (`d30f7301` + `s4b`/`s4c`/`s4d`/`s4f`):**
  - `s4b` depth sweep (seeded 6p): `mtp_n1` `27.45`, `df2_n2` `30.38`, `df2_n2_prob` `30.36`, `df2_n3` `30.27`, `df2_n3_prob` `29.36`, `df2_n4` `24.66`, `df2_n4_prob` `25.42`, `df2_n5_prob` `23.45`.
  - `s4d` `DFLASH2_DRAFT_TEMP` sweep: `n3 dt=0.40` hit `30.53` seeded (`30.62` / `29.93` unseeded in `s4f`); `DFLASH2_VITERBI` (`v1`/`v2`) stayed at `29.39-30.00` (no win over greedy `v0`).
  - `s4f` finalists (seeded / unseeded 3-rep `ALL(6)`):
    - **`df2_n3_p0.15_sps1`** (`LLAMA_SCHED_PER_SIZE=1`, `n_max=3, p_min=0.15`): **`31.01` / `30.64 tok/s`** (**winner**; `GK=31.73`, `gk_bio=38.62`, `step=74.0 ms`)
    - `df2_n3_dt0.40_sps0`: `30.62` / `29.93 tok/s`
    - `df2_n2_p0.0_sps0`: `30.26` / `30.17 tok/s`
  - Prefill on `d85d7069`: `p2_raw 244.45`, `p2k_raw 422.78`, `c8k_raw 412.62 tok/s`.

### Stage 3A: Volta MoE WMMA Prefill Overhaul (`b81dc9c5`)
- **Problem:** Huihui MoE tensors are 8x `IQ4_XS` + 24x `Q4_K` + 9x `Q5_K` (`gate_exps`/`up_exps` identical types in all 41 layers) and 32x `Q5_K` + 8x `Q6_K` (`down_exps`). Before 3A, MoE consumed `2,075 ms/chunk` at `T=2048`.
- **Changes:** Expert-aligned tiling (zero `mm_ids_helper` seam splits: `508-511` tiles -> `370-374` tiles) + warp-uniform `SKIP_M`, warp-register `__shfl_sync` LUT for `IQ4_XS` (`block_iq4_xs` 136B, `uint2` loads), `Q6_K` WMMA (`block_q6_K` 210B, 2B-aligned `wmma_load_u16b_align2`), `Q5_K` opt (`qh` loaded once/super-block, `uint4` smem stores), and fused `gate+up+SwiGLU` (`mul_mat_id_volta_wmma_glu_kernel`). All 14 kernels compile to `STACK:0 SHARED:32768 REG:123..127`.
- **Result:** MoE time dropped **`2,075 -> 1,540 ms/chunk`** (`-535 ms/chunk`). `mm_ids_helper`, `silu`, and `wmma_f32_to_f16_rows` (MoE) disappeared from top kernels.
  - Ablation (`pn=1691, T=0`): `all_off 340.02` (`4,973.2 ms`) -> `q45_only 419.94` -> `exp_align 423.71` -> `plus_glu 438.34` -> `plus_iq4 452.26 tok/s` (`3,739.0 ms`).
  - Verified `diag_q6k_optime`: `q6k0 463.19` (`4,464.7 ms`) -> `q6k1 467.79 tok/s` (`4,420.8 ms`, `+43.9 ms`).
  - End-to-end: `p2k_raw 422.78 -> 461.30 tok/s` (`+9.1%`), `c8k_raw 412.62 -> 447.24 tok/s` (`+8.4%`, `-1,612 ms`), seeded 3p decode `33.75 tok/s` (bit-exact vs Stage 4), Vision `'Red'`, `graph reallocs 2/0`.

### Stage 3B: HC Mix FP16 Pipeline, GDN `norm_gated`, `vec4` Row Copy, `hc_dn_inj` ALGO2 (`6d99bfae`)
- **HC mix fusion (`dsv4-hc.{cuh,cu}`, `fusion.cu`, `ggml-cuda.cu`):** Fused `RMSNorm+Mul -> direct F16 -> w_down_inject (CUBLAS_COMPUTE_32F, alpha=scale_in) -> strided SiLU+F32->F16 -> w_up F16 out -> dsv4_hc_pre_vec8_f16_to_f32`. Key bug caught and fixed: `ggml_can_fuse_subgraph_ext` must include all consecutive intermediate `RESHAPE`/`VIEW` nodes `i..idxs[6]`, and `ggml_cuda_tensors_overlap` must run in `try_fuse` (never inside `match()`, which runs in `add_alloc_deps` before buffers exist).
- **GDN `norm_gated` fusion (`norm.{cuh,cu}`, `fusion.cu`):** Fused `RMS_NORM -> MUL(w) -> MUL(SIGMOID(strided gate))` (`rms_norm_mul_sigmoid_mul_d128_f32`, optional direct F16). Scanning forward across `ggml_cuda_is_view_or_noop` was required because `z_2d = ggml_view_4d` sits between `MUL(w)` and `UNARY(SIGMOID)`. Cut GDN norm+gate from `80.5 -> 27.5 ms/rep` (bit-exact logprobs).
- **Strided row copy (`cpy.cu`):** `cpy_strided_rows_vec4_f32` replaced QSA `gate = ggml_cont_2d` `cpy_scalar` (`21.6 -> 3.9 ms/chunk`, `0.393 ms/op`).
- **Volta `hc_dn_inj` cuBLAS algos (`ggml-cuda.cu`):** Added `ALGO2` for `128<=N<512` (`0.323 ms` vs `ALGO4 0.486` / `DEF 0.603`, `1.50x` faster at `N=267`), kept `ALGO4` for `N>=512` and `ALGO5` for `64<=N<128`.
- **Ablation (`pn=1713, T=0`):** `all_off` (with `cpy_vec4`) `3,594.5 ms` (`476.56 tok/s`) -> `only_ng` `3,477.7 ms` (`492.57`) -> `only_cublas` `3,491.7 ms` (`490.59`) -> `only_hc_nocb` `3,391.7 ms` (`505.06`) -> `hc_cb` `3,304.4 ms` (`518.40`) -> `all_on` **`3,269.3 ms` (`523.96 tok/s`, `-325.2 ms`)**.
- **Perplexity check (2x2048):** `all_off 6.4382 +/- 0.35832`, `only_cublas 6.4396 +/- 0.35797`, `only_hc_nocb 6.4476 +/- 0.35902`, `all_on 6.4521 +/- 0.35855` (`+0.19%` vs `only_cublas`, confirming the `p2k` tail-token logprob shift at `prob ~ 1e-4` was benign 40-layer HC FP16 reduction-order noise).
- **End-to-end:** `p2_raw 243.33 -> 254.10`, `p2k_raw 461.30 -> 493.84`, `c8k_raw 447.24 -> 476.94 tok/s` (`-1,196 ms`).

### Stage 3C: QSA FlashAttn (`NG=4`, smem `tile_idx`) & GDN `STACK:0` (`90fe32bd`)
- **QSA FlashAttn (`fattn-common.cuh`, `fattn-mma-f16.cuh`):** Added `indices_in_smem` shared-memory row-index cache (`tile_idx`) gated on `nstages <= 1 && KV_indirection && nbatch_fa >= 64`, and tuned Volta `(256, 256, 64)` to `(256, 1, 64, 128, 128, 64, 1, false)`. Cut `<256,256,8,8,use_kv_rows=1>` spills from `REG:255 STACK:288 -> REG:253 STACK:48 SHARED:1536` (`use_sparse`: `STACK:384 -> 80`), reducing `<8,8>` kernel time `15.48 -> 13.87 ms` (`-10.4%` raw / `~-13.5%` drift-normalized).
- **QSA `n_group=4` (`src/models/qwen4exp.cpp`):** Added `LLAMA_QWEN4_QSA_NGROUP` and flipped prefill default `8 -> 4`. Preserves exact per-token masked sparse attention while shrinking union row lists and mapping onto `ncols=32 occ=2` (`<256,256,4,8>`). Cut QSA kernel time to **`11.31 ms/call`** (`339.3 ms` vs `464.3 ms` for `<8,8>`, **`-26.9%`**) and `top_k_rows_grouped_kernel` from `31.5 -> 19.9 ms` (`-36.8%`). Restored Phase 3B perplexity identically (`6.4521 +/- 0.35983`) and reduced steady-state `graph reallocs` from `2/0` to `1/0`.
- **GDN `gdn_single_volta<32, 32>` (`gated-delta-net-mma.cu`):** Precomputed overflow-safe `exp_p[t]` and `exp_tail[t]` in `shared_volta<32, 32>`, computed `ks` before `qs`, and held `base_out` in `s.fbuf[warp]` across `inverse`/`solved` barriers. Eliminated stack spill (`REG:128 STACK:8 -> STACK:0`), lowering `gdn_single_volta<32, 32>` from `8.10 -> 7.90 ms/call` (`728.8 -> 710.9 ms`).

---

## 4. Negative Results (Do Not Re-Test)

| Experiment | Measured Result | Reason Rejected |
|---|---|---|
| MoE WMMA `J_TOK=32/16` double-buffered (`v4`) | 0.59-0.78x vs `J=64` at `T=2048` | Doubles tile count and repeats `A` load/dequant |
| `IQ4_XS` `__constant__` LUT (`v4`) | 58.1 ms (0.59 TFLOPS) | Serialized warp lookups; warp-register `__shfl_sync` LUT wins (8.84/12.31 ms) |
| Materializing F16 expert weights (`v5`) | 11.1 ms floor @ 110 GB/s vs 8.8 ms fused | Bandwidth-bound, slower than fused WMMA dequant |
| `BN128xJ128` WMMA tile (`v6`) | 48-80 B stack spill, slower | Exceeds Volta register budget |
| `BN64xJ128` WMMA tile (`v7`) | 0.88-0.98x vs `BN128xJ64` | Fewer K/V reuse efficiency (only `Q6_K` Poisson 1.04x) |
| `DFLASH2_VITERBI` (`v1`/`v2` lattice DP) | 29.39-30.00 vs 30.53-31.01 `v0` | Extra complexity, no gain over greedy `v0` + `p_min=0.15` |
| `DFlash2 n_max=4..5` (`s4b`/`s4d`) | 22.71-29.70 vs 31.01 (`n_max=3`) | Verify step cost jumps faster than acceptance length |
| `MTP` `n_max=1..2` on Huihui (`T=0.25`) | 26.76-26.77 vs 31.01 DFlash2 | Lower acceptance than DFlash2 on GK/CW |
| `cublasGemmEx ALGO8` for `qkvz`/`Qcur_full` | `pn=1713`: `+397.8 ms` regression, `maxdiff=0.2236` |cuBLAS selected split-K=4 `volta_s884gemm_fp16_64x64_ldg8_tn` (26.36 ms/call) |
| `indices_in_smem` (`tile_idx`) on `nbatch_fa=32` (`<4,8>`) | `c8k_raw`: `488.21 -> 469.11 tok/s` (`-717 ms`), `20.27` vs `11.31 ms/call` | Extra `__syncthreads()` + SMEM fill stalled dual-CTA `occ=2` overlap |
| `gdn_single_volta_v64<32, 64>` (`occ=1`, `REG:152 STACK:0`) | `9.25 ms/call` vs `8.46 ms/call` `V=32` (`occ=2`) | 64 blocks on 8 SMs (`occ=1`) cannot hide DRAM/barrier stalls |

---

## 5. Final Prefill Kernel Profile & Hardware Ceiling Analysis

From `/tmp/nsys_s3c_final.sqlite` (3 reps of `pn=1713` + 1 small warmup, `90fe32bd`; divide totals by 3 for 1 full chunk):

| Kernel | Total (3 reps) | Count | Avg / call | Per-chunk | Share |
|---|---|---|---|---|---|
| `cutlass_70_tensorop_s884gemm_f16_128x128` (`qkvz`, `Qcur_full`, `ssm_out`, `shexp`) | 1,857.4 ms | 687 | 2.70 ms | 619.1 ms | 19.0% |
| `mul_mat_id_volta_wmma_glu_kernel<Q4_K, 64>` (24 layers) | 1,377.8 ms | 72 | 19.14 ms | 459.3 ms | 14.1% |
| `mul_mat_id_volta_wmma_kernel<Q5_K, 64>` down (32 layers) | 1,188.9 ms | 96 | 12.38 ms | 396.3 ms | 12.2% |
| `gdn_single_volta<32, 32>` (30 layers, `STACK:0`) | 710.9 ms | 90 | 7.90 ms | 237.0 ms | 7.3% |
| `mul_mat_id_volta_wmma_glu_kernel<IQ4_XS, 64>` (8 layers) | 469.6 ms | 24 | 19.57 ms | 156.5 ms | 4.8% |
| `mul_mat_id_volta_wmma_glu_kernel<Q5_K, 64>` (7 layers) | 426.6 ms | 21 | 20.31 ms | 142.2 ms | 4.4% |
| `mul_mat_id_volta_wmma_kernel<Q6_K, 64>` down (7 layers) | 400.5 ms | 21 | 19.07 ms | 133.5 ms | 4.1% |
| `volta_s884gemm_fp16_128x256_ldg8_tn` (`hc_dn_inj`) | 356.1 ms | 237 | 1.50 ms | 118.7 ms | 3.6% |
| `flash_attn_ext_f16<256, 256, 4, 8>` (10 QSA layers) | 339.3 ms | 30 | 11.31 ms | 113.1 ms | 3.5% |
| `volta_fp16_s884gemm_fp16_128x256_ldg8_f2f_tn` (`hc_up` F16) | 330.7 ms | 237 | 1.40 ms | 110.2 ms | 3.4% |
| `dsv4_hc_post_hc4_vec4_f32` | 258.5 ms | 319 | 0.81 ms | 86.2 ms | 2.6% |
| `rms_norm_mul_fast_f32<512, out=1>` (direct F16) | 204.9 ms | 237 | 0.86 ms | 68.3 ms | 2.1% |
| `ssm_conv_state_f32` | 185.8 ms | 120 | 1.55 ms | 61.9 ms | 1.9% |
| `dsv4_hc_pre_vec8_f16_to_f32` | 157.8 ms | 237 | 0.67 ms | 52.6 ms | 1.6% |
| `dequantize_block_q8_0_f16` | 144.2 ms | 1,215 | 0.12 ms | 48.1 ms | 1.5% |

**Why 40 tok/s GK/CW decode and 1,000 tok/s bare-compute prefill hit hardware ceilings on Jetson AGX Xavier:**
- **Decode (31.46 seeded / 30.05 unseeded `ALL(6)`, 37.30-37.95 `gk_bio`, vs 40 tok/s goal):** At `T=0.25` on open-ended GK/CW prose, DFlash2 achieves `mean_len = 2.25-2.34` (`acc = 0.42-0.45`). Reaching 40 tok/s at `mean_len = 2.30` requires a `57.5 ms` verify step, which implies moving the entire ~6.2 GB active model+draft footprint in 57.5 ms = **107.8 GB/s** with zero compute, attention, GDN, or host overhead -- literally 98% of the `110 GB/s` LPDDR4x read ceiling. Only higher acceptance (`mean_len >= 2.95` at 73.8 ms, as on structured math/code or `gk_bio` ~38 tok/s) or a smaller active quant breaks 40 tok/s.
- **Bare-compute prefill (506.46 `p2k_raw`, 501.05 `c8k_raw`, 526.09 `pn=1713`, vs 1,000 tok/s goal):** At `T=1,713`, total `FLOPs` across 40 dense+MoE layers (~3B active params x 2 FLOPs/param = 6 GFLOPs/token -> **10.3 TFLOPs** per 1,713 tokens, plus QSA/GDN/HC) hits **~3.16 TFLOPS effective** end-to-end across dequant+MoE+GDN+QSA+HC+DRAM. Even running 100% of every dense and MoE matmul on Xavier's 11.28 TFLOPS FP16 TC peak (`80-81%` realized in `ssm_out` = 9.13 TFLOPS) leaves a theoretical compute-only ceiling around **~680-750 tok/s** with zero MoE dequant, zero GDN recurrence, and zero attention. Reaching 1,000 tok/s bare-compute on Xavier requires either shrinking active parameters/FLOPs (e.g., TokenGate token pruning, explicitly excluded here) or newer hardware with higher Tensor Core TFLOPS.
