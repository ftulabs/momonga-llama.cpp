# Jetson AGX Xavier `audio.cpp` Optimization: VieNeu-TTS v3 Turbo & Qwen3-TTS 0.6B

**Date:** 2026-11-27  
**Hardware:** NVIDIA Jetson AGX Xavier (`sm_72` Volta, CUDA 11.4, 30,991 MiB unified memory, MAXN / `jetson_clocks`, GR3D `1377 MHz`, EMC `2133 MHz` / ~110 GB/s LPDDR4x, 8-core Carmel ARMv8.2)  
**Target Repository:** Upstream `audio.cpp` (`/mnt/ssd/work/audio.cpp`, git `1549c765`, uncommitted local build optimizations; never committed to upstream)  
**Models Evaluated:**
- `vieneu_v3_turbo`: `vieneu-v3-turbo-q8_0.gguf` (48 kHz stereo MOSS decoder, test clip 6.75s / 84 frames greedy, 6.19s / 77 frames sampled `seed=42`, 7.08s / 88 frames voice-ref)
- `qwen3_tts`: `qwen3-tts-12hz-0.6b-base-q8_0.gguf` (24 kHz mono base ICL voice clone with `assets/resources/b.wav`, test clip 8.64s / 108 frames)

---

## 1. Executive Summary

By eliminating `sm_72` (`cc=720`) architecture gates in `ggml-cuda`, switching Qwen3 and VieNeu CUDA talkers/decoders to F16 compute/KV defaults with 256-byte KV alignment, fixing an `fattn-vec` Volta bug, accelerating 1D codec kernels (`im2col`, `col2im-1d`, `snake`), introducing a 4-accumulator bit-exact 1-warp-per-row Volta `Q8_0` MMVQ kernel (`mul_mat_vec_q8_0_volta_1w`), and fusing Qwen3's 15-step greedy `CodePredictorGraph` into a single CUDA graph launch:

| Workload | Baseline Warm Med | Final Wave 5 Warm Med | Final Min / Peak | Speedup | Parity (`vs FP32 CUDA Ref`) | Power & Efficiency |
|---|---|---|---|---|---|---|
| `vieneu_v3_turbo` CUDA Greedy (`1+5`) | 1,235.49 ms (`5.463x RT`) | **769.62 ms (`8.771x RT`)** | 759.40 ms (`8.889x RT`) | **1.605x (-37.7%)** | `SNR=44.9dB`, `corr=0.999984`, `dur_diff=0.0s`, `84f` | 20.23 W mean (`15.57 J`, **0.433 audio-s/J**) |
| `vieneu_v3_turbo` CUDA Sampled (`s=42`) | 1,224.43 ms (`5.055x RT`) | **818.44 ms (`7.584x RT`)** | 775.96 ms (`7.977x RT`) | **1.496x (-33.2%)** | Valid audio (`77f`, `rms=0.102`) | - |
| `vieneu_v3_turbo` CUDA Voice-Ref (`1+3`) | 1,330.90 ms (`5.320x RT`) | **814.89 ms (`8.688x RT`)** | 804.04 ms (`8.806x RT`) | **1.633x (-38.8%)** | Valid audio (`88f`, `rms=0.1056`) | - |
| `vieneu_v3_turbo` CPU Greedy (`1+2`) | 6,306.53 ms (`1.056x RT`) | **5,726.41 ms (`1.167x RT`)** | 5,366.01 ms (`1.241x RT`) | **1.101x (-9.2%)** | Valid audio (`83f`, `rms=0.1018`) | - |
| `qwen3_tts` CUDA Greedy (`1+5`) | 7,700.28 ms (`1.122x RT`) | **4,112.07 ms (`2.101x RT`)** *(W4b3: 4,084.70 ms / `2.115x RT`)* | 4,063.60 ms (`2.126x RT`) | **1.873x (-46.6%)** | `SNR=44.06dB`, `corr=0.99998`, `dur_diff=0.0s`, `108f` | 30.03 W mean (`123.51 J`, **0.070 audio-s/J**) |
| `qwen3_tts` CUDA Sampled (`s=42`) | 7,604.12 ms (`1.136x RT`) | **4,245.88 ms (`2.035x RT`)** | 4,240.37 ms (`2.038x RT`) | **1.791x (-44.2%)** | Valid audio (`108f`, `rms=0.1168`) | - |
| `qwen3_tts` Streaming (`windowed`, `1+3`) | 18,640.87 ms (`Q7b`, `0.485x RT`) | **13,725.32 ms (`0.629x RT`)** | 13,659.71 ms | **1.358x (-26.4%)** | Valid audio (`108f`, `rms=0.1063`) | - |

All optimizations are active by default on CUDA with no environment overrides required. Unsloth Studio integration (`audiocpp_server` via `AUDIOCPP_SERVER_PATH` under `LD_LIBRARY_PATH=/mnt/ssd/work/cuda-12.4/lib64`) was verified end-to-end via live `POST /v1/audio/speech` requests for both models.

---

## 2. Baseline Diagnosis & Profiling Findings

Benchmarks were run with `/home/triph/juicer/bench/audio/run_bench.py` (`llama-server.service` stopped; reference WAVs saved under `bench/audio/ref/`). Baseline breakdowns showed:

1. **Volta `sm_72` missed upstream `== 700` checks:** `external/ggml/src/ggml-cuda/` repeatedly checked `cc == GGML_CUDA_CC_VOLTA` (`700`), excluding Xavier (`720`) from Volta MMA paths, pre-Ampere CUDA graph auto-enablement, and optimal MMVQ/MMID tables.
2. **Talker KV cache & step overhead:** Default Qwen3 and VieNeu runs used F32 KV caches, unaligned KV strides (`kv_cache_alignment=1`), eager attention, multiple synchronous CPU barriers per decoding step, and un-elided identity reshapes.
3. **Host-GPU round-trip overhead in `CodePredictorGraph`:** Qwen3 executes 15 code-predictor forward steps (`prefill` + 14 single-token steps) per 12.5 Hz frame (1,512 step graph launches per 108-frame utterance). `nsys` steady-state analysis on `qwen3_cuda_opt.sqlite` measured ~105-150 us CPU launch + sync latency (~243 us/step total = ~367 ms pure round-trip overhead). Note `nsys` 2022.5.2 CUPTI segfaults (exit 139) during multi-request CUDA graph teardown on CUDA 11.4, whereas bare `audiocpp_cli --request-sequence` passes cleanly (exit 0); traces were analyzed from captured `req_0`/`req_1` windows.
4. **Qwen3 `speech_tokenizer_decoder` bottlenecks (2,506 ms baseline):** F32 weights instead of F16, zero-padding allocations before `im2col`, uncoalesced/non-tiled 1D `im2col`, single-block-row `col2im_1d` + contiguous trim copy, and unvectorized `snake` activations. (`k_bin_bcast<&op_add>` was verified at 92-117 GB/s, already at the hardware ceiling.)
5. **Stock `Q8_0` `ncols_dst=1` MMVQ on Volta:** Uses 4 warps cooperating on 4 rows with `__syncthreads()`, increasing register pressure and shared-memory synchronization on narrow/medium `Q8_0` projections.

---

## 3. Optimization Waves (Predictions vs Measured Results)

### Wave 1: Common CUDA Kernels, Volta Range Fixes & Graph Enablement
- **Changes (`external/ggml/src/ggml-cuda/`):**
  - `common.cuh`, `fattn.cu`, `fattn-wmma-f16.cuh`, `mmvq.cuh`, `mmvq.cu`: Replaced `== GGML_CUDA_CC_VOLTA` with `[700, 750)` range checks (`GGML_CUDA_CC_VOLTA <= cc && cc < GGML_CUDA_CC_TURING`).
  - `common.cuh`: Added `stream_used` tracking to skip redundant stream waits.
  - `ggml-cuda.cu` & `mmvq.cu` & `mmvq.cuh`: Added `ggml_cuda_src1_conv_cache` / `prequantized_y` reuse across sibling `Q8_0` projections and auto-enabled CUDA graphs on Volta (`cc >= 700`).
  - `rope.cu`: Compact `block_y` (32/64) geometry.
  - `unary.cu`: Vectorized `float4` `unary_gated_op_kernel_f32x4`.
  - Kept `CUBLAS_COMPUTE_16F` default (avoiding `32F` precision/throughput regressions measured below).
- **Result:** `W1b-vieneu-greedy` `1,235.49 -> 1,209.29 ms` (`5.582x RT`, `snr=infdB`); `W1b-qwen3-greedy` `7,700.28 -> 7,502.02 ms` (`1.152x RT`, `snr=infdB`).

### Wave 2: Qwen3 Speech Decoder F16 Weights & Tiled Conv Kernels
- **Changes:** `im2col.cu` initial `im2col_1d_tiled_kernel<T>`, `src/framework/modules/conv_modules.cpp` broadcast bias & F16 `conv_transpose1d_col2im_matrix`, `src/models/qwen3_tts/session.cpp` CUDA F16 defaults (`conv_weight_type=F16`, `speech_decoder_weight_type=F16`) while keeping voice-prompt CPU encoders F32.
- **Result (`W2-qwen3-greedy`):** `7,502.02 -> 6,210.61 ms` (`1.391x RT`); `speech_decoder_ms` dropped **`2,493.52 -> 1,223.50 ms` (-50.9%)**, `SNR=44.06dB`, `corr=0.99998`, `dur_diff=0.0s`, `108` frames.

### Wave 3a/3b: Talker F16 KV Cache, 256B Alignment, Async Step Pipeline & Volta `fattn-vec` Fix
- **Changes (`src/models/qwen3_tts/{session.cpp,talker.cpp}`, `src/community_models/vieneu_v3_turbo/talker.cpp`, `fattn.cu`):**
  - Defaulted CUDA talkers to `kv_cache_type=F16`, `optimized_kv_cache_write=true`, `kv_cache_alignment=256`, `FlashGroupedViewKV` + `FusedSwiGLU`.
  - Converted step pipelines to async single-sync execution with 2-byte incremental mask updates; VieNeu added hidden-only prefill (`DecoderHiddenModule`), GPU `ggml_argmax` for EOS, 8-entry LRU prefill graph cache, and static `CodePredictorGraph` inputs.
  - **Root-cause fix (`fattn.cu:493-501`):** Bypassed `BEST_FATTN_KERNEL_VEC` when `volta_mma_available(cc)`, fixing Qwen3 non-EOS hangs and VieNeu `84 -> 83` frame shifts under `kv_cache_alignment=256`.
- **Result:** `W3b-vieneu-greedy`: **`916.05 ms`** (`7.369x RT`, `snr=infdB`, `84f`); `W3b-qwen3-greedy`: **`5,203.08 ms`** (`1.661x RT`, `snr=44.06dB`, `108f`).

### Wave 4a: VieNeu MOSS Speech Decoder Optimization
- **Changes (`src/community_models/vieneu_v3_turbo/session.cpp`, `src/framework/codecs/moss_audio_tokenizer_codec_runtime.cpp`):** CUDA `transformer_weight_storage_type=F16` (keeping encoder F32), 8-entry LRU `GraphCache`, `elide_identity_reshapes=true`, persistent static `positions`/`masks` (`ggml_set_input`/`ggml_set_output`), F16 `ggml_flash_attn_ext`, broadcast `layer_scale` `ggml_mul`, async `decode()`.
- **Result (`W4-vieneu-greedy`):** **`854.21 ms`** (`7.902x RT`, `speech_decoder 129.13 -> 54.11 ms` / `-58.1%`, `snr=44.9dB`, `corr=0.999984`, `dur_diff=0.0s`, `84f`).

### Wave 4b-1: Qwen3 Speech Decoder Kernel & Graph Optimization
- **Changes (`im2col.cu`, `col2im-1d.cu`, `snake.cu`, `ggml.h`, `ggml.c`, `qwen3_audio_tokenizer_decoder.cpp`):**
  - `im2col.cu`: 64x32 tiled `im2col_1d_tiled_kernel<T>` with `uint3 kw_fastdiv`, incremental `ikw`/`iic` (eliminating 64-bit integer divisions), and coalesced `half2` writes (`im2col_1d_tile_store_row<half>`).
  - `col2im-1d.cu`, `ggml.h`, `ggml.c`: 2D grid + `s0_fastdiv` + shared-memory coalesced `col2im_1d_tiled_f32_kernel`, plus `ggml_col2im_1d_trim` to eliminate trailing `ggml_cont` slice copies.
  - `snake.cu`: 2D grid `(ceil(T/256), C)` + `snake_kernel_f32x4` vectorized path using exact `sinf`.
  - `qwen3_audio_tokenizer_decoder.cpp`: Zero-pad `causal_conv1d` via `ggml_im2col(p0=left_pad)` + `ggml_view_2d` (dropping `pad_f32`), direct trimmed `causal_conv_transpose1d`, `elide_identity_reshapes=true`, persistent static `positions_`/`mask_`, async `run()`.
- **Prediction vs Measured (`W4b1-qwen3-greedy`):** Predicted `-25..-35%` speech decoder latency; measured **`speech_decoder_ms` `1,213.20 -> 797.13 ms` (-34.3%)**, total **`4,893.67 ms`** (`1.766x RT`), `SNR=44.06dB`, `corr=0.99998`, `dur_diff=0.0s`, `108f`.

### Wave 4b-2: Volta 1-Warp-Per-Row `Q8_0` MMVQ (`mul_mat_vec_q8_0_volta_1w`)
- **Initial Hypothesis & Anomaly:** Dispatched `mul_mat_vec_q8_0_volta_1w` (`blockDim(32, 4, 1)`, zero `__syncthreads()`, zero shared memory) for `GGML_TYPE_Q8_0 && ncols_dst == 1 && !has_ids && cc in [700, 750) && nrows_x >= 128 && ncols_x % 32 == 0`. Single-accumulator reduction cut `W4b2-vieneu-greedy` to **`737.58 ms`** (`min=727.13 ms = 9.269x RT`, `9.138x RT`), but shifted VieNeu parity (`6.74s`, `SNR=-2.21dB`, `corr=0.189621`) and caused Qwen3 Verity to miss EOS while Qwen3 `"Hello world."` passed (`1.68s`, `rms=0.0975`).
- **Diagnosis & Bit-Exact Fix:** Standalone `/tmp/check_mmvq` verified exact kernel math against CPU (`max_diff = 4.3e-6..1.3e-4`). The divergence came strictly from FP32 accumulation order for `K > 1024` (`blocks_per_row_x > 32`), where stock `mul_mat_vec_q` (`nwarps=4`) sums 4 stride-32 partial accumulators `((acc[0]+acc[1])+acc[2])+acc[3]`. Emulating those 4 accumulators inside the single warp (`acc[4]`, `acc_gate[4]`) restored exact parity and preserved the speedup:
  - **Prediction:** VieNeu `735-765 ms` (exact `44.9dB`); Qwen3 `4,350-4,550 ms` (exact `44.06dB`).
  - **Measured `W4b2fix-vieneu-greedy`:** **`800.62 ms`** (`8.431x RT`, `min=782.33 ms = 8.628x RT`), **`SNR=44.9dB`, `corr=0.999984`, `dur_diff=0.0s`, `84f`**.
  - **Measured `W4b2fix-qwen3-greedy`:** **`4,239.17 ms`** (**`2.038x RT`**, **-654.50 ms** vs `W4b1`), `code_predictor 2,935.59 -> 2,488.94 ms`, `cached_step 1,136.81 -> 924.55 ms`, **`SNR=44.06dB`, `corr=0.99998`, `dur_diff=0.0s`, `108f`**.

### Wave 4b-3: Fused Greedy `CodePredictorGraph` (`src/models/qwen3_tts/talker.cpp`)
- **Change:** When `!options.subtalker_do_sample && weights_->backend_type() == core::BackendType::Cuda`, `CodePredictorGraph::ensure_greedy_graph()` lazily uploads the 14 F32 codebook embedding tables to device memory and builds one `greedy_graph_` chaining Step 0 (`CausalDecoderModule` prefill + KV copy + `ggml_argmax`) -> Steps `1..14` (`ggml_get_rows` + `project_code_predictor_input` + 5-layer `build_with_static_cache_tail` + `RMSNorm` + `Linear` + `ggml_argmax`), writing each `I32` argmax via `ggml_cpy` (`cpy.cu:650`) into a preallocated `[15]` `I32` buffer `greedy_codes_out_` (`1` graph launch + `1` 60-byte D2H sync per frame instead of `15`). Sampled mode (`subtalker_do_sample=true`) keeps `prefill_graph_` + `step_graphs_` untouched. (Note: `ggml_concat` was rejected at runtime because `concat.cu:308` does not support `GGML_TYPE_I32`; `ggml_cpy` also avoids 14 sequential concat launches.)
- **Prediction vs Measured:** Predicted `-280..-380 ms`; measured **`W4b3-qwen3-greedy`**: **`4,084.70 ms`** (**`2.115x RT`**, `min=4,070.89 ms`), `code_predictor 2,488.94 -> 2,330.34 ms` (`-158.60 ms`, `input_upload 13.41 -> 1.24 ms`, `compute 200.17 -> 174.85 ms`), **`SNR=44.06dB`, `corr=0.99998`, `dur_diff=0.0s`, `108f`**. `W4b3-qwen3-sampled` (`seed=42`) measured `4,274.09 ms` (`2.022x RT`, `108f`, `rms=0.1168`).

### Wave 4b-4: Qwen3 Streaming Decoder (`windowed` vs `stateful`)
- `W4b4-qwen3-stream-windowed` (`1+3` fresh procs): **`13,743.96 ms`** synth wall (`0.629x RT`, `decoder=1,454.19 ms`, `108f`, `rms=0.1063`) -- **-26.3%** faster than `Q7b` baseline (`18,640.87 ms`, `decoder=3,264.22 ms`).
- `W4b4-qwen3-stream-stateful`: crashed (`rc=-6`) at `mmvf.cu:416: GGML_ASSERT(stride_col_y % 2 == 0) failed`. Default stays `windowed`.

---

## 4. Negative Results (Closed -- Do Not Re-Test)

1. **`mmvq.cu` `blocks_per_row_x % cover == 0` `small_k`:** Regressed Qwen3 by **+373 ms** due to 4x register pressure and `__syncthreads()`.
2. **`sm_72` `CUBLAS_COMPUTE_32F` default:** Regressed VieNeu by **-63 ms** and shifted audio parity (`SNR=-2.45..-2.86 dB`). Keep `CUBLAS_COMPUTE_16F`.
3. **`qwen3_tts.packed_projections = true`:** Regressed Qwen3 by **+180 ms** (`W3-probe-qwen3-packed`: `6,390.07 ms`) vs `FusedSwiGLU`. Keep `false`.
4. **`build_conv1d_pertap_fast_path` on CUDA:** Slower than tiled `im2col` + F16 GEMM due to missing CUDA `ggml_mul_mat_acc`.
5. **Single-accumulator `mul_mat_vec_q8_0_volta_1w`:** Faster on VieNeu (`737.58 ms`), but altered FP32 reduction order for `K > 1024`, drifting VieNeu parity (`SNR=-2.21dB`, `6.74s`) and breaking Qwen3 Verity EOS.
6. **`qwen3_tts.stream_decoder=stateful` on CUDA:** Fails `GGML_ASSERT(stride_col_y % 2 == 0)` in `mmvf.cu:416` with default CUDA F16 settings.

---

## 5. Wave 5 Final Verification & Power Telemetry

Measured sequentially with `bench/audio/run_bench.py` (`llama-server.service` inactive). Power sampled via `sudo tegrastats --interval 500` during `W5-vieneu-greedy` and `W5-qwen3-greedy` (idle board baseline: `8.80 W` total = `GPU 0.93W + CPU 1.31W + SOC 2.31W + VDDRQ 0.46W + SYS5V 3.78W`, `GPU+SOC = 3.24 W`).

| Run | Mode / Reps | Cold (ms) | Warm Med (ms) | Min / Max (ms) | Audio Dur / Frames | xRT (Med) | RMS / Parity | Active Power (`GR3D >= 10%`) |
|---|---|---|---|---|---|---|---|---|
| `W5-vieneu-greedy` | offline CUDA (`1+5`) | 3,590.5 | **769.62** | 759.40 / 845.94 | 6.75s / 84 | **8.771x** | `0.1008` / `SNR=44.9dB`, `corr=0.999984`, `dur_diff=0.0s` | `20.23 W` mean (`21.47 W` med, `23.10 W` max, `GPU+SOC 13.43 W`), `15.57 J` -> **`0.433 audio-s/J`** |
| `W5-vieneu-sampled` | offline CUDA `s=42` (`1+2`) | 3,719.5 | **818.44** | 775.96 / 860.92 | 6.19s / 77 | **7.584x** | `0.102` (valid speech) | - |
| `W5-vieneu-voiceref` | offline CUDA wav-ref (`1+3`) | 3,937.7 | **814.89** | 804.04 / 901.14 | 7.08s / 88 | **8.688x** | `0.1056` (valid speech) | - |
| `W5-vieneu-cpu` | offline CPU (`1+2`) | 6,099.2 | **5,726.41** | 5,366.01 / 6,086.82 | 6.66s / 83 | **1.167x** | `0.1018` (valid speech) | - |
| `W5-qwen3-greedy` | offline CUDA (`1+5`) | 13,707.9 | **4,112.07** | 4,063.60 / 4,137.31 | 8.64s / 108 | **2.101x** | `0.1057` / `SNR=44.06dB`, `corr=0.99998`, `dur_diff=0.0s` | `30.03 W` mean (`29.71 W` med, `34.04 W` max, `GPU+SOC 19.73 W`), `123.51 J` -> **`0.070 audio-s/J`** |
| `W5-qwen3-sampled` | offline CUDA `s=42` (`1+2`) | 13,806.6 | **4,245.88** | 4,240.37 / 4,251.39 | 8.64s / 108 | **2.035x** | `0.1168` (valid speech) | - |
| `W5-qwen3-fresh-prefill` | offline CUDA distinct text (`0+1`) | 13,077.6 | **13,077.62** | - | 7.60s / 95 | **0.581x** | `0.1127` (`voice_prompt=5,583ms`, `prefill=2,705ms`) | - |
| `W5-qwen3-streaming` | streaming CUDA `windowed` (`1+3`) | 13,573.7 | **13,725.32** | 13,659.71 / 13,737.73 | 8.64s / 108 | **0.629x** | `0.1063` (`decoder=1,467.44ms`) | - |

---

## 6. Modified Files in `audio.cpp` (21 Files, Uncommitted)

- `CMakeLists.txt`: CUDA 11.4 toolkit floor and `CUDA::cuda_driver` link target.
- `external/ggml/include/ggml.h`, `external/ggml/src/ggml.c`: `ggml_col2im_1d_trim`.
- `external/ggml/src/ggml-cuda/`: `common.cuh`, `fattn.cu`, `fattn-wmma-f16.cuh`, `ggml-cuda.cu`, `im2col.cu`, `col2im-1d.cu`, `mmvq.cuh`, `mmvq.cu`, `rope.cu`, `snake.cu`, `unary.cu`.
- `src/framework/modules/conv_modules.cpp`, `src/framework/codecs/moss_audio_tokenizer_codec_runtime.cpp`, `src/framework/codecs/qwen3_audio_tokenizer_decoder.cpp`.
- `src/community_models/vieneu_v3_turbo/{session.cpp,talker.cpp}`, `src/models/qwen3_tts/{session.cpp,talker.cpp}`.

---

## 7. Running the Fastest Configuration in Unsloth Studio

Unsloth Studio (`unsloth-studio.service`) already points to our optimized binary via `/home/triph/.config/environment.d/10-unsloth.conf` and `/home/triph/.config/systemd/user/unsloth-studio.service`:
- `AUDIOCPP_SERVER_PATH=/mnt/ssd/work/audio.cpp/build/bin/audiocpp_server`
- `UNSLOTH_AUDIO_CPP_PATH=/mnt/ssd/work/audio.cpp`
- `UNSLOTH_AUDIO_CPP_BACKEND=cuda`
- Symlinked `/mnt/ssd/work/audio.cpp/build/bin/espeak-ng-data.bin -> /home/triph/.unsloth/audio.cpp/espeak-ng-data.bin` so `binary_has_espeak()` succeeds across all Studio models.
- All CUDA kernels, F16 speech decoders, F16 KV + 256B alignment, fused greedy `CodePredictorGraph`, and `windowed` streaming defaults are compiled in automatically (`--threads 8`, `lazy_load: false`, `max_loaded_models: 1`).

### Fastest Request Settings in Unsloth Studio
1. **VieNeu-TTS v3 Turbo (`vieneu_v3_turbo`):**
   - Pass pre-extracted `reference_codes_file` + `speaker_embedding_file` when possible (avoids re-encoding voice audio on first turn), set `babble_retries=0` for clean phoneme inputs, and set `do_sample=false` (`subtalker_do_sample=false`) for maximum deterministic speed (~`944 ms` HTTP / `770 ms` CLI = `7.15-8.77x RT`), or keep sampled mode (`~901 ms` HTTP warm / `818 ms` CLI).
2. **Qwen3-TTS 0.6B (`qwen3_tts`):**
   - Keep `voice_ref` and `reference_text` consistent across requests in a loaded server session: `voice_prompt_cache` (`slots=1`) caches the ~5.6-5.9s CPU voice-prompt encoding, cutting even brand-new text generation to **~4.19 s HTTP** (`1.815x RT`).
   - Set `do_sample=false` and `subtalker_do_sample=false` in audio options to activate the fused 1-launch-per-frame greedy `CodePredictorGraph` (**~4.08-4.14 s**, `~2.1x RT`) instead of sampled `step_graphs_` (`~4.68 s` HTTP / `4.25 s` CLI).
   - Keep `qwen3_tts.stream_decoder=windowed` (the default; `stateful` asserts in `mmvf.cu`).

### Live HTTP E2E Verification (`audiocpp_server`, `127.0.0.1:18765`, `LD_LIBRARY_PATH=/mnt/ssd/work/audio.cpp/build/bin:/mnt/ssd/work/cuda-12.4/lib64`)
- **`vieneu_v3_turbo`** (`startup=2,425.5 ms`): cold greedy `3,847.0 ms` (`1.755x RT`), warm greedy **`943.7 ms`** (`7.153x RT`, `SNR=44.9dB`, `corr=0.999984`, `dur_diff=0.0s`), warm sampled (`seed=42`) **`900.9 ms`** (`6.871x RT`, `6.19s`, `rms=0.1020`).
- **`qwen3_tts`** (`startup=5,434.9 ms`): cold greedy `13,916.4 ms` (`0.621x RT`), warm greedy prefix-hit **`4,138.5 ms`** (`2.088x RT`, `SNR=44.06dB`, `corr=0.99998`, `dur_diff=0.0s`), warm greedy fresh-text (`7.60s`, voice-prompt cache hit) **`4,188.2 ms`** (`1.815x RT`, `rms=0.1127`), warm sampled (`seed=42`) **`4,680.1 ms`** (`1.846x RT`, `8.64s`, `rms=0.1168`).
