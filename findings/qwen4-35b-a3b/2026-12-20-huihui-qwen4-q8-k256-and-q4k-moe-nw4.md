# Huihui-Qwen4-35B-A3B: `Q8_0 K<=256` `halve_iters` (`hc_gate`) and `Q4_K` MoE `rpw=2 -> c_nwarps=4` Spill Fix

Date: 2026-12-20
Target: `/mnt/ssd/models/Huihui-Qwen4-35B-A3B-abliterated/unsloth/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (`qwen4exp`, 32.77 GiB across 2 shards; 10.73 GiB lazy `IQ4_NL` `per_layer_token_embd.weight`; MoE `gate/up`: 8 `IQ4_XS` + 24 `Q4_K` + 8 `Q5_K`, `down`: 32 `Q5_K` + 8 `Q6_K`; `blk.40` MTP `Q5_K`; dense & `output.weight` `Q8_0`; `token_embd` `Q5_K`) + `mmproj-Qwen4-35B-A3B-F16.gguf` (858 MiB) + `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (230 MiB) + `draft-vocab-qwen4-64k.json`
Hardware: NVIDIA Jetson AGX Xavier (`sm_72`, CUDA 11.4, `MAXN`, `EMC 2133 MHz`, `GPU 1377 MHz`, `30,991 MiB` UMA)

## Summary

Two `ggml-cuda` MMVQ bottlenecks were identified via `GGML_CUDA_OP_TIME=1` and `cuobjdump --dump-resource-usage` and fixed with bit-identical numerics (`0 / 0` graph reallocs), alongside a full speculative decoding sweep (`DFlash2` vs built-in `Q5_K` `MTP` vs `plain`, `n_max`, `p_min`, `--spec-draft-sampling probabilistic`, and `draft-vocab` sizes `64k`/`32k`/`16k`) targeting `T=0.25` general knowledge non-coding prose:

1. **`Q8_0 K<=256` `halve_iters` at `M=2..4` (`mmvq.cu`, env override `GGML_CUDA_Q8_K256_HALVE`, default `1`):**
   - `hc_gate` (`Q8_0 [256 x 8192]`, 80 calls/pass) hit `volta_should_halve()` at `M=1` (`nwarps=1, rpb=4`, `30 us/op`), but `case 2/3/4` never checked `halve_iters`. Since `K=256` is only 8 `Q8_0` blocks (`== blocks_per_iter_1warp`), `nwarps=2` left all of Warp 1 idle while still paying `tmp_shared` (`1536/2048 B`) and `__syncthreads()`, doubling latency to **`60 us/op` (`4.80 ms/pass`)**.
   - Enabling `halve_iters` (`nwarps=1, rpb=4, SHARED=0`) cut `hc_gate` **`60 -> 42 us/op` (`-30.0%`, `-1.44 ms/pass`)** and E2E `df2_n2` `step_ms` **`78.7 -> 76.2 ms` (`-2.48 ms/step`, `25.68 -> 26.51 tok/s`, `+3.23%`)** with bit-identical acceptance (`196/403`, `223/352`, `190/417`, `198/401`).
2. **`Q4_K` MoE `rpw=2 -> c_nwarps=4` spill fix (`mmvq.cu`):**
   - `cuobjdump --dump-resource-usage` revealed that `mul_mat_vec_q_moe<Q4_K, rpb=1, fusion=0, f32, tok_in_z=1, nw=2, rpw=2>` spilled **`STACK:32` bytes/thread** due to the hardcoded `min_blocks_per_sm = 24` cap (`<= 40` regs/thread), throttling `ffn_moe_gate/up` on Huihui's 24 `Q4_K` MoE layers (48 tensors) to `217/215 us/op` (`65.2 GB/s`).
   - Switching `Q4_K` default `effective_nw` to `4` when `effective_rpw == 2` (`min_blocks_per_sm = 8`, `REG:64, STACK:0`) cut `ffn_moe_gate` **`217 -> 169 us/op` (`-22.1%`, `-1.54 ms/pass`)** and `ffn_moe_up` **`215 -> 167 us/op` (`-22.3%`, `-1.54 ms/pass`; `65.2 -> 84.3 GB/s`)**, and lowered E2E `df2_n2` `step_ms` **`76.2 -> 73.1 ms` (`-3.1 ms/step`, `26.51 -> 27.64 tok/s`, `+4.3%`)**.
   - Direct op savings totaled **`-4.64 ms/pass`** (`Q8_K256_HALVE` + `Q4_K nw=4` + `ffn_moe_down 226 -> 223 us/op`).
3. **Config finding for general knowledge non-coding (`T=0.25`):**
   - **`DFlash2 n_max=2` (`M=3`, `p_min=0.0`, `greedy`, `draft-vocab-qwen4-64k.json`)** beats `n_max=3` (`M=4`), `n_max=4` (`M=5`), `probabilistic`, and `MTP` on Huihui general knowledge prose (`27.64` vs `26.57` `df2_n3` / `26.90` `mtp_n1` / `26.57` `mtp_n2` seeded `seed=1234`), because each extra verified MoE token costs ~`+10-11 ms` on Xavier.

## Measurements (`T=0.25`, `NPRED=400`, 4 General Knowledge Prompts: `gk_hist`, `gk_bio`, `prose_vm`, `gk_geo`)

### Seeded Speculative Decoding & Kernel Progression (`seed=1234`, 1 rep/prompt)

| Config | `gk_hist` | `gk_bio` | `prose_vm` | `gk_geo` | Mean tok/s | Mean `step_ms` |
|---|---:|---:|---:|---:|---:|---:|
| `plain` (`--spec-type none`, `M=1`) | 21.60 | 21.61 | 21.53 | 21.62 | 21.59 | 46.2 ms |
| `df2_n4_greedy` (base, `M=5`) | 22.62 | 24.90 | 23.67 | 20.79 | 23.00 | 108.2 ms |
| `mtp_n4_p05` (base, `M=5`) | 20.35 | 24.54 | 21.79 | 21.57 | 22.06 | 106.0 ms |
| `mtp_n3_p0` (base, `M=4`) | 23.10 | 25.50 | 23.00 | 24.24 | 23.96 | 96.6 ms |
| `df2_n3_p03` (base, `M=4`) | 24.18 | 27.87 | 21.06 | 24.60 | 24.43 | 90.1 ms |
| `df2_n3_prob` (base, `M=4`) | 24.59 | 29.68 | 23.44 | 21.82 | 24.88 | 90.2 ms |
| `df2_n3_greedy` (base, `M=4`) | 25.55 | 30.46 | 22.54 | 23.20 | 25.44 | 88.1 ms |
| `mtp_n2_p0` (base, `M=3`) | 23.72 | 28.40 | 25.08 | 25.90 | 25.77 | 82.7 ms |
| `mtp_n1_p0` (base, `M=2`) | 25.48 | 26.44 | 26.27 | 25.11 | 25.83 | 66.4 ms |
| `mtp_n2_prob` (base, `M=3`) | 23.65 | 28.38 | 26.43 | 25.92 | 26.10 | 81.4 ms |
| `df2_n2_greedy` (base, `M=3`) | 25.17 | 29.17 | 24.84 | 25.62 | 26.20 | 77.1 ms |
| `df2_n2_k256_off` (patched bin, flag=0) | 24.47 | 28.69 | 24.31 | 25.25 | 25.68 | 78.7 ms |
| `df2_n2_k256_on` (`+ Q8_K256_HALVE=1`) | 25.39 | 29.58 | 24.86 | 26.21 | 26.51 | 76.2 ms |
| `df2_n3_all_nw4` (`M=4`, `+ nw=4`) | 26.34 | 31.34 | 23.86 | 24.75 | 26.57 | 83.5 ms |
| `mtp_n2_all_nw4` (`M=3`, `+ nw=4`) | 23.42 | 30.21 | 26.33 | 26.30 | 26.57 | 77.3 ms |
| `mtp_n1_q4n4` (`M=2`, `+ Q4K_NW=4`) | 26.82 | 27.31 | 27.54 | 25.93 | 26.90 | 63.8 ms |
| **`df2_n2_q4k_nw4` (final default)** | **26.48** | **30.87** | **26.03** | **27.18** | **27.64** | **73.1 ms** |

### Final Zero-Env-Var Verification (`df2_n2`, `T=0.25`, `NPRED=400`)

- **Unseeded 3-rep medians (GK non-coding):**
  - `gk_bio`: **`33.26 tok/s`** (`[32.89..33.86]`, `acc=0.7278`, `mlen=2.44`, `step=72.7 ms`) — vs `30.28` baseline (**`+9.8%`**)
  - `gk_hist`: **`29.56 tok/s`** (`[25.86..29.74]`, `acc=0.5475`, `mlen=2.09`, `step=72.9 ms`) — vs `27.52` baseline (**`+7.4%`**)
  - `gk_geo`: **`27.91 tok/s`** (`[25.78..28.25]`, `acc=0.5038`, `mlen=2.00`, `step=73.2 ms`)
  - `prose_vm`: **`26.58 tok/s`** (`[24.56..28.62]`, `acc=0.4743`, `mlen=1.94`, `step=72.9 ms`) — vs `25.69` baseline (**`+3.5%`**)
  - **Mean of 4 medians: `29.33 tok/s`** (`29.80 tok/s` across the 3 baseline prompts vs `27.83`, **`+7.1%`**).
- **Seeded check (`seed=1234`, zero env vars):** `27.49 tok/s` (`step=73.6 ms`; `gk_hist` `26.37`, `gk_bio` `30.72`, `prose_vm` `26.05`, `gk_geo` `26.80`).
- **Code check (`c8k_raw`, `prompt-8k.txt`, `T=0.25`):** `34.20 - 35.96 tok/s` (`acc=247/304 - 254/290`).
- **Prefill TTFT (`cache_prompt=false`, `n_predict=1`, best of 2):**
  - `p2_raw` (`267` tok): **`208.4 tok/s`** (`1,281 ms`, vs `205.7 tok/s` / `1,298 ms` baseline — preserved).
  - `c8k_raw` (`8,593` tok): **`379.0 tok/s`** (`22,674 ms`, vs `387.3 tok/s` / `22,188 ms` baseline — within load variance).
- **Graph reallocs:** `0 / 0`.

## Rejected / Closed (Do Not Re-Test on Huihui)

- `draft-vocab-qwen4-32k.json` / `16k.json` on `DFlash2` (`26.09` / `25.49` vs `26.51` `dv64`) and `32k` on `MTP` (`25.21` vs `25.68` `dv64`).
- `Q5_K nw=4` (`27.57`), `Q6_K nw=4` (`27.49`), `Q4_K rpw=1, nw=4` (`27.09`), `Q4_K rpw=1, nw=2` (`27.27`), `Q5_K_down rpw=1, nw=4` (`27.16`) vs `Q4_K rpw=2, nw=4` (`27.64`).
- `DFlash2 n_max=4` even with `rpw=2, nw=4` (`22.53 tok/s`, `104.8 ms`).
- `DFlash2 n_max=2, p_min=0.2` (`27.43` vs `27.64`).
- `DFlash2 n_max=3 --spec-draft-sampling probabilistic` (`24.88` vs `25.44` greedy).

## Build Note (GCC 13.5.0 OS Upgrade)

On this Xavier, `/usr/bin/g++-10.3.0` was replaced by `g++-13.5.0`, while `/usr/include/c++/10.3.0` (with `aarch64-momonga-linux`) remains installed via `gcc-for-nvcc-runtime-dev`. `mmvq.cu` compiled cleanly with `nvcc 11.4` + `-ccbin /usr/bin/g++ -allow-unsupported-compiler`, `/tmp/nvcc-compat/bits/{floatn,floatn-common,math-vector-64}.h`, and `-D__is_same/__is_convertible/__is_nothrow_convertible/__remove_cv/__remove_reference/__remove_pointer` renamed via `/home/triph/juicer/bench/nvcc-g13-compile.sh`.
