# Qwen4 35B A3B (`qwen4exp`) Findings

Engineering records for optimizing **Qwen4-35B-A3B-Uncensored-AD-Q4_K_M** (`qwen4exp`) with Repair LoRA (`Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf`) and F16 vision projector (`mmproj-Qwen4-35B-A3B-F16.gguf`) on NVIDIA Jetson AGX Xavier (`sm_72`, CUDA 11.4, 30,991 MiB unified memory).

| Date | Report | Summary |
|---|---|---|
| 2026-12-14 | [2026-12-14-qwen4-35b-a3b-optimization.md](2026-12-14-qwen4-35b-a3b-optimization.md) | Full-stack decode (`18.57 -> 21.73 tok/s` `T=0`, `21.25 tok/s` `T=0.25`, `25.71-27.20 tok/s` coding `MTP=1`) & prefill (`221 -> 391.3 tok/s` at 9.5k, `389.7 tok/s` at 13.7k, `+77%`) + `dsv4-hc`/`concat2d`/`moe-red` `vec4`, Volta WMMA MoE v3, Volta GDN WMMA, 5.41s cold TTFT elimination, and live Vision + LoRA verification |
| 2026-12-15 | [2026-12-15-qwen4-dflash2-and-volta-optimization.md](2026-12-15-qwen4-dflash2-and-volta-optimization.md) | DFlash2 (`39.87 tok/s` math `T=0.25` / `40.14 T=0`, `35.36 tok/s` 8k code, `26.50 tok/s` ServerBench t1, `371.6-383.4 tok/s` prefill; `391.5 tok/s` plain prefill), `hc_mixed` tap, `mmvq.cu` `i`-outer + `Q8_0 M=2..4 nwarps=2` (`99.8 GB/s`) + `c_nwarps`, `BF16`/`F32` prefill TC + `mmvf.cu` `F32 ne11<=4`, `ctx_dft` `is_embd` `gf_res_key`/auto `sched_per_size`, compact `vsub` `top_k` (`dflash2.cpp`), `draft-vocab-qwen4-64k.json`, `--backend-sampling`, `--cache-ram 0` OOM fix, `1Cat-vLLM` comparison, and `nsys` hardware ceiling audit |
