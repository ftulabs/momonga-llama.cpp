# Qwen4 35B A3B (`qwen4exp`) Findings

Engineering records for optimizing **Qwen4-35B-A3B-Uncensored-AD-Q4_K_M** (`qwen4exp`) with Repair LoRA (`Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf`) and F16 vision projector (`mmproj-Qwen4-35B-A3B-F16.gguf`) on NVIDIA Jetson AGX Xavier (`sm_72`, CUDA 11.4, 30,991 MiB unified memory).

| Date | Report | Summary |
|---|---|---|
| 2026-12-14 | [2026-12-14-qwen4-35b-a3b-optimization.md](2026-12-14-qwen4-35b-a3b-optimization.md) | Full-stack decode (`18.57 -> 21.73 tok/s` `T=0`, `21.25 tok/s` `T=0.25`, `25.71-27.20 tok/s` coding `MTP=1`) & prefill (`221 -> 391.3 tok/s` at 9.5k, `389.7 tok/s` at 13.7k, `+77%`) + `dsv4-hc`/`concat2d`/`moe-red` `vec4`, Volta WMMA MoE v3, Volta GDN WMMA, 5.41s cold TTFT elimination, and live Vision + LoRA verification |
