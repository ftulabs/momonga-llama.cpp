# Qwen4 35B A3B (`qwen4exp`) Findings

Engineering records for optimizing **Qwen4-35B-A3B-Uncensored-AD-Q4_K_M** (`qwen4exp`) with Repair LoRA (`Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf`) and F16 vision projector (`mmproj-Qwen4-35B-A3B-F16.gguf`) on NVIDIA Jetson AGX Xavier (`sm_72`, CUDA 11.4, 30,991 MiB unified memory).

| Date | Report | Summary |
|---|---|---|
| 2026-12-14 | [2026-12-14-qwen4-35b-a3b-optimization.md](2026-12-14-qwen4-35b-a3b-optimization.md) | Full-stack decode (`18.57 -> 21.37` / `21.64 tok/s`, `+15%`, `20.43 tok/s` at 12.9k ctx) & prefill (`259 -> 312-319 tok/s`, `+23%`) + 5.41s cold TTFT elimination + multimodal vision & LoRA verification |
