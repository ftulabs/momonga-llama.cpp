# Benchmarking Conventions

Rules for measuring and comparing performance on `momonga-llama.cpp`. Archive all measured numbers, baselines, hardware specs, and negative probes under `findings/<model-architecture>/YYYY-MM-DD-<topic>.md`.

## Standard Suite

Every benchmark suite covers 4 categories:
1. **General knowledge** (non-coding)
2. **RAG** (grounded context passage + question)
3. **Creative writing**
4. **Coding**

## Methodology

- Use `CUDA_VISIBLE_DEVICES=""` for pure CPU runs; stop competing background jobs/services first.
- Use multi-rep **ABBA** runs for A/B comparisons to cancel thermal/turbo drift.
- Report **draft acceptance** alongside `tok/s` for any speculative decoding run.
- Use `cache_prompt=false` when measuring prefill and TTFT.
- For concurrent serving (`-np N`), report both `agg_e2e` (`pred_tot / total_wall_s`) and per-request `avg_tg`.
- Never benchmark `tok/s` with `GGML_CPU_OP_TIME` enabled.
- Microbenchmarks can reject ideas; only end-to-end runs accept them.
