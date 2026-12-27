# Git Workflow & Rebase Checklist

Repository conventions for `ftulabs/momonga-llama.cpp` (`origin`), forked from `ggml-org/llama.cpp` (`upstream`).

## Remotes & Merging

- Push to `origin` only. Never push to `upstream` or open PRs against `ggml-org`.
- Do not merge `PrismML-Eng/llama.cpp` directly; port changes selectively.

## Rebasing / Merging from `upstream`

1. Keep fork-owned docs (`git checkout --ours`):
   - `README.md`
   - `AGENTS.md`
   - `findings/`
   - `docs/momonga-*.md`
2. Ensure **no** `.github/workflows/` (Actions / CI) files persist after rebase or merge:
   ```sh
   rm -rf .github/workflows
   ```
   A local `pre-commit` hook in `.pre-commit-config.yaml` enforces this check automatically.

## Commits

- Build and verify before committing (or explicitly note patch-only).
- Record measured numbers, config flags, and base commit in the commit message.
